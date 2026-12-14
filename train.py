# -*- coding: utf-8 -*-
"""
train.py —— 训练脚本

用法（本地 CPU 快速验证流程）：
    python train.py --iters 200 --d_model 64 --n_layer 2 --n_head 4 --d_ff 256

用法（3090 上正式训练）：
    python train.py --iters 5000

一次完整的训练循环包含 5 步，缺一不可：
    1. 取一个 batch
    2. 前向传播，算 loss
    3. 清空梯度（zero_grad）
    4. 反向传播（backward）
    5. 更新参数（step）
"""

import argparse
import math
import os
import time

import torch

from data import get_batch, load_data
from model import ModelConfig, TransformerLM


def get_args():
    p = argparse.ArgumentParser(description="从零训练一个 Transformer 语言模型")

    # --- 模型结构 ---
    p.add_argument("--d_model", type=int, default=128, help="token 向量维度")
    p.add_argument("--n_layer", type=int, default=6, help="Transformer Block 层数")
    p.add_argument("--n_head", type=int, default=8, help="注意力头数")
    p.add_argument("--d_ff", type=int, default=512, help="前馈网络中间层维度")
    p.add_argument("--block_size", type=int, default=256, help="上下文长度")
    p.add_argument("--dropout", type=float, default=0.1, help="dropout 比例")

    # --- 训练超参 ---
    p.add_argument("--iters", type=int, default=3000, help="训练迭代步数")
    p.add_argument("--batch_size", type=int, default=64, help="每步的 batch 大小")
    p.add_argument("--lr", type=float, default=3e-4, help="峰值学习率")
    p.add_argument("--min_lr", type=float, default=3e-5, help="余弦退火后的最小学习率")
    p.add_argument("--warmup", type=int, default=200, help="学习率预热步数")
    p.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--eval_interval", type=int, default=250, help="每隔多少步验证一次")
    p.add_argument("--eval_iters", type=int, default=50, help="每次验证用多少个 batch")
    p.add_argument("--seed", type=int, default=1337, help="随机种子")

    # --- 路径与设备 ---
    p.add_argument("--data_dir", type=str, default="data", help="语料存放目录")
    p.add_argument("--out_dir", type=str, default="out", help="checkpoint 输出目录")
    p.add_argument("--device", type=str, default=None,
                   help="训练设备，如 cuda / cpu。默认自动选择")
    p.add_argument("--resume", action="store_true",
                   help="从 out_dir/model.pt 继续训练（断点续训）")
    return p.parse_args()


def lr_at(step: int, args) -> float:  # step 为全局步数，续训时含已完成步数
    """
    学习率调度：预热(warmup) + 余弦退火(cosine annealing)。

    预热：前 warmup 步里学习率从 0 线性升到 args.lr。
          原因：训练初期参数随机，梯度方向不可靠，大学习率容易把模型带偏。
    余弦退火：之后学习率按余弦曲线从 lr 逐渐降到 min_lr。
          原因：训练后期参数已接近最优，需要小步精细收敛。

    完整的现代 LLM 训练还会加 weight decay 分组、 muon 优化器等，
    但"warmup + cosine"是最核心也最通用的两项。
    """
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if step >= args.iters:
        return args.min_lr
    # 余弦曲线：从 lr 平滑下降到 min_lr
    decay_ratio = (step - args.warmup) / max(1, args.iters - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * decay_ratio))


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device, generator) -> dict:
    """
    在训练集和验证集上各评估若干个 batch 的平均 loss。

    注意：必须用 model.eval() 关掉 dropout，否则 loss 会被噪声污染。
    """
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for i in range(args.eval_iters):
            x, y = get_batch(split, train_data, val_data, args.block_size,
                             args.batch_size, device, generator)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    args = get_args()

    # 固定随机种子，保证结果可复现
    torch.manual_seed(args.seed)

    # 自动选择设备：有 CUDA 就用 GPU
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = args.device
    print(f"[train] 使用设备: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # 加载数据
    train_data, val_data, tokenizer = load_data(args.data_dir)

    # 构建模型
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = TransformerLM(cfg).to(device)
    print(f"[train] 模型参数量: {model.num_parameters() / 1e6:.2f} M")
    print(f"[train] d_model={cfg.d_model} n_head={cfg.n_head} d_head={cfg.d_head} "
          f"n_layer={cfg.n_layer} d_ff={cfg.d_ff} block_size={cfg.block_size}")

    # 优化器：AdamW。W 相比 Adam 的区别是做了权重衰减（weight decay），
    # 用于抑制过拟合。transformer 项目里通常只对 2 维参数（权重矩阵）做衰减，
    # 对 bias 和 LayerNorm 的一维参数不衰减——这是 BERT/GPT 论文的标准做法。
    decay_params = [p for n, p in model.named_parameters()
                    if p.dim() >= 2]   # 权重矩阵
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.dim() < 2]    # bias / LayerNorm 的 gain & bias
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),   # GPT 系列常用 beta2=0.95（比默认 0.999 更激进）
    )

    # 用于采样 batch 的独立随机数发生器，保证验证时的采样也可复现
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")
    ckpt_path = os.path.join(args.out_dir, "model.pt")

    # --- 断点续训：恢复模型、优化器状态和已完成的步数 ---
    start_step = 0
    if args.resume:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"--resume 指定续训，但找不到 {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"[train] 从 checkpoint 续训，已完成 {start_step} 步 "
              f"(上次 val_loss {ckpt['val_loss']:.4f})")

    print(f"[train] 开始训练，共 {args.iters} 步，每 {args.eval_interval} 步验证一次")

    t0 = time.time()
    for step in range(start_step, args.iters):
        # --- 学习率调度：每步都要先设置 ---
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # --- 1&2. 取 batch + 前向传播 ---
        x, y = get_batch("train", train_data, val_data, args.block_size,
                         args.batch_size, device, generator)
        logits, loss = model(x, y)

        # --- 3. 清空上一轮的梯度 ---
        # PyTorch 梯度默认是累加的（+=），不清空会导致梯度越叠越大
        optimizer.zero_grad(set_to_none=True)

        # --- 4. 反向传播：自动微分引擎沿计算图回传，计算每个参数的梯度 ---
        loss.backward()

        # --- 梯度裁剪 ---
        # 防止个别 batch 出现梯度爆炸把参数更新冲坏
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        # --- 5. 更新参数 ---
        optimizer.step()

        # --- 日志与验证 ---
        if step % args.eval_interval == 0 or step == args.iters - 1:
            losses = estimate_loss(model, train_data, val_data, args, device, generator)
            elapsed = time.time() - t0
            line = (f"step {step:5d} | lr {lr:.2e} | train {losses['train']:.4f} "
                    f"| val {losses['val']:.4f} | {elapsed:.1f}s")
            print(line)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

            # 保存 checkpoint（覆盖式，只保留最新）
            # config 存成纯 dict，sample.py 靠它重建出结构完全一致的模型
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": vars(cfg),
                "step": step,
                "val_loss": losses["val"],
                "args": vars(args),
            }
            torch.save(ckpt, ckpt_path)

    print(f"[train] 训练完成，总耗时 {time.time() - t0:.1f}s")
    print(f"[train] checkpoint 已保存到 {ckpt_path}")
    print("[train] 运行 python sample.py 查看生成效果")


if __name__ == "__main__":
    main()
