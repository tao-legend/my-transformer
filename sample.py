# -*- coding: utf-8 -*-
"""
sample.py —— 从训练好的 checkpoint 生成文本

用法：
    python sample.py                          # 使用默认超参生成
    python sample.py --prompt "KING RICHARD:" # 指定开头的提示词
    python sample.py --temperature 0.8 --top_k 40
    python sample.py --n_samples 3 --max_new_tokens 500
"""

import argparse
import os

import torch

from data import CharTokenizer, load_data
from model import ModelConfig, TransformerLM


def get_args():
    p = argparse.ArgumentParser(description="用训练好的 Transformer 生成文本")
    p.add_argument("--ckpt", type=str, default=os.path.join("out", "model.pt"),
                   help="checkpoint 路径")
    p.add_argument("--prompt", type=str, default="\n", help="提示词（生成从它之后开始）")
    p.add_argument("--max_new_tokens", type=int, default=500, help="要生成的 token 数")
    p.add_argument("--n_samples", type=int, default=1, help="生成几段（可批量）")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="温度：越低越保守，越高越发散")
    p.add_argument("--top_k", type=int, default=40,
                   help="top-k 采样：只在概率最高的 k 个 token 里选")
    p.add_argument("--device", type=str, default=None, help="cuda / cpu，默认自动")
    return p.parse_args()


def main():
    args = get_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = args.device

    # --- 加载 checkpoint 并重建模型 ---
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"找不到 checkpoint: {args.ckpt}\n请先运行 python train.py")

    # weights_only=True 更安全：只允许加载张量和基础类型，不执行任意 pickle 代码
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)

    # checkpoint 里存了训练时的完整配置，直接还原，保证结构一致
    cfg = ModelConfig(**ckpt["config"])
    model = TransformerLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[sample] 加载 checkpoint (step {ckpt['step']}, "
          f"val_loss {ckpt['val_loss']:.4f})")

    # --- 准备词表 ---
    # 词表必须和训练时完全一致，所以用同样方式重新构建
    train_data, val_data, tokenizer = load_data()

    # --- 把提示词编码成 token id ---
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"[sample] 提示词: {args.prompt!r} -> {len(prompt_ids)} 个 token")

    # 批量生成：把同一个 prompt 复制 n_samples 份，一次前向生成多段
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).repeat(
        args.n_samples, 1
    )

    # --- 生成 ---
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    # --- 解码并打印 ---
    print("\n" + "=" * 70)
    for i in range(args.n_samples):
        text = tokenizer.decode(out[i].tolist())
        print(f"\n--- 样本 {i + 1}/{args.n_samples} ---")
        print(text)
    print("=" * 70)


if __name__ == "__main__":
    main()
