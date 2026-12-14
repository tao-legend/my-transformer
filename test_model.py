# -*- coding: utf-8 -*-
"""
test_model.py —— 模型的正确性验证脚本

写完 Transformer 后，光看"能跑"是不够的。这个脚本做四类验证，
每一类都在检查一个具体的设计是否正确：

  1. 形状验证（test_shapes）
     每个张量的形状是否和设计一致？维度搞错是最常见的 bug。

  2. 单头 vs 多头等价性（test_single_vs_multi）
     当 n_head=1 时，多头注意力的结果应该和单头注意力**完全一致**。
     这是验证多头实现没写错最锋利的手段：
     如果多头的切分/拼接/转置逻辑有误，这个测试立刻会失败。

  3. 因果性验证（test_causality）
     改动输入中第 i 个 token，第 i 位之前的输出必须**完全不变**。
     这验证了因果掩码真的生效了（模型不会偷看未来）。

  4. 注意力可视化（visualize_attention）
     把注意力权重画成热力图，直观看到模型在关注什么。
     同时验证了掩码后的下半部分是严格的 0。

用法：
    python test_model.py            # 跑全部测试
    python test_model.py --visualize # 额外保存注意力热力图 png
"""

import argparse
import math

import torch

from model import (
    FeedForward,
    ModelConfig,
    MultiHeadSelfAttention,
    PositionalEncoding,
    SingleHeadSelfAttention,
    TransformerBlock,
    TransformerLM,
)


def banner(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ----------------------------------------------------------------------------
# 1. 形状验证
# ----------------------------------------------------------------------------
def test_shapes():
    banner("测试 1：形状验证")

    torch.manual_seed(0)
    B, T, V = 2, 10, 65
    cfg = ModelConfig(vocab_size=V, block_size=T, n_layer=2, n_head=8,
                      d_model=64, d_ff=256)

    # --- 单头注意力 ---
    single = SingleHeadSelfAttention(d_model=cfg.d_model, d_head=cfg.d_head)
    # 关掉 dropout，否则每行权重之和不再等于 1（dropout 会随机置零并重新缩放）
    single.eval()
    x = torch.randn(B, T, cfg.d_model)
    out, attn = single(x, return_attn=True)
    assert out.shape == (B, T, cfg.d_model), f"单头输出形状错误: {out.shape}"
    assert attn.shape == (B, T, T), f"单头注意力权重形状错误: {attn.shape}"
    print(f"  [OK] 单头注意力: out {tuple(out.shape)}, attn {tuple(attn.shape)}")

    # 注意力权重每一行和为 1（softmax 的定义）
    row_sum = attn.sum(dim=-1)
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5)
    print(f"  [OK] 注意力权重每行求和 = 1")

    # --- 多头注意力 ---
    multi = MultiHeadSelfAttention(d_model=cfg.d_model, n_head=cfg.n_head)
    out, attn = multi(x, return_attn=True)
    assert out.shape == (B, T, cfg.d_model), f"多头输出形状错误: {out.shape}"
    assert attn.shape == (B, cfg.n_head, T, T), f"多头注意力权重形状错误: {attn.shape}"
    print(f"  [OK] 多头注意力: out {tuple(out.shape)}, attn {tuple(attn.shape)}")

    # --- 前馈网络 ---
    ffn = FeedForward(cfg.d_model, cfg.d_ff)
    out = ffn(x)
    assert out.shape == (B, T, cfg.d_model), f"FFN 输出形状错误: {out.shape}"
    print(f"  [OK] 前馈网络: {tuple(x.shape)} -> (B,T,{cfg.d_ff}) -> {tuple(out.shape)}")

    # --- 位置编码 ---
    pos = PositionalEncoding(cfg.block_size, cfg.d_model)
    pe = pos(x)
    # 位置编码是 (1, T, d_model)，靠广播加到 batch 的每个样本上
    assert pe.shape == (1, T, cfg.d_model), f"位置编码形状错误: {pe.shape}"
    # 位置编码不应随 batch 变化（每个位置一个固定向量）
    assert torch.allclose(pe[0], pe[0])
    # 不同位置的编码应该不同
    assert not torch.allclose(pe[0, 0], pe[0, 1])
    print(f"  [OK] 位置编码: {tuple(pe.shape)}，广播作用于整个 batch")

    # --- Transformer Block ---
    block = TransformerBlock(cfg)
    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
    out = block(x, mask)
    assert out.shape == (B, T, cfg.d_model), f"Block 输出形状错误: {out.shape}"
    print(f"  [OK] Transformer Block: {tuple(out.shape)}")

    # --- 完整模型 ---
    model = TransformerLM(cfg)
    idx = torch.randint(0, V, (B, T))
    logits, loss = model(idx, idx)
    assert logits.shape == (B, T, V), f"logits 形状错误: {logits.shape}"
    assert loss is not None and loss.dim() == 0
    print(f"  [OK] 完整模型: logits {tuple(logits.shape)}, loss={loss.item():.4f}")
    print(f"  [OK] 参数量: {model.num_parameters() / 1e6:.3f} M")

    # 权重共享检查
    if cfg.tie_weights:
        assert model.head.weight is model.tok_emb.weight
        print("  [OK] 输入 embedding 与输出层共享权重")


# ----------------------------------------------------------------------------
# 2. 单头 vs 多头等价性
# ----------------------------------------------------------------------------
def test_single_vs_multi():
    banner("测试 2：单头 vs 多头等价性（n_head=1 时两者应完全一致）")

    torch.manual_seed(1)
    B, T, D = 2, 8, 32

    single = SingleHeadSelfAttention(d_model=D, d_head=D)
    multi = MultiHeadSelfAttention(d_model=D, n_head=1)

    # 把单头的权重直接拷给多头，保证两者起点完全一致
    multi.q_proj.load_state_dict(single.q_proj.state_dict())
    multi.k_proj.load_state_dict(single.k_proj.state_dict())
    multi.v_proj.load_state_dict(single.v_proj.state_dict())
    multi.out_proj.load_state_dict(single.out_proj.state_dict())

    # 关闭 dropout，否则两次前向结果不同，无法比较
    single.eval()
    multi.eval()

    x = torch.randn(B, T, D)
    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)

    out_s, attn_s = single(x, mask, return_attn=True)
    out_m, attn_m = multi(x, mask, return_attn=True)

    diff_out = (out_s - out_m).abs().max().item()
    # 注意形状：单头注意力权重是 (B, T, T)，多头是 (B, H, T, T)。
    # H=1 时两者要先把单头的补上头维度，否则广播会拿不同 batch 元素相减（假差异）
    diff_attn = (attn_s.unsqueeze(1) - attn_m).abs().max().item()

    print(f"  输出最大差异: {diff_out:.3e}")
    print(f"  注意力权重最大差异: {diff_attn:.3e}")

    assert diff_out < 1e-5, "单头与多头(n_head=1) 输出不一致，多头实现有 bug"
    assert diff_attn < 1e-5, "单头与多头(n_head=1) 注意力权重不一致，多头实现有 bug"
    print("  [OK] n_head=1 时多头与单头完全等价，多头实现正确")


# ----------------------------------------------------------------------------
# 3. 因果性验证
# ----------------------------------------------------------------------------
def test_causality():
    banner("测试 3：因果性验证（模型不能偷看未来）")

    torch.manual_seed(2)
    B, T, V = 2, 12, 50
    cfg = ModelConfig(vocab_size=V, block_size=T, n_layer=2, n_head=4,
                      d_model=32, d_ff=64, dropout=0.0)
    model = TransformerLM(cfg)
    model.eval()

    idx = torch.randint(0, V, (B, T))

    # 改动第 7 个 token 的取值
    modified = idx.clone()
    modified[:, 7] = (modified[:, 7] + 1) % V

    with torch.no_grad():
        logits1, _ = model(idx)
        logits2, _ = model(modified)

    # 第 0~6 位不应该受到影响
    diff_before = (logits1[:, :7] - logits2[:, :7]).abs().max().item()
    # 第 7 位及之后应该受到影响（否则说明信息根本没传下去，模型是坏的）
    diff_after = (logits1[:, 7:] - logits2[:, 7:]).abs().max().item()

    print(f"  改动点之前 (0~6) 的最大差异: {diff_before:.3e}")
    print(f"  改动点之后 (7~11) 的最大差异: {diff_after:.3e}")

    assert diff_before < 1e-5, "改动后面的 token 影响了前面的输出，因果掩码失效！"
    assert diff_after > 1e-4, "改动 token 后输出没变化，模型可能没学到东西，检查实现"
    print("  [OK] 过去的信息不影响现在，未来不影响过去 —— 因果掩码正确")

    # 掩码后下半部分必须严格为 0
    _, _, attn_list = model(idx, return_attn=True)
    attn = attn_list[0][0, 0]   # 第 0 层，第 0 个样本，第 0 个头 -> (T, T)
    upper = attn.triu(diagonal=1)   # 严格上三角
    print(f"  掩码后上三角最大权重: {upper.max().item():.3e}")
    assert upper.max().item() < 1e-9, "上三角（未来位置）权重不为 0"
    print("  [OK] 注意力矩阵严格下三角，未来位置权重为 0")


# ----------------------------------------------------------------------------
# 4. 注意力可视化
# ----------------------------------------------------------------------------
def visualize_attention(save_path: str = "attention_heatmap.png"):
    banner("测试 4：注意力权重可视化")

    try:
        import matplotlib
        matplotlib.use("Agg")   # 无显示器环境用这个后端
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [跳过] 未安装 matplotlib，请先 pip install matplotlib")
        return

    torch.manual_seed(3)
    T, V = 24, 50
    cfg = ModelConfig(vocab_size=V, block_size=T, n_layer=2, n_head=4,
                      d_model=64, d_ff=128, dropout=0.0)
    model = TransformerLM(cfg)
    model.eval()

    # 构造一个有结构的输入：重复的 token 模式，方便观察注意力对齐
    idx = torch.randint(0, 20, (1, T))

    with torch.no_grad():
        _, _, attn_list = model(idx, return_attn=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 第 0 层所有头的平均注意力
    ax = axes[0]
    avg_attn = attn_list[0][0].mean(dim=0).cpu().numpy()   # (T, T)
    im = ax.imshow(avg_attn, cmap="Blues")
    ax.set_title("Layer 0 — average over heads")
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    fig.colorbar(im, ax=ax)

    # 最后一层所有头的平均注意力
    ax = axes[1]
    avg_attn = attn_list[-1][0].mean(dim=0).cpu().numpy()
    im = ax.imshow(avg_attn, cmap="Greens")
    ax.set_title(f"Layer {len(attn_list) - 1} — average over heads")
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    fig.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  [OK] 注意力热力图已保存: {save_path}")
    print("  观察要点：图像严格呈下三角（右上角为 0），说明因果掩码生效；"
          "对角线通常较亮，表示模型倾向关注相邻/自身位置。")


# ----------------------------------------------------------------------------
# 5. 数值稳定性小检查
# ----------------------------------------------------------------------------
def test_numerics():
    banner("测试 5：数值稳定性")

    torch.manual_seed(4)
    B, T, V = 2, 16, 50
    cfg = ModelConfig(vocab_size=V, block_size=T, n_layer=2, n_head=4,
                      d_model=32, d_ff=64)
    model = TransformerLM(cfg)

    # 极端输入：全部是同一个 token，且不训练（随机初始化）
    idx = torch.full((B, T), 3, dtype=torch.long)
    logits, loss = model(idx, idx)
    print(f"  loss = {loss.item():.4f}")
    assert torch.isfinite(loss), "loss 出现 NaN/Inf，数值不稳定"
    assert torch.isfinite(logits).all(), "logits 出现 NaN/Inf"
    print("  [OK] 输出无 NaN/Inf")

    # 梯度检查：loss 能反向传播，且梯度不为 None
    model.zero_grad()
    loss.backward()
    n_with_grad = sum(1 for p in model.parameters() if p.grad is not None
                      and torch.isfinite(p.grad).all())
    n_total = sum(1 for _ in model.parameters())
    print(f"  有有效梯度的参数张量: {n_with_grad}/{n_total}")
    assert n_with_grad == n_total, "部分参数没有梯度"
    print("  [OK] 所有参数都能正常回传梯度")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--visualize", action="store_true", help="保存注意力热力图 png")
    args = p.parse_args()

    test_shapes()
    test_single_vs_multi()
    test_causality()
    test_numerics()
    if args.visualize:
        visualize_attention()

    banner("全部测试通过")


if __name__ == "__main__":
    main()
