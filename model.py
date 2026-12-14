# -*- coding: utf-8 -*-
"""
model.py —— 从零手写 Transformer（Decoder-only / GPT 风格）

本文件的实现原则：
  1. 不使用 PyTorch 的高级封装（如 nn.MultiheadAttention、nn.TransformerEncoderLayer），
     注意力机制的计算全部显式写出，方便和论文公式逐项对照：
         Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
  2. 关键步骤都标注了张量形状，这是阅读 Transformer 代码最重要的习惯。
  3. 自底向上分层：
        SingleHeadSelfAttention  ->  MultiHeadSelfAttention
                                 ->  TransformerBlock
                                 ->  TransformerLM（完整模型）
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 配置：用 dataclass 集中管理所有超参数，避免魔法数字散落各处
# ----------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """模型超参数。默认值是一套 nano 级配置（3090 上几分钟就能训出效果）。"""

    vocab_size: int = 65        # 字符级词表大小（TinyShakespeare 约 65 个不同字符）
    block_size: int = 256       # 上下文长度：模型一次最多看多少个 token
    n_layer: int = 6            # Transformer Block 的层数（堆叠深度）
    n_head: int = 8             # 多头注意力的头数
    d_model: int = 128          # 每个 token 的向量维度（hidden size）
    d_ff: int = 512             # 前馈网络中间层维度，通常是 d_model 的 4 倍
    dropout: float = 0.1        # dropout 比例
    tie_weights: bool = True    # 输入 embedding 与输出层是否共享权重

    @property
    def d_head(self) -> int:
        """每个注意力头的维度。注意多头情况下 d_head = d_model // n_head。"""
        return self.d_model // self.n_head


# ----------------------------------------------------------------------------
# 位置编码
# ----------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """
    正弦位置编码（Attention Is All You Need 论文原版）。

    Transformer 本身没有顺序概念——注意力是"集合运算"，打乱输入顺序结果不变。
    所以必须显式注入位置信息。正弦编码的直觉：

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    底数 10000 让不同维度对应不同"波长"的三角波，从而让任意两个位置的编码
    都是唯一且可区分的，并且这种编码具有外推性质（能处理比训练时更长的序列）。
    """

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        # pe 的形状：(max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # pos 的形状：(max_len, 1)，即第 0,1,2,...,max_len-1 个位置
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        # div_term 的形状：(ceil(d_model/2),)
        # 10000^(-2i/d_model) 让不同维度的角频率按指数级递减
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div_term)   # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(pos * div_term)   # 奇数维度用 cos

        # register_buffer：注册为缓冲区，会随 .to(device) 一起搬到 GPU，
        # 但不参与梯度计算（它不是可学习参数）
        self.register_buffer("pe", pe.unsqueeze(0))  # 形状：(1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, d_model)  —— B 个 batch，T 个 token
        返回 (1, T, d_model) 的位置编码，靠广播加到 batch 里每个样本上
        """
        seq_len = x.size(1)
        # 取前 seq_len 个位置编码，广播加到每个样本上
        return self.pe[:, :seq_len, :]


# ----------------------------------------------------------------------------
# 单头自注意力
# ----------------------------------------------------------------------------
class SingleHeadSelfAttention(nn.Module):
    """
    单头自注意力（Self-Attention with 1 head）。

    核心四步（对应 Q/K/V 三个投影 + 注意力计算）：

      1. 投影：对输入 x 分别做三次线性变换得到 Q、K、V
      2. 打分：scores = Q @ K^T / sqrt(d_head)
      3. 归一化：weights = softmax(scores)，再用 mask 屏蔽掉不该看的位置
      4. 聚合：out = weights @ V，再做输出投影 out_proj

    为什么要除以 sqrt(d_head)？
      d_head 越大，Q·K 的方差越大，softmax 输入过大会导致梯度过小（vanishing gradient）。
      除以 sqrt(d_head) 把方差拉回 1 附近，让训练稳定。这叫"缩放点积注意力"。

    为什么叫 "self" attention？
      因为 Q、K、V 都来自同一个序列 x，所以每个 token 都在"自己序列内部"找关联。
      （对比 cross-attention：Q 来自解码器，K/V 来自编码器。）
    """

    def __init__(self, d_model: int, d_head: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head

        # 三个投影矩阵。nn.Linear 内部权重形状是 (out_features, in_features)
        # PyTorch 的约定：输入张量最后一维必须等于 in_features
        self.q_proj = nn.Linear(d_model, d_head)   # Query：我要找什么
        self.k_proj = nn.Linear(d_model, d_head)   # Key：我是什么（用来被匹配）
        self.v_proj = nn.Linear(d_model, d_head)   # Value：真正被取走的信息

        # 输出投影：把多头拼接后的结果再变换一次回到 d_model 维
        self.out_proj = nn.Linear(d_head, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        x:    (B, T, d_model) 输入序列
        mask: (T, T) 或 (1, 1, T, T) 的 0/1 掩码，1 表示"可见"，0 表示"屏蔽"
        返回: (B, T, d_model)，若 return_attn=True 则额外返回注意力权重
        """
        B, T, _ = x.shape

        # --- 步骤 1：投影 ---
        q = self.q_proj(x)   # (B, T, d_head)
        k = self.k_proj(x)   # (B, T, d_head)
        v = self.v_proj(x)   # (B, T, d_head)

        # --- 步骤 2：计算注意力分数 ---
        # k.transpose(-2, -1) 把 (B,T,d) 转成 (B,d,T)，这样 k^T
        # scores 的形状是 (B, T, T)：第 i 行第 j 列 = "第 i 个 token 对第 j 个 token 的关注度"
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # --- 步骤 3：加掩码 + softmax ---
        if mask is not None:
            # 单头注意力的 scores 是 (B, T, T)，掩码必须压成 (T, T)。
            # 若直接传 (1, 1, T, T)，广播时会把 batch 维错位对齐到"头"维上，
            # 结果张量形状变成 (1, B, T, T) —— 这是一个很容易踩的坑。
            if mask.dim() > 2:
                mask = mask.reshape(-1, mask.size(-2), mask.size(-1))[0]
            # masked_fill：把 mask==0 的位置填成 -inf。
            # softmax(-inf) = 0，所以被屏蔽的位置权重为 0，不会泄漏信息。
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # softmax 沿最后一维做归一化，使得每个 token 对所有可见 token 的权重和为 1
        attn_weights = torch.softmax(scores, dim=-1)   # (B, T, T)
        attn_weights = self.attn_dropout(attn_weights)

        # --- 步骤 4：用权重对 V 加权求和 ---
        # (B,T,T) @ (B,T,d) -> (B,T,d)：对每个 query 位置 i，
        # 输出 = sum_j attn_weights[i,j] * v[j]
        out = torch.matmul(attn_weights, v)   # (B, T, d_head)

        # 输出投影 + dropout
        out = self.resid_dropout(self.out_proj(out))   # (B, T, d_model)

        if return_attn:
            return out, attn_weights
        return out


# ----------------------------------------------------------------------------
# 多头自注意力
# ----------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力（Multi-Head Self-Attention）。

    直觉：单头注意力只能关注一种关系。多头让模型在不同的"子空间"里并行地
    做多组注意力计算，各头关注不同的模式，然后拼接起来。

    常见误解澄清：
      多头 ≠ 多个独立的注意力模块依次串联。
      多头 = 把 d_model 切成 n_head 份，每份 d_model/n_head 维，
             并行做 n_head 组注意力，然后拼接回 d_model 维。

    维度关系（务必记住）：
        d_model = n_head * d_head
        例如 d_model=128, n_head=8 -> d_head=16
    """

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model 必须能被 n_head 整除"

        self.n_head = n_head
        self.d_head = d_model // n_head   # 每个头的维度
        self.d_model = d_model

        # 与单头相同的三个投影。注意输出维度仍是 d_model，
        # 因为一次线性层内部就完成了"切成 n_head 份"的事（见 forward 中的 view）
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        x:    (B, T, d_model)
        mask: 0/1 掩码
        """
        B, T, C = x.shape

        # --- 步骤 1：投影 ---
        q = self.q_proj(x)   # (B, T, d_model)
        k = self.k_proj(x)   # (B, T, d_model)
        v = self.v_proj(x)   # (B, T, d_model)

        # --- 步骤 2：切分成多头 ---
        # (B, T, d_model) -> (B, T, n_head, d_head) -> (B, n_head, T, d_head)
        # transpose(1, 2) 把 "头" 这个维度提到前面，让每个头可以独立并行计算
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, H, T, dh)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, H, T, dh)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, H, T, dh)

        # --- 步骤 3：打分 + 掩码 + softmax ---
        # matmul 会对最后两维做批量矩阵乘：(B,H,T,dh) @ (B,H,dh,T) -> (B,H,T,T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if mask is not None:
            # mask 需要能广播到 (B, H, T, T)
            # 我们的 mask 是 (1, 1, T, T)，恰好可以在 H 和 B 维上广播
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)   # (B, H, T, T)
        attn_weights = self.attn_dropout(attn_weights)

        # --- 步骤 4：加权求和 ---
        # (B,H,T,T) @ (B,H,T,dh) -> (B,H,T,dh)
        out = torch.matmul(attn_weights, v)

        # --- 步骤 5：拼接各头 ---
        # (B,H,T,dh) -> (B,T,H,dh) -> (B,T,d_model)
        # transpose 后内存不连续，必须 .contiguous() 才能 view
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 输出投影
        out = self.resid_dropout(self.out_proj(out))   # (B, T, d_model)

        if return_attn:
            return out, attn_weights
        return out


# ----------------------------------------------------------------------------
# 前馈网络
# ----------------------------------------------------------------------------
class FeedForward(nn.Module):
    """
    Transformer Block 里的前馈网络（Position-wise Feed-Forward Network）。

    公式：FFN(x) = W2 * act(W1 * x + b1) + b2

    特点：
      - "position-wise"：对序列中每个位置独立地做同一套变换（等价于两次 1x1 卷积）
      - 先升维再降维（d_model -> d_ff -> d_model），d_ff 通常是 d_model 的 4 倍
      - 这是 Transformer 中参数最多的部分，也是主要的"知识存储"所在

    注意力负责"token 之间交换信息"，FFN 负责"每个 token 内部做非线性变换"。
    二者交替堆叠，就是 Transformer 的核心循环。
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)   # 升维
        self.act = nn.GELU()                   # 高斯误差线性单元（比 ReLU 更平滑）
        self.fc2 = nn.Linear(d_ff, d_model)   # 降维
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = self.fc1(x)      # (B, T, d_ff)
        x = self.act(x)      # (B, T, d_ff)
        x = self.dropout(x)
        x = self.fc2(x)      # (B, T, d_model)
        x = self.dropout(x)
        return x


# ----------------------------------------------------------------------------
# Transformer Block
# ----------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """
    单个 Transformer Block（Post-LN 结构，与原始论文一致）：

        x = x + Dropout(Sublayer(LayerNorm(x)))     # 残差 + 层归一化
        x = x + Dropout(FFN(LayerNorm(x)))

    三个关键组件：
      1. 残差连接（残差 +）：让梯度可以直接"抄近路"回传，是训练深层 Transformer 的关键
      2. LayerNorm：对每个 token 的特征维度做标准化，稳定训练
         （区别于 BatchNorm：BatchNorm 跨 batch 统计，LayerNorm 只在单个样本内统计，
           因此不受 batch 大小影响，更适合序列任务）
      3. Dropout：随机丢弃，防止过拟合

    补充：现代 LLM（GPT-2 之后）多用 Pre-LN 结构，即先归一化再进子层：
        x = x + Dropout(Sublayer(x)) ;  x = x + Dropout(FFN(LayerNorm(x)))
    Pre-LN 训练更稳定（残差路径上没有归一化，梯度更顺畅），本项目为了与论文
    对齐采用 Post-LN，两种结构的核心组件完全相同，代码可以对照阅读。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg.d_model, cfg.n_head, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        # 第一个子层：多头自注意力 + 残差
        attn_out, attn_weights = self.attn(self.ln1(x), mask, return_attn=True)
        x = x + attn_out

        # 第二个子层：前馈网络 + 残差
        x = x + self.ffn(self.ln2(x))

        if return_attn:
            return x, attn_weights
        return x


# ----------------------------------------------------------------------------
# 完整模型（Decoder-only Transformer / 语言模型）
# ----------------------------------------------------------------------------
class TransformerLM(nn.Module):
    """
    完整的 Decoder-only Transformer 语言模型，结构自底向上：

        token ids
          -> Token Embedding + Positional Encoding
          -> N x TransformerBlock
          -> Final LayerNorm
          -> Linear (to vocab_size)  =>  logits
          -> CrossEntropyLoss

    因为没有编码器，所以只能"看左边"——这就是 decoder-only（也即 GPT）的结构。
    训练时靠因果掩码（causal mask）保证第 i 个位置看不到第 i+1 个及之后的信息，
    这样"预测下一个 token"就变成了一个可以并行训练的分类问题。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # token 嵌入：把离散 id 映射成 d_model 维的稠密向量
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # 位置编码
        self.pos_emb = PositionalEncoding(cfg.block_size, cfg.d_model)

        # N 层 Transformer Block
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])

        # 最后的 LayerNorm（Pre-LN 结构里最后一层之后需要额外 norm）
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # 输出层：把 d_model 维映射回 vocab_size 个 logit
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # 权重共享：让输入嵌入和输出层共用同一份矩阵
        # 好处：参数减半，且输入与输出空间保持一致，小数据集下尤其有效
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        """权重初始化。GPT 系列的标准做法：正态分布 + 很小的标准差。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        idx:      (B, T)  输入的 token id
        targets:  (B, T)  目标 token id（训练时传入，计算 loss）
        """
        B, T = idx.shape

        # --- 1. 嵌入 + 位置编码 ---
        x = self.tok_emb(idx)                      # (B, T, d_model)
        x = x + self.pos_emb(x)                   # 广播相加，位置信息注入
        x = F.dropout(x, p=self.cfg.dropout, training=self.training)

        # --- 2. 构造因果掩码 ---
        # mask[i, j] = 1 当且仅当 j <= i，即"第 i 行只能看 j <= i 的位置"
        # torch.tril 取下三角 -> (T, T)；unsqueeze 成 (1, 1, T, T) 以便广播
        causal_mask = torch.tril(torch.ones(T, T, device=idx.device)).view(1, 1, T, T)

        # --- 3. 逐层前向 ---
        attn_list = []
        for block in self.blocks:
            if return_attn:
                x, attn = block(x, causal_mask, return_attn=True)
                attn_list.append(attn)
            else:
                x = block(x, causal_mask)

        # --- 4. 输出头 ---
        x = self.ln_f(x)                           # (B, T, d_model)
        logits = self.head(x)                     # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # CrossEntropyLoss 要求输入形状 (N, C)，标签形状 (N,)
            # 所以把 (B, T, V) 压成 (B*T, V)，标签压成 (B*T,)
            loss = F.cross_entropy(
                logits.reshape(B * T, -1),
                targets.reshape(B * T),
                ignore_index=-100,   # -100 位置的标签会被忽略，不计入 loss
            )

        if return_attn:
            return logits, loss, attn_list
        return logits, loss

    def num_parameters(self) -> int:
        """统计可训练参数总数（去重后的真实参数量，用于打印模型规模）。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        自回归生成：不断把"最后一个预测"喂回模型，直到生成够长的文本。

        idx: (B, T) 已有的 token 序列（prompt）
        返回: (B, T + max_new_tokens)

        temperature 控制随机性：
          - 低温度 -> 分布尖锐，倾向选最高概率的 token，输出保守/重复
          - 高温度 -> 分布平坦，输出多样但更容易胡言乱语
          - temperature=0 退化为贪心解码（argmax）
        top_k 只在概率最高的 k 个 token 中采样，是控制输出质量/多样性的常用手段。
        """
        self.eval()
        for _ in range(max_new_tokens):
            # 上下文不能超过 block_size，掐掉最左边的部分
            idx_cond = idx[:, -self.cfg.block_size:]

            logits, _ = self(idx_cond)

            # 只取最后一个位置的 logits：当前上下文下对下一个 token 的预测
            logits = logits[:, -1, :] / max(temperature, 1e-6)   # (B, vocab_size)

            if top_k is not None:
                # 保留概率最高的 k 个，其余置为 -inf
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = torch.softmax(logits, dim=-1)   # (B, vocab_size)

            # 按概率分布采样下一个 token
            next_token = torch.multinomial(probs, num_samples=1)   # (B, 1)

            # 拼接到序列末尾
            idx = torch.cat((idx, next_token), dim=1)

        return idx


# ----------------------------------------------------------------------------
# 自检入口：python model.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(1337)

    cfg = ModelConfig(vocab_size=65, block_size=32, n_layer=2, n_head=4,
                      d_model=64, d_ff=256)
    model = TransformerLM(cfg)

    print(f"模型参数量: {model.num_parameters() / 1e6:.2f} M")
    print(f"d_model={cfg.d_model}, n_head={cfg.n_head}, d_head={cfg.d_head}")

    idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, loss = model(idx, idx)
    print(f"logits 形状: {tuple(logits.shape)}   loss: {loss.item():.4f}")

    # 生成一小段看看
    out = model.generate(torch.randint(0, cfg.vocab_size, (1, 5)), max_new_tokens=20)
    print("生成序列长度:", out.shape)
