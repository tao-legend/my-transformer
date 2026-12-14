# my-transformer

从零手写一个 **Transformer（Decoder-only / GPT 风格）语言模型**，全部代码带中文注释。

**核心目标不是"跑通"，而是"看懂"**——所以注意力机制的每一个中间步骤都显式写出来，
不使用 `nn.MultiheadAttention` 这类高级封装，每一步都标注了张量形状，
方便你对照论文公式逐行阅读。

---

## 目录

- [实现内容](#实现内容)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [核心实现要点](#核心实现要点)
- [验证脚本：为什么它比"能跑"更重要](#验证脚本为什么它比能跑更重要)
- [训练参考](#训练参考)
- [采样生成](#采样生成)
- [文档](#文档)

---

## 实现内容

| 组件 | 说明 |
|---|---|
| **单头自注意力** | `SingleHeadSelfAttention` —— Q/K/V 投影、缩放点积、掩码、softmax、加权求和，全部手写 |
| **多头自注意力** | `MultiHeadSelfAttention` —— 把 `d_model` 切成 `n_head` 份并行计算再拼接 |
| **Transformer Block** | `TransformerBlock` —— 多头注意力 + 前馈网络 + 残差连接 + LayerNorm |
| **前馈网络** | `FeedForward` —— `d_model → d_ff → d_model`，GELU 激活 |
| **位置编码** | `PositionalEncoding` —— 论文原版正弦编码 |
| **完整语言模型** | `TransformerLM` —— Embedding + N×Block + 输出头 + 因果掩码 + 采样生成 |
| **数据管道** | 字符级词表、batch 采样、语料自动下载 |
| **训练循环** | warmup + 余弦退火 LR、AdamW 分组权重衰减、梯度裁剪、断点续训 |
| **推理采样** | temperature / top-k 采样 |
| **正确性验证** | 5 组测试，含单头多头等价性与因果性验证 |

训练任务：TinyShakespeare **字符级**语言模型（词表仅 65 个字符）。

---

## 快速开始

### 本地（Windows）

项目使用**项目内的 `.venv`**（在 D 盘），不要用系统 Python，避免污染 C 盘。

```powershell
cd d:\dev\learncode\my-transformer

# 一次性：创建虚拟环境并装依赖（CPU 版，仅用于验证流程）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy matplotlib --index-url https://download.pytorch.org/whl/cpu

# 跑测试（1 分钟）
.\.venv\Scripts\python.exe test_model.py --visualize

# 跑一次小规模训练确认流程通
.\.venv\Scripts\python.exe train.py --iters 200 --d_model 64 --n_layer 2 --n_head 4 --d_ff 256 --batch_size 32

# 生成文本
.\.venv\Scripts\python.exe sample.py
```

在 VS Code 里选 `.venv\Scripts\python.exe` 作为解释器（Ctrl+Shift+P → Python: Select Interpreter）。

### 服务器（RTX 3090）

服务器环境：驱动 570.133.07 / CUDA 12.8 / RTX 3090 (sm_86) / Python 3.12.16。

```bash
cd ~/projects/3MTI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 必须带 --index-url，否则会装到 CUDA 13.2 构建，跟 570 驱动不兼容
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib

# 验证
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

预期输出 `2.11.0+cu128`、`True`，且架构列表包含 `'sm_86'`。

然后：

```bash
python test_model.py --visualize   # 先验证实现正确
python train.py --iters 5000        # nano 配置，3090 上几分钟
python sample.py                    # 看生成效果
```

> ⚠️ 不要用 `pip install -r requirements.txt` 装 torch。原因见
> [requirements.txt](requirements.txt) 顶部的警告。

---

## 项目结构

```
my-transformer/
├── model.py           模型定义（单头/多头注意力、Block、位置编码、完整 LM）
├── data.py            数据管道（语料下载、字符级词表、batch 采样）
├── train.py           训练循环（warmup+余弦 LR、梯度裁剪、checkpoint）
├── sample.py          推理采样（temperature / top-k）
├── test_model.py      正确性验证（形状、等价性、因果性、可视化）
├── notebooks/         Jupyter 实验笔记
├── requirements.txt   依赖声明
├── DEPLOY.md          服务器部署完整指南
└── .gitignore         排除 .venv / data / out / *.pt
```

---

## 核心实现要点

### 注意力公式与代码的对应

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

对应 [model.py](model.py) 里的四步：

```python
q = self.q_proj(x)                                # (B, T, d_head)
k = self.k_proj(x)
v = self.v_proj(x)

scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)   # (B, T, T)

if mask is not None:
    scores = scores.masked_fill(mask == 0, float("-inf"))

attn_weights = torch.softmax(scores, dim=-1)       # (B, T, T)
out = torch.matmul(attn_weights, v)                # (B, T, d_head)
```

**为什么要除以 `sqrt(d_head)`**：`d_head` 越大，`Q·K` 的方差越大，softmax 输入过大会导致梯度过小。
除以 `sqrt(d_head)` 把方差拉回 1 附近，这叫"缩放点积注意力"。

### 多头的维度变换

```
d_model = n_head * d_head          例如 d_model=128, n_head=8 → d_head=16

(B, T, d_model)  --view-->  (B, T, n_head, d_head)  --transpose-->  (B, n_head, T, d_head)
                                                            ↓ 逐头并行做注意力
(B, n_head, T, d_head)  --transpose-->  (B, T, n_head, d_head)  --view-->  (B, T, d_model)
```

常见误解：**多头 ≠ 多个注意力模块串联**。多头是把 `d_model` 切成 `n_head` 份并行计算，再拼接。

### Transformer Block（Post-LN，与原论文一致）

```python
x = x + self.attn(self.ln1(x), mask)   # 残差 + 多头注意力
x = x + self.ffn(self.ln2(x))          # 残差 + 前馈网络
```

三个关键组件：

- **残差连接**：让梯度能"抄近路"回传，是训练深层 Transformer 的关键
- **LayerNorm**：在单个样本的特征维内做标准化，不受 batch 大小影响
- **Dropout**：随机丢弃，防过拟合

> 现代 LLM（GPT-2 之后）多用 **Pre-LN**（先归一化再进子层），训练更稳定。
> 本项目为与论文对齐采用 Post-LN，两种结构的核心组件完全相同。

### 因果掩码

Decoder-only 只能"看左边"。掩码用 `torch.tril` 生成：

```python
causal_mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
```

`mask[i, j] = 1` 当且仅当 `j <= i`。被屏蔽的位置填 `-inf`，softmax 后权重为 0。

这样"预测下一个 token"就变成了一个**可以并行训练**的分类问题——这正是 GPT 能吃满算力的原因。

### 语言模型的训练样本构造

```
文本:  h e l l o
输入:  h e l l        <- 位置 0..T-1
目标:  e l l o        <- 位置 1..T
              ↑
       目标[i] 就是输入[i+1]，即"预测下一个字符"
```

对应 [data.py](data.py) 里：

```python
x = torch.stack([data[i : i + block_size] for i in ix])
y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
```

---

## 验证脚本：为什么它比"能跑"更重要

光看"能跑"是不够的。`test_model.py` 做 5 组验证，每一组都在检查一个具体设计：

### 1. 形状验证

每个张量的形状是否和设计一致？维度搞错是最常见的 bug。

### 2. 单头 vs 多头等价性 ⭐

当 `n_head=1` 时，多头注意力的结果应该和单头注意力**逐元素完全一致**。

```python
multi.q_proj.load_state_dict(single.q_proj.state_dict())
# ...
diff_out = (out_s - out_m).abs().max().item()   # 期望 0.000e+00
```

这是验证多头实现没写错**最锋利的手段**：如果切分/转置/拼接逻辑有误，这个测试立刻失败。

### 3. 因果性验证 ⭐

改动输入中第 7 个 token，第 0~6 位的输出必须**完全不变**，第 7 位及之后必须变化。

- 前面变了 → 因果掩码失效，模型偷看了未来
- 后面没变 → 信息根本没传下去，模型是坏的

### 4. 数值稳定性

loss 无 NaN/Inf，且所有参数都能正常回传梯度。

### 5. 注意力可视化

生成 `attention_heatmap.png`。**图像应严格呈下三角**（右上角为 0），
这直观证明了因果掩码生效。

---

## 训练参考

### 默认配置（nano 级）

```
d_model=128   n_layer=6   n_head=8   d_head=16   d_ff=512   block_size=256
vocab_size=65   dropout=0.1   tie_weights=True
```

参数量约 1.20 M，3090 上 5000 步约几分钟。

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--iters` | 3000 | 总训练步数 |
| `--batch_size` | 64 | 每步 batch 大小 |
| `--lr` | 3e-4 | 峰值学习率 |
| `--warmup` | 200 | 学习率预热步数 |
| `--grad_clip` | 1.0 | 梯度裁剪阈值 |
| `--dropout` | 0.1 | dropout 比例 |
| `--eval_interval` | 250 | 验证间隔 |
| `--resume` | — | 从 checkpoint 断点续训 |

### 三个必懂的概念

**1. warmup + 余弦退火**

```python
if step < args.warmup:
    return args.lr * (step + 1) / args.warmup   # 预热：线性升到 lr
# 余弦：从 lr 平滑降到 min_lr
decay_ratio = (step - args.warmup) / max(1, args.iters - args.warmup)
return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * decay_ratio))
```

预热的原因：训练初期参数随机，梯度方向不可靠，大学习率容易把模型带偏。

**2. 训练循环的 5 步**（缺一不可）

```python
x, y = get_batch(...)      # 1. 取 batch
logits, loss = model(x, y) # 2. 前向传播
optimizer.zero_grad()      # 3. 清空梯度（PyTorch 梯度默认累加 +=）
loss.backward()            # 4. 反向传播
optimizer.step()           # 5. 更新参数
```

**3. AdamW 的权重衰减分组**

只对 2 维参数（权重矩阵）做 weight decay，对 bias 和 LayerNorm 的一维参数不衰减
——这是 BERT/GPT 论文的标准做法。

---

## 采样生成

```bash
python sample.py
python sample.py --prompt "KING RICHARD:" --max_new_tokens 1000 --temperature 0.8 --top_k 40
python sample.py --n_samples 3 --temperature 1.0   # 多采样几段对比
```

**temperature 控制随机性**：

- 低温度 → 分布尖锐，倾向选最高概率 token，输出保守/重复
- 高温度 → 分布平坦，输出多样但更容易胡言乱语
- `temperature=0` 退化为贪心解码（argmax）

**top-k** 只在概率最高的 k 个 token 中采样，是控制输出质量/多样性的常用手段。

---

## 文档

- **[DEPLOY.md](DEPLOY.md)** —— 服务器部署完整指南：环境准备、PyTorch CUDA 版本选择、
  代码传输、常见问题排查
- **[requirements.txt](requirements.txt)** —— 依赖声明（含 torch 安装警告）

---

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) —— Transformer 原始论文
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) —— 逐行注释版实现
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) —— 图解版
- [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) —— 极简现代实现
- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
