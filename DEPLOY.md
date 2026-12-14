# 部署到 RTX 3090 服务器

本文件只覆盖两件事：**把代码传上去** 和 **在 GPU 上跑起来**。
模型内部原理请看各源码文件里的中文注释。

---

## 零、本地开发环境（Windows）

本项目**始终使用项目内的 `.venv`**（位于 D 盘），不要用系统 Python，
否则 torch + numpy + matplotlib 会往 C 盘系统环境里塞进近 1 GB。

```powershell
cd d:\dev\learncode\my-transformer

# 一次性：创建虚拟环境并装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy matplotlib --index-url https://download.pytorch.org/whl/cpu

# 之后每次运行，都用 .venv 里的解释器
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe sample.py
.\.venv\Scripts\python.exe test_model.py --visualize
```

在 VS Code 里选中 `.venv\Scripts\python.exe` 作为解释器（Ctrl+Shift+P →
Python: Select Interpreter），之后直接点运行按钮就会自动用 venv。

> `requirements.txt` 里只有 `numpy` 和 `matplotlib` 是通用的；
> `torch` 建议用上面的 `--index-url` 命令装，以便指定 CPU / CUDA 版本。

---

## 一、环境准备（服务器，只需做一次）

### 1. 确认服务器环境

```bash
nvidia-smi                    # 看驱动版本和 GPU 状态
python3 --version             # 建议 3.9+
```

`nvidia-smi` 输出的 `CUDA Version` 是**驱动支持的最高 CUDA 版本**，
不是已安装的 CUDA Toolkit 版本。PyTorch 自带 CUDA 运行时，只要驱动版本够新即可。

### 2. 创建虚拟环境

```bash
python3 -m venv venv
source venv/bin/activate        # Windows 用 venv\Scripts\activate
pip install --upgrade pip
```

### 3. 安装 PyTorch（关键：选对 CUDA 版本）

先看 `nvidia-smi` 里的 CUDA 版本号，然后对照：

| 驱动显示的 CUDA 版本 | 安装命令 |
|---|---|
| 11.8 ~ 12.4 | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| 12.4 ~ 12.8 | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| 驱动更新（CUDA 12.8+） | `pip install torch --index-url https://download.pytorch.org/whl/cu128` |

装完验证：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

必须看到 `True` 和 `NVIDIA GeForce RTX 3090`。

### 4. 安装其余依赖

```bash
pip install numpy matplotlib
```

---

## 二、传输代码

### 方式 A：git（推荐，有版本管理）

本地：

```bash
cd d:/dev/learncode/my-transformer
git init
git add .          # .gitignore 已排除 .venv / data / out / *.pt
git commit -m "从零实现 Transformer"
git remote add origin git@github.com:你的用户名/my-transformer.git
git push -u origin main
```

服务器：

```bash
git clone git@github.com:你的用户名/my-transformer.git
cd my-transformer
```

> `.gitignore` 已排除 `.venv/`、`data/`、`out/`、`*.pt`，不会把虚拟环境和
> 训练产物传到仓库里。

### 方式 B：scp（简单直接）

在**本地 Windows** 的 PowerShell 里执行：

```powershell
scp d:\dev\learncode\my-transformer\*.py user@服务器IP:~/my-transformer/
scp d:\dev\learncode\my-transformer\requirements.txt user@服务器IP:~/my-transformer/
```

### 方式 C：远程 VS Code / JupyterLab 直接上传

把 `model.py`、`data.py`、`train.py`、`sample.py`、`test_model.py`、`requirements.txt`
这几个文件拖进服务器上的目录即可（`.venv/` 不要传）。

> 语料文件不用传：`data.py` 会自动下载（已内置 GitHub Raw 和 jsDelivr 两个源，
> 网络受限时可用 `data.py` 里的 `DATA_URLS` 换成本地可达的镜像）。
> 也可以手动下载后放进 `data/tinyshakespeare.txt`。

---

## 三、跑起来

### 步骤 1：先验证实现正确性（不需要 GPU，1 分钟）

```bash
python test_model.py --visualize
```

这个脚本会检查：
- 各个张量的形状是否正确
- **单头注意力与多头注意力（n_head=1）是否完全等价** —— 这是验证多头实现没写错最锋利的手段
- **因果性**：改动后面的 token，前面的输出必须完全不变
- 注意力权重每行是否归一化到 1、梯度是否正常回传
- 额外保存一张注意力热力图 `attention_heatmap.png`

全部通过才会打印"全部测试通过"。**先跑这一步再训练，能省掉大量排查时间。**

### 步骤 2：先跑一次小规模训练确认流程通

```bash
python train.py --iters 200 --d_model 64 --n_layer 2 --n_head 4 --d_ff 256 --batch_size 32
```

### 步骤 3：正式训练

```bash
# nano 级配置（默认），3090 上几分钟
python train.py --iters 5000

# 想练更大的模型
python train.py --iters 20000 --d_model 512 --n_layer 8 --n_head 8 --d_ff 2048 --batch_size 32
```

训练时在另一个终端用 `watch -n 1 nvidia-smi` 看 GPU 占用和显存。

### 步骤 4：生成文本

```bash
python sample.py
python sample.py --prompt "KING RICHARD:" --max_new_tokens 1000 --temperature 0.8 --top_k 40
python sample.py --n_samples 3 --temperature 1.0   # 多采样几段对比
```

### 步骤 5：查看训练曲线

`train.py` 会把每一步的 loss 写进 `out/train_log.txt`：

```bash
cat out/train_log.txt
```

---

## 四、常见问题

**`torch.cuda.is_available()` 返回 False**
- PyTorch 装成了 CPU 版。执行 `pip uninstall torch -y` 后按上面表格重装 CUDA 版。
- 检查是不是装在了错误的虚拟环境里：`which python`、`pip -V`。

**CUDA out of memory**
- 减小 `--batch_size`（显存不够时它最有效）。
- 减小 `--block_size`（注意力矩阵是 O(T²) 显存）。
- 加 `--device cpu` 强制用 CPU 验证流程。

**下载语料失败**
- `data.py` 已经配了 GitHub Raw + jsDelivr 两个源，两个都不行就手动下载
  `https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt`
  存成 `data/tinyshakespeare.txt`。

**生成的内容是一堆乱码**
- 训练步数太少。字符级模型至少要几千步才能学到英文的词形规律。
- 看 `out/train_log.txt` 里 val loss 是否还在下降；val loss 应该在 1.5 左右才算学到了英文结构。

**想用自己训好的模型继续训练（断点续训）**
已内置支持，加 `--resume` 即可（会恢复模型权重、优化器状态和已完成步数，
学习率曲线也按全局步数连续接续）：

```bash
python train.py --iters 20000 --resume
```

注意续训时 `--iters` 填的是**总步数**而不是还要再跑多少步。

---

## 五、文件说明

| 文件 | 作用 |
|---|---|
| `model.py` | 模型定义：单头/多头自注意力、FeedForward、TransformerBlock、位置编码、完整 LM。含详细中文注释 |
| `data.py` | 数据管道：下载语料、字符级词表、batch 采样 |
| `train.py` | 训练循环：warmup + 余弦 LR、梯度裁剪、验证、checkpoint |
| `sample.py` | 推理：temperature / top-k 采样生成文本 |
| `test_model.py` | 正确性验证：形状、单头多头等价性、因果性、注意力可视化 |
