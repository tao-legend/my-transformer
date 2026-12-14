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
python3 --version             # 看 Python 版本
```

`nvidia-smi` 输出的 `CUDA Version` 是**驱动支持的最高 CUDA 版本**，
不是已安装的 CUDA Toolkit 版本。PyTorch 自带 CUDA 运行时，只要驱动版本够新即可。

> **Python 版本要求**：torch 2.9+ 要求 Python ≥ 3.10；torch 2.15 起要求 Python ≥ 3.11
> （3.10 已于 2026-10 EOL）。本项目服务器是 Python 3.12.16，无任何兼容问题。

### 2. 创建虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows 用 .venv\Scripts\activate
pip install --upgrade pip
```

### 3. 安装 PyTorch（关键：选对 CUDA 版本）

**RTX 3090 是 Ampere 架构（sm_86），CUDA 12.x / 13.x 全部官方 wheel 都包含它的编译产物，
所以选版本时唯一需要看的是「驱动版本」，而不是显卡型号。**

先在服务器上跑这两条命令：

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv   # 驱动版本号
nvidia-smi | head -n 3                                    # 右上角 CUDA Version
python3 --version                                          # Python 版本
```

**决定权在驱动版本**（nvidia-smi 右上角那个 `CUDA Version` 是驱动支持的最高 CUDA 版本）：

| 驱动显示的 CUDA Version | 说明 | 装哪个 |
|---|---|---|
| ≥ 12.8（驱动 ≥ 570） | 驱动很新 | `cu128` |
| 12.4 ~ 12.7（驱动 550~569） | 较新 | `cu126` |
| 11.8 ~ 12.3（驱动 ≥ 525） | 中等 | `cu126`（CUDA 12 有 minor version compatibility，向上兼容） |
| < 11.8（驱动 < 525） | 很旧，需先升级驱动 | `cu118`（只到 torch 2.7.1） |

### 本项目的确定方案（已按实际服务器信息核对）

已确认的服务器环境：

```
主机: liuyue@liuyue-X299-UD4-Pro     工作目录: ~/projects/3MTI
Driver Version: 570.133.07            CUDA Version: 12.8
GPU: NVIDIA GeForce RTX 3090          显存: 24576 MiB
Python 3.12.16
```

**结论：装 `cu128`，并锁定 torch 版本。**

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

理由（每一条都经过核对）：

- **驱动 570.133.07 原生支持 CUDA 12.8**，`cu128` wheel 是精确匹配，无需任何兼容层。
- **`cu128` 索引里 cp312 + linux x86_64 的最高版本就是 2.11.0**
  （可选：2.7.0 / 2.7.1 / 2.8.0 / 2.9.0 / 2.9.1 / 2.10.0 / 2.11.0）。
  2.12+ 只有 cu126/cu130 等其他索引的版本，且 cu128 官方源已停止更新。
- **sm_86 在 12.8 构建里确实存在**。PyTorch 官方构建脚本里：
  `TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0;10.0"`，CUDA 12.8 分支再追加 `;12.0`（Blackwell）。
  注释明确写着 `8.6 (x86_64 RTX 3090/A6000 only)` —— 3090 名字直接写在注释里。
- **Python 3.12.16 完全匹配** cp312 wheel。

#### 各 CUDA 索引可用版本速查（Python 3.12 + linux x86_64）

实测 PyTorch 官方 wheel 索引的结果，可按需选：

| 索引 | 可用的 torch 版本 | 最高版本 | 你的驱动能用吗 |
|---|---|---|---|
| `cu118` | 2.7.0, 2.7.1 | 2.7.1 | 能（老版本备选） |
| `cu126` | 2.6.0, 2.7.0, 2.7.1, 2.8.0, 2.9.0, 2.9.1, 2.10.0, 2.11.0, 2.12.0, 2.12.1, 2.13.0, 2.14.0, 2.14.1 | 2.14.1 | 能（CUDA 12 minor version compatibility） |
| `cu128` | 2.7.0, 2.7.1, 2.8.0, 2.9.0, 2.9.1, 2.10.0, 2.11.0 | **2.11.0** | 能（精确匹配，**推荐**） |
| `cu130` | 2.9.0, 2.9.1, 2.10.0, 2.11.0, 2.12.0, 2.12.1, 2.13.0, 2.14.0, 2.14.1 | 2.14.1 | **不能**，CUDA 13.x 要求驱动 ≥ 580 |
| `cu132` | 2.12.0 ~ 2.15.0 | 2.15.0 | **不能**，同上 |
| `cu134` | 2.15.0 | 2.15.0 | **不能**，同上 |

**为什么 cu128 是最优解**：它既与驱动精确匹配，又包含 3090 的 sm_86 内核。
想用更新的 torch 可以选 `cu126` + `torch==2.14.1`（同样是 CUDA 12，驱动 570 满足
minor version compatibility，能正常跑）：

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

注意 **torch 2.15 起官方不再提供 cu126 wheel**（默认转 CUDA 13.2），
而 CUDA 13.x 要求驱动 ≥ 580，你的 570 驱动**装不了**。所以 cu126 的天花板是 2.14.1。

#### 容易踩的坑

- **不要用 `pip install torch` 不带 index-url**。PyPI 上的默认 wheel 从 2.15 起
  是 CUDA 13.2 构建，会因为驱动只有 570 而直接报
  `CUDA error: no kernel image is available for execution on the device`。
  **必须显式指定 `--index-url .../whl/cu128`**。
  这个报错很有迷惑性——看着像显卡不支持，实际是驱动版本对不上。
- **不要用 conda 装官方 PyTorch**。官方 conda channel 在 2.5 之后已停止发布
  （`conda install pytorch` 装到的会是社区包或旧版）。用 pip 装。
- **不需要单独装 CUDA Toolkit**。PyTorch wheel 自带 CUDA 运行时和 cuDNN，
  装 toolkit 是白占磁盘。
- **不要用 `pip install -r requirements.txt` 来装 torch**。该文件里的 `torch>=2.0`
  会从 PyPI 拉默认 wheel（CUDA 13.2），必须先按上面的命令单独装好 torch。
- **你的显卡已经有 8.7 GB 显存被占用**（`8783MiB / 24576MiB`，可能是别的进程）。
  训练前先 `nvidia-smi` 确认一下，避免 OOM。

装完验证：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

必须看到 `True` 和 `NVIDIA GeForce RTX 3090`。

再确认一下编译目标里确实包含 3090 的 sm_86（打印出 `sm_86` 才算真正支持）：

```bash
python -c "import torch; print(torch.cuda.get_arch_list())"
```

输出里应包含 `'sm_86'`。

### 4. 安装其余依赖

```bash
pip install numpy matplotlib
```

### 完整命令（复制粘贴即可）

在你的服务器上（`~/projects/3MTI`）：

```bash
# 1. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 2. 安装 PyTorch（必须带 --index-url，否则会装到 CUDA 13.2 版本导致驱动不兼容）
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

# 3. 其余依赖
pip install numpy matplotlib

# 4. 验证
python -c "import torch; print(torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print('架构:', torch.cuda.get_arch_list())"
```

预期输出：

```
2.11.0+cu128
CUDA可用: True
NVIDIA GeForce RTX 3090
架构: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
```

> 显存提示：`nvidia-smi` 显示已有 8783MiB 被占用（24576MiB 总量）。
> 训练前确认一下是哪个进程：
> `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`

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

在**本地 Windows** 的 PowerShell 里执行（把 `liuyue@服务器IP` 换成你的实际地址）：

```powershell
scp d:\dev\learncode\my-transformer\*.py            liuyue@服务器IP:~/projects/3MTI/
scp d:\dev\learncode\my-transformer\requirements.txt liuyue@服务器IP:~/projects/3MTI/
```

> 不用传 `.venv/`、`data/`、`out/` —— 虚拟环境在服务器上重建，
> 语料会自动下载，训练产物是本地产物。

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
- PyTorch 装成了 CPU 版。执行 `pip uninstall torch -y` 后按上面的命令重装 CUDA 版。
- 检查是不是装在了错误的虚拟环境里：`which python`、`pip -V`。
- 检查版本号里有没有 `+cu128` 后缀：`python -c "import torch; print(torch.__version__)"`。
  如果打印的是 `2.15.0`（没有 `+cu` 后缀），说明装的是 PyPI 默认 wheel，
  需要重新用 `--index-url .../whl/cu128` 安装。

**`CUDA error: no kernel image is available for execution on the device`**
- **几乎都是驱动版本对不上**，不是显卡坏了。
- 本项目服务器驱动 570 只支持到 CUDA 12.8。如果你装的是 torch 2.15+（CUDA 13.2 构建），
  就会报这个错。解法：`pip uninstall torch -y` 后重装
  `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`。
- 也可能是显卡架构不在编译列表里。检查 `python -c "import torch; print(torch.cuda.get_arch_list())"`
  是否包含 `'sm_86'`（3090 的架构）。

**CUDA out of memory**
- 减小 `--batch_size`（显存不够时它最有效）。
- 减小 `--block_size`（注意力矩阵是 O(T²) 显存）。
- 你这张卡已有 8.7 GB 被别的进程占用，先
  `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` 查清楚。
- 加 `--device cpu` 强制用 CPU 验证流程。

**下载语料失败**
- `data.py` 已经配了 GitHub Raw + jsDelivr 两个源，两个都不行就手动下载
  `https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt`
  存成 `data/tinyshakespeare.txt`。

**生成的内容是一堆乱码**
- 训练步数太少。字符级模型至少要几千步才能学到英文的词形规律。
- 看 `out/train_log.txt` 里 val loss 是否还在下降；val loss 应该在 1.5 左右才算学到了英文结构。

**`pip install` 报 `No matching distribution found`**
- Python 版本太老。torch 2.9+ 需要 Python ≥ 3.10，torch 2.15 起需要 ≥ 3.11。
- 也可能是 index-url 写错了，或者指定了不存在的 torch 版本号。
  对照上面「各 CUDA 索引可用版本速查」表里的版本号。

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
