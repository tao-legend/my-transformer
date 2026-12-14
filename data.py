# -*- coding: utf-8 -*-
"""
data.py —— TinyShakespeare 字符级语言模型的数据管道

流程：
    1. 下载语料（或读取本地已有文件）      -> data/tinyshakespeare/input.txt
    2. 建立字符级词表（vocab）              -> 字符 <-> 整数的双向映射
    3. 整篇文本编码成一维 token id 张量
    4. 按块切分成训练集 / 验证集
    5. 随机采样 batch 供训练使用

为什么要用字符级（character-level）？
    词级（word-level）需要分词器，词表上万；字符级词表只有几十个，
    词表小 -> embedding 层小 -> 模型更容易训出效果，非常适合学习。
    缺点是序列更长（同样文本的 token 数更多），且没有"词"级别的语义。
"""

import os
import urllib.request

import torch

# TinyShakespeare 原始数据地址（约 1.1 MB 纯文本）
# 依次尝试多个源：GitHub Raw 在部分网络环境下连不上，jsDelivr CDN 通常可用
DATA_URLS = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt",
]

# 当网络不可用时的兜底语料，保证脚本仍然可以跑通整个流程
FALLBACK_TEXT = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them.

The rest is silence.
"""


def download_tinyshakespeare(data_dir: str = "data") -> str:
    """
    确保语料文件存在并返回其路径。

    优先使用本地已下载的文件（避免重复下载）；
    本地没有则尝试联网下载；下载失败则写入一段内置短文本作为兜底。
    """
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "tinyshakespeare.txt")

    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[data] 使用已有语料: {path}")
        return path

    print(f"[data] 正在下载 TinyShakespeare -> {path}")
    for url in DATA_URLS:
        try:
            urllib.request.urlretrieve(url, path)
            print(f"[data] 下载完成 ({os.path.getsize(path) / 1024:.0f} KB)，来源: {url}")
            return path
        except Exception as e:
            print(f"[data] 从 {url} 下载失败 ({e})，尝试下一个源")

    print("[data] 所有源都失败，改用内置兜底语料（仅够跑通流程，不足以训练出效果）")
    with open(path, "w", encoding="utf-8") as f:
        f.write(FALLBACK_TEXT.strip() + "\n")

    return path


class CharTokenizer:
    """
    字符级分词器。

    职责：建立 "字符 <-> id" 的双向映射。
      stoi: str -> int   (string to int)
      itos: int -> str   (int to string)

    TinyShakespeare 只用了约 65 个不同字符（含空格、换行、标点），
    所以 vocab_size 通常就是 65 左右。
    """

    def __init__(self, text: str):
        # set 去重 -> sorted 保证每次运行映射一致（否则训练和推理对不上）
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """文本 -> token id 列表"""
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        """token id 序列 -> 文本"""
        return "".join(self.itos[int(i)] for i in ids)


def load_data(data_dir: str = "data"):
    """
    加载并编码全部数据。

    返回:
        train_data: (N,)   torch.int64，训练集 token id
        val_data:   (M,)   torch.int64，验证集 token id
        tokenizer:  CharTokenizer
    """
    path = download_tinyshakespeare(data_dir)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # 90% 训练 / 10% 验证。切分点是随机的，边界处的少量跨界样本可忽略
    n_train = int(0.9 * len(data))
    train_data, val_data = data[:n_train], data[n_train:]

    print(f"[data] 词表大小: {tokenizer.vocab_size}")
    print(f"[data] 训练集: {len(train_data)} tokens, 验证集: {len(val_data)} tokens")
    return train_data, val_data, tokenizer


def get_batch(
    split: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
    generator: torch.Generator | None = None,
):
    """
    随机抽取一个 batch。

    语言模型的训练样本构造（这是最该理解清楚的一步）：

        文本:  h e l l o
        输入:  h e l l      <- 位置 0..T-1
        目标:  e l l o      <- 位置 1..T
                    ↑
             目标[i] 就是输入[i+1]，即"预测下一个字符"

    实现方式：在长序列上随机取一个偏移量，然后连续切两段：
        x = data[i : i+block_size]
        y = data[i+1 : i+1+block_size]

    返回:
        x: (batch_size, block_size) 输入
        y: (batch_size, block_size) 目标（已右移一位）
    """
    data = train_data if split == "train" else val_data

    # 语料太短时（兜底语料、或用户设了很大的 block_size）自动截断，
    # 否则后面 randint 的上界会变成负数而报错
    block_size = min(block_size, len(data) - 1)

    # 随机选 batch_size 个起始位置。
    # 减 block_size+1 是为了保证 y 的最后一位 data[i+block_size] 也存在
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)

    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])

    return x.to(device), y.to(device)
