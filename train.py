"""Karpathy 最终字符级 GPT-like 模型：逐步搭建版。

当前阶段在数据 batch 之后加入 Token Embedding 和 Position Embedding。
本项目明确跳过 Bigram 基线；后续会在同一个文件中继续加入 Attention。
"""

from pathlib import Path

import torch
import torch.nn as nn


# -----------------------------------------------------------------------------
# 1. 当前小模型的基础配置
# -----------------------------------------------------------------------------

# 一次并排处理 16 包彼此独立的文本片段。
BATCH_SIZE = 16

# 每包有 32 个字符位置；最终模型一次最多读取 32 个位置。
BLOCK_SIZE = 32

# 每个字符位置进入 Transformer 后，用 64 个数字表示。
N_EMBD = 64

# 固定随机种子，方便重复运行时得到相同的随机 batch。
torch.manual_seed(1337)

# 有可用 CUDA 时使用 GPU，否则使用 CPU。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------------------------------------------------------
# 2. 读取 Tiny Shakespeare 原始文本
# -----------------------------------------------------------------------------

# __file__ 是当前 train.py 的位置。
PROJECT_DIR = Path(__file__).resolve().parent

# 数据位于项目内部，使仓库被单独克隆后仍能运行。
# 首次运行前执行 python prepare_data.py 下载 Tiny Shakespeare 数据集。
DATA_PATH = PROJECT_DIR / "data" / "input.txt"

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"未找到数据文件：{DATA_PATH}。请先在项目根目录运行：python prepare_data.py"
    )

# text 是 str：Tiny Shakespeare 的全部原始字符。
text = DATA_PATH.read_text(encoding="utf-8")


# -----------------------------------------------------------------------------
# 3. 建立字符词表与双向编号表
# -----------------------------------------------------------------------------

# chars：文本中出现过的不同字符，去重后按固定顺序排列。
chars = sorted(list(set(text)))
VOCAB_SIZE = len(chars)

# stoi：字符 → 整数 ID；itos：整数 ID → 字符。
stoi = {}
itos = {}

for token_id, character in enumerate(chars):
    stoi[character] = token_id
    itos[token_id] = character


def encode(string):
    """把字符串逐字符翻译成整数 ID 列表。"""

    token_ids = []

    for character in string:
        token_id = stoi[character]
        token_ids.append(token_id)

    return token_ids


def decode(token_ids):
    """把整数 ID 序列翻译回人类可读的字符串。"""

    characters = []

    for token_id in token_ids:
        character = itos[token_id]
        characters.append(character)

    return "".join(characters)


# -----------------------------------------------------------------------------
# 4. 整份文本变成张量，并切分训练集和验证集
# -----------------------------------------------------------------------------

# data 是一维 long 张量；每个元素是一个字符 ID，而不是 Embedding 向量。
data = torch.tensor(encode(text), dtype=torch.long)

# 前 90% 用于训练参数，后 10% 留作验证。
split_index = int(0.9 * len(data))
train_data = data[:split_index]
val_data = data[split_index:]


# -----------------------------------------------------------------------------
# 5. 从长 ID 题库随机抽取一批 xb / yb
# -----------------------------------------------------------------------------

def get_batch(split):
    """从训练集或验证集随机抽取一批输入题 xb 和正确答案 yb。"""

    if split == "train":
        source_data = train_data
    else:
        source_data = val_data

    # 随机产生 BATCH_SIZE 个合法起点。
    starts = torch.randint(
        len(source_data) - BLOCK_SIZE,
        (BATCH_SIZE,),
    )

    x_pieces = []
    y_pieces = []

    for start_tensor in starts:
        # start_tensor 是只装一个整数的 0 维张量；item() 取出普通 Python 整数。
        start = start_tensor.item()

        # 一包 x：从起点连续取 BLOCK_SIZE 个字符 ID。
        one_x = source_data[start : start + BLOCK_SIZE]

        # 同一包 y：整体向后错开一个字符，保存每个位置的正确下一 ID。
        one_y = source_data[start + 1 : start + BLOCK_SIZE + 1]

        x_pieces.append(one_x)
        y_pieces.append(one_y)

    # 16 条一维片段按行堆叠，得到二维 (B,T) 张量。
    x = torch.stack(x_pieces)
    y = torch.stack(y_pieces)

    # 模型和数据必须位于同一计算设备。
    x = x.to(DEVICE)
    y = y.to(DEVICE)

    return x, y


# -----------------------------------------------------------------------------
# 6. 最终 GPT-like 模型的起点：Token Embedding + Position Embedding
# -----------------------------------------------------------------------------

# class 在这里定义“模型蓝图”；括号中的 nn.Module 是它继承的 PyTorch 父类。
class GPTLanguageModel(nn.Module):
    """逐步搭建的最终字符级 GPT-like Transformer。"""

    def __init__(self):
        # 创建 GPTLanguageModel() 时，Python 会自动执行 __init__。
        # self 表示这一次实际创建出来的模型对象；后续各层都挂在 self 上。

        # super() 指向父类 nn.Module；调用父类的 __init__ 完成 PyTorch
        # 内部初始化。这样下方两张 Embedding 表才会被登记为可训练层，
        # model.parameters()、model.to(DEVICE) 和保存/加载参数才能正常工作。
        super().__init__()

        # W_E：(65,64)。每个字符 ID 查出一个 64 维 Token 向量。
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)

        # W_P：(32,64)。每个位置编号查出一个 64 维 Position 向量。
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)

    def forward(self, idx, targets=None):
        """把字符 ID 变成同时包含字符与位置信息的向量。"""

        # idx 的 shape 是 (B,T)；每个格子仍只是一个字符 ID。
        batch_size, sequence_length = idx.shape

        if sequence_length > BLOCK_SIZE:
            raise ValueError(
                f"序列长度 {sequence_length} 超过 BLOCK_SIZE={BLOCK_SIZE}"
            )

        # 同一个字符无论出现在哪个位置，都从 W_E 查同一个 Token 向量。
        # (B,T) → (B,T,64)
        token_embedding = self.token_embedding_table(idx)

        # 位置编号是 0,1,...,T-1；整批样本共享同一套位置编号。
        # (T,) → (T,64)
        position_ids = torch.arange(sequence_length, device=idx.device)
        position_embedding = self.position_embedding_table(position_ids)

        # PyTorch 会把 (T,64) 的位置向量应用到每个 batch。
        # (B,T,64) + (T,64) → (B,T,64)
        x = token_embedding + position_embedding

        # targets 当前不参与 Embedding；加入 loss 时才会使用。
        return x


# -----------------------------------------------------------------------------
# 7. 当前检查点：确认 (B,T) 字符 ID 已变成 (B,T,64) 位置向量
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    xb, yb = get_batch("train")

    model = GPTLanguageModel()
    model = model.to(DEVICE)

    # 调用 model(...) 会自动进入 GPTLanguageModel.forward(...)。
    x = model(xb, yb)

    print("device:", DEVICE)
    print("文本字符数:", len(text))
    print("词表大小:", VOCAB_SIZE)
    print("xb.shape:", xb.shape)
    print("yb.shape:", yb.shape)
    print("Embedding 后 x.shape:", x.shape)
    print("第 0 包 xb 的前 8 个 ID:", xb[0, :8].tolist())
    print("第 0 包 yb 的前 8 个 ID:", yb[0, :8].tolist())

    # 当前停止线：这里已有两张 Embedding 表，但还没有 Attention、loss 或优化器。
    # 下一步会把 x 送入最终模型的 Attention，不加入 Bigram 查表模型。
