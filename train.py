"""Karpathy 最终字符级 GPT-like 模型：逐步搭建版。

当前阶段已经分开实现 Embedding、四头因果 Attention 和 FeedForward。
本项目明确跳过 Bigram 基线；后续会用残差连接和 LayerNorm 组成 Block。
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# 核心变量、运算顺序和 shape 表达以当前主控笔记为准；
# 为初学阶段保留的教学展开统一记录在 README 中。


# -----------------------------------------------------------------------------
# 1. 当前小模型的基础配置
# -----------------------------------------------------------------------------

# 一次并排处理 16 包彼此独立的文本片段。
batch_size = 16

# 每包有 32 个字符位置；最终模型一次最多读取 32 个位置。
block_size = 32

# 每个字符位置进入 Transformer 后，用 64 个数字表示。
n_embd = 64

# 最终模型有 4 个独立 head，所以每个 head 使用 64÷4=16 维。
n_head = 4
head_size = n_embd // n_head

# 与笔记中的完成版一致；0.0 表示当前不实际丢弃任何连接。
dropout = 0.0

# 固定随机种子，方便重复运行时得到相同的随机 batch。
torch.manual_seed(1337)

# 有可用 CUDA 时使用 GPU，否则使用 CPU。
device = "cuda" if torch.cuda.is_available() else "cpu"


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
vocab_size = len(chars)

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

# 与笔记一致，n 是训练集与验证集的切分位置。
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


# -----------------------------------------------------------------------------
# 5. 从长 ID 题库随机抽取一批 xb / yb
# -----------------------------------------------------------------------------

def get_batch(split):
    """从训练集或验证集随机抽取一批输入题 xb 和正确答案 yb。"""

    if split == "train":
        source_data = train_data
    else:
        source_data = val_data

    # 随机产生 batch_size 个合法起点。
    starts = torch.randint(
        len(source_data) - block_size,
        (batch_size,),
    )

    x_pieces = []
    y_pieces = []

    for start_tensor in starts:
        # start_tensor 是只装一个整数的 0 维张量；item() 取出普通 Python 整数。
        start = start_tensor.item()

        # 一包 x：从起点连续取 block_size 个字符 ID。
        one_x = source_data[start : start + block_size]

        # 同一包 y：整体向后错开一个字符，保存每个位置的正确下一 ID。
        one_y = source_data[start + 1 : start + block_size + 1]

        x_pieces.append(one_x)
        y_pieces.append(one_y)

    # 16 条一维片段按行堆叠，得到二维 (B,T) 张量。
    x = torch.stack(x_pieces)
    y = torch.stack(y_pieces)

    # 模型和数据必须位于同一计算设备。
    x = x.to(device)
    y = y.to(device)

    return x, y


# -----------------------------------------------------------------------------
# 6. Embedding：只负责把字符 ID 变成 64 维位置向量
# -----------------------------------------------------------------------------

# class 在这里定义“模块蓝图”；括号中的 nn.Module 是它继承的 PyTorch 父类。
class TokenPositionEmbedding(nn.Module):
    """字符信息 + 位置信息：(B,T) → (B,T,64)。"""

    def __init__(self):
        # 创建 TokenPositionEmbedding() 时，Python 会自动执行 __init__。
        # self 表示这一次实际创建出来的模块对象；两张表都挂在 self 上。

        # super() 指向父类 nn.Module；调用父类的 __init__ 完成 PyTorch
        # 内部初始化。这样两张 Embedding 表才会被登记为可训练层。
        super().__init__()

        # W_E：(65,64)。每个字符 ID 查出一个 64 维 Token 向量。
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # W_P：(32,64)。每个位置编号查出一个 64 维 Position 向量。
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

    def forward(self, idx):
        """本模块只处理 idx，不读取 targets，也不执行 Attention。"""

        # 与笔记保持一致：B 是题包数，T 是每包的字符位置数。
        # 即使本模块主要使用 T，也保留 B,T 的完整 shape 地图。
        B, T = idx.shape

        if T > block_size:
            raise ValueError(
                f"序列长度 {T} 超过 block_size={block_size}"
            )

        # 与笔记一致：tok_emb 是字符 ID 查 W_E 后得到的 Token 向量。
        tok_emb = self.token_embedding_table(idx)  # (B,T) → (B,T,64)

        # pos_emb 是位置编号 0,1,...,T-1 查 W_P 后得到的位置向量。
        position_ids = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding_table(position_ids)  # (T,64)

        # PyTorch 把 (T,64) 的位置向量应用到每个 batch。
        x = tok_emb + pos_emb  # (B,T,64)

        return x


# -----------------------------------------------------------------------------
# 7. Attention：只负责让每个位置读取自己和前文
# -----------------------------------------------------------------------------

class Head(nn.Module):
    """单头因果 Attention：(B,T,64) → (B,T,16)。"""

    def __init__(self, head_size):
        # 先初始化 nn.Module，使 Q/K/V 被登记为可训练层。
        super().__init__()

        # 三个可训练线性层都读取 64 维 x，但各自产生一张 16 维卡片。
        # Query/Key 决定“读取谁”，Value 提供“实际取回什么”。
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # tril 是固定的因果许可表，不参与训练。register_buffer 会让它随
        # 模型一起移动到 CPU/GPU，但不会把它登记成可训练参数。
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

        # 笔记中的完成版在这里创建 dropout；当前 dropout=0.0，数值不变。
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """输入 (B,T,64)，输出这个 head 的 (B,T,16) 上下文表示。"""

        # 与笔记和 Karpathy 源码保持一致：
        # B=题包数，T=每包的位置数，C=每个位置向量的内部维度（这里是 64）。
        B, T, C = x.shape

        # 与笔记一致：先生成 k、q；v 在读取比例确定后再生成。
        k = self.key(x)  # (B,T,64) → (B,T,16)
        q = self.query(x)  # (B,T,64) → (B,T,16)

        # transpose(-2,-1) 交换 K 的最后两维，一次算出所有 Q·K 分数。
        # (B,T,16) @ (B,16,T) → (B,T,T)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5

        # 每一行只能读取当前位置及其左侧；未来格先写成 -∞。
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf"),
        )

        # dim=-1：每个 Query 位置单独沿所有 Key 位置分配读取比例。
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # 确定“读取谁”的比例后，再生成并汇总 Value。
        v = self.value(x)  # (B,T,64) → (B,T,16)
        # (B,T,T) @ (B,T,16) → (B,T,16)
        out = wei @ v

        return out


# -----------------------------------------------------------------------------
# 8. 多头 Attention：四个独立 Head 拼回 64 维
# -----------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """四头因果 Attention：(B,T,64) → (B,T,64)。"""

    def __init__(self, num_heads, head_size):
        super().__init__()

        # ModuleList 会创建并登记四个参数互不相同的 Head。
        # 这不是让同一个 Head 重复计算四次。
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )

        # 四份 16 维结果拼成 64 维后，再在 Attention 内部重新混合。
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个 h(x) 都是 (B,T,16)；dim=-1 只拼接最后的向量维度。
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B,T,64)
        out = self.dropout(self.proj(out))  # (B,T,64)
        return out


# -----------------------------------------------------------------------------
# 9. FeedForward：只在每个位置内部加工 64 维向量
# -----------------------------------------------------------------------------

# 课程源码把类名拼作 FeedFoward；这里使用完整拼写 FeedForward。
class FeedForward(nn.Module):
    """逐位置 MLP：(B,T,64) → (B,T,256) → (B,T,64)。"""

    def __init__(self, n_embd):
        # 这里传入的 n_embd=64，是每个位置向量内部有多少个数字。
        # super().__init__() 先初始化父类，下面的 Linear 才会被登记为可训练层。
        super().__init__()

        # Sequential 只是把下面四步按书写顺序串起来；它不会增加新机制。
        self.net = nn.Sequential(
            # 对每个 x[b,t,:] 单独做 64 → 256。
            # 4*n_embd=256 是 MLP 的中间宽度，与“四个 Attention head”无关。
            # 这一层包含 W_up:(256,64) 和 b_up:(256,)，产生 256 个原始分数。
            nn.Linear(n_embd, 4 * n_embd),

            # 对 256 个分数逐项处理：负数变 0，正数保持不变。
            # 没有这一步，两层 Linear 可以合并，MLP 会失去非线性加工能力。
            nn.ReLU(),

            # 对每个位置单独做 256 → 64。
            # W_down:(64,256) 把中间响应组合成一张 64 维更新向量。
            nn.Linear(4 * n_embd, n_embd),

            # Dropout 位于完成版源码的这里；当前 dropout=0.0，所以不会丢弃数值。
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # 输入 x 是 (B,T,64)。Linear 只处理最后一维；B 与 T 保持不变，
        # 因此不同 batch、不同位置不会在 FeedForward 内互相读取。
        return self.net(x)


# -----------------------------------------------------------------------------
# 10. 最终 GPT-like 模型：按顺序连接三个独立模块
# -----------------------------------------------------------------------------

class GPTLanguageModel(nn.Module):
    """当前路线：idx → Embedding → 四头 Attention → FeedForward。"""

    def __init__(self):
        # 先初始化 nn.Module，使下面两个子模块被 PyTorch 正确登记。
        super().__init__()

        # Embedding 和 Attention 各自封装、各负其责。
        self.embedding = TokenPositionEmbedding()

        # 四个独立 Head 各输出 16 维，拼接并投影后回到 64 维。
        self.attention = MultiHeadAttention(n_head, head_size)

        # FeedForward 不读取其他位置，只加工当前位置内部的 64 个数。
        self.feed_forward = FeedForward(n_embd)

    def forward(self, idx, targets=None):
        """串联已分开的模块；暂时返回中间结果以便学习检查。"""

        # 第一部分：只做 Embedding，得到每个位置的 64 维初始表示。
        x = self.embedding(idx)  # (B,T) → (B,T,64)

        # 第二部分：只做四头 Attention，让位置用四套参数读取前文。
        attention_output = self.attention(x)

        # 第三部分：逐位置做 64 → 256 → ReLU → 64。
        # 下一阶段组成 Block 时，会在 Attention 和 MLP 两处补上残差与 LayerNorm。
        mlp_output = self.feed_forward(attention_output)

        # targets 当前不参与这三个模块；加入 loss 时才会使用。
        return x, attention_output, mlp_output


# -----------------------------------------------------------------------------
# 11. 当前检查点：分别确认三个模块的输出
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # 与完成版顺序一致：先创建模型，再抽取本轮训练题。
    model = GPTLanguageModel()
    model = model.to(device)

    xb, yb = get_batch("train")

    # 调用 model(...) 会自动进入 GPTLanguageModel.forward(...)。
    x, attention_output, mlp_output = model(xb, yb)

    print("device:", device)
    print("文本字符数:", len(text))
    print("词表大小:", vocab_size)
    print("xb.shape:", xb.shape)
    print("yb.shape:", yb.shape)
    print("Embedding 后 x.shape:", x.shape)
    print("多头 Attention 输出 shape:", attention_output.shape)
    print("FeedForward 输出 shape:", mlp_output.shape)
    print("第 0 包 xb 的前 8 个 ID:", xb[0, :8].tolist())
    print("第 0 包 yb 的前 8 个 ID:", yb[0, :8].tolist())

    # 当前停止线：三个模块已分开，还没有残差、LayerNorm、Block、loss 或优化器。
