"""Karpathy 最终字符级 GPT-like 模型：新手逐步搭建版。

当前阶段已走通数据、模型、loss、短训练、评估与因果采样生成。
本项目明确跳过 Bigram 基线，只实现课程中的最终字符级 GPT-like 模型。

第一次阅读只跟住下面这条主线即可：
文本 → 字符 ID → xb/yb → Embedding → 4 个 Transformer Block
→ lm_head → logits/loss → 反向传播更新 → 生成新字符。

文件中的 1—13 是程序实际执行时涉及的逻辑模块。Python 会先读取配置、
准备数据并定义函数/类；运行到文件末尾的 ``if __name__ == "__main__"`` 后，
才会真正创建模型、开始训练并生成文本。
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
# // 是整数除法；这里要求 n_embd 能被 n_head 整除，才能无缺口地拼回 64 维。
head_size = n_embd // n_head

# 从前到后堆叠 4 个参数互不相同的 Block。
# n_layer=4 与 n_head=4 只是碰巧同为 4：前者是深度，后者是每层的并行头数。
n_layer = 4

# 与笔记中的完成版一致；0.0 表示当前不实际丢弃任何连接。
dropout = 0.0

# AdamW 每次更新参数时使用的学习率；1e-3 就是 0.001。
learning_rate = 1e-3

# 当前教学检查点只训练 5 轮，保证普通 CPU 可以较快运行。
# 课程完成版使用 5000 轮；这里暂不设为默认值，避免普通 CPU 长时间运行。
max_iters = 5

# 当前每 2 轮评估一次；每次分别抽 2 个 train batch 和 2 个 val batch。
# 课程完成版会使用更大的间隔和更多评估 batch，使平均值更加稳定。
eval_interval = 2
eval_iters = 2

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

# set(text) 去掉重复字符；sorted(...) 再固定顺序，使每次运行的字符 ID 一致。
chars = sorted(list(set(text)))
# vocab_size 是候选字符类别数；Tiny Shakespeare 在这里得到 65。
vocab_size = len(chars)

# stoi：字符 → 整数 ID；itos：整数 ID → 字符。
stoi = {}
itos = {}

# enumerate(chars) 每次同时给出“顺序编号 token_id”和“对应字符 character”。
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
# nn.Embedding 要用整数 ID 查表，所以这里必须是 torch.long，不能是小数张量。
data = torch.tensor(encode(text), dtype=torch.long)

# 与笔记一致，n 是训练集与验证集的切分位置。前 90% 用于参数更新，
# 后 10% 只用于检查模型面对未参与更新的文本时表现怎样。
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
    elif split == "val":
        source_data = val_data
    else:
        # 显式报错比把拼错的名称默默当成 val 更容易定位问题。
        raise ValueError(
            f"split 必须是 'train' 或 'val'，当前收到：{split!r}"
        )

    # 随机产生 batch_size 个合法起点。torch.randint 的上界不包含在结果中；
    # 最大起点必须还留有 block_size+1 个字符，才能同时切出 x 和右移一格的 y。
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

    # 16 条一维片段按行堆叠：每条长度 T=32，共 B=16 条，得到 (B,T)。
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

        # W_E：(65,64)。nn.Embedding 是可训练查表：
        # idx[b,t]=56 就取第 56 行，而不是把整数 56 当作连续数值参加乘法。
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # W_P：(32,64)。位置 0...31 各有一行可训练的位置向量。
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

        # arange(T) 生成 [0,1,...,T-1]；所有 batch 共用同一套位置编号。
        position_ids = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding_table(position_ids)  # (T,64)

        # 相加时，PyTorch 把同一张 pos_emb:(T,64) 应用于 B 包文本；
        # 每个位置最终同时带有“是什么字符”和“位于哪里”两类信息。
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

        # 三个线性层都对每个 x[b,t,:] 使用同一套参数，分别做 64 → 16。
        # 每层权重 shape 都是 (16,64)；bias=False 表示这里不额外加偏置。
        # Query/Key 决定“读取谁”，Value 提供“实际取回什么”。
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # torch.tril 只保留下三角（当前位置及其左侧），得到因果许可表。
        # register_buffer 让 tril 随模型移动到 CPU/GPU，但不把它当作可训练参数。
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

        # transpose(-2,-1) 把 k 从 (B,T,16) 变成 (B,16,T)，
        # 于是一次矩阵乘法就能比较每个 Query 位置与每个 Key 位置。
        # (B,T,16) @ (B,16,T) → (B,T,T)
        # k.shape[-1]=16 是 Q/K 内部维度；乘 16**-0.5 等于除以 sqrt(16)，
        # 用来避免点积随维度增大而过大。它不改变 wei 的 shape。
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5

        # tril[:T,:T] 截取当前实际长度的许可表；其中为 0 的未来格写成 -∞。
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf"),
        )

        # dim=-1：每个 Query 位置沿所有 Key 位置分配读取比例。
        # Softmax 后，每行允许位置的权重和为 1；-∞ 对应的未来权重变成 0。
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # 确定“读取谁”的比例后，再生成 Value。wei @ v 表示：
        # 对每个 Query 位置，把允许读取的 Value 按 wei 中的比例加权求和。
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

        # 列表推导式会调用 Head(head_size) 四次，因此得到四套独立 Q/K/V 参数；
        # _ 只表示这里不需要使用第几次循环的编号。
        # ModuleList 再让 PyTorch 正确登记这四个子模块及其全部参数。
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )

        # self.proj 是 Attention 内部的输出投影 W_O：(64,64)，负责混合四个头。
        # 它不是最终 lm_head；lm_head 以后负责把 64 维变成 65 个字符 logits。
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个 h(x) 都是 (B,T,16)；dim=-1 只拼接最后的向量维度。
        # B 与 T 不变，16+16+16+16=64。
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B,T,64)
        # 输出投影把四块结果重新混合；dropout=0.0 时数值不会被丢弃。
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
# 10. Block：Pre-LayerNorm + Attention/MLP 两条残差支路
# -----------------------------------------------------------------------------

class Block(nn.Module):
    """一个 Transformer Block：(B,T,64) → (B,T,64)。"""

    def __init__(self, n_embd, n_head):
        super().__init__()

        # 每个 Block 内部都有自己的一套四头 Attention 和 FeedForward 参数。
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

        # LayerNorm 对每个 x[b,t,:] 内部的 64 个数计算均值与方差，先把
        # 数值尺度整理稳定，再用可训练的 64 个缩放参数和 64 个平移参数调整。
        # 它不混合不同位置，输入输出 shape 都是 (B,T,64)。
        # ln1 服务于 Attention，ln2 服务于 FeedForward；完成版让它们各自学习，
        # 如果共用同一个 LayerNorm 对象，就会改变这套模型的参数结构。
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # 这是 Pre-LayerNorm：LayerNorm 位于子模块之前。
        # 整理后的副本进入 Attention；左侧残差主路仍保留进入本 Block 的原 x。
        normalized_for_attention = self.ln1(x)  # (B,T,64)
        attention_update = self.sa(normalized_for_attention)  # (B,T,64)

        # 残差相加不是覆盖旧 x，而是“旧表示 + Attention 更新建议”。
        # 两边 shape 都是 (B,T,64)，所以按对应位置、对应维度逐项相加。
        x = x + attention_update  # Attention 残差后的新主向量

        # 这里的 x 已经是上一行更新后的结果；ln2 整理的是这张新主向量。
        # LayerNorm 只为 MLP 准备输入，左侧残差主路仍保留进入 MLP 前的 x。
        normalized_for_mlp = self.ln2(x)  # (B,T,64)
        mlp_update = self.ffwd(normalized_for_mlp)  # (B,T,64)

        # 第二条残差同样保留进入 MLP 前的 x，再加上 MLP 的更新建议。
        x = x + mlp_update  # (B,T,64)
        return x


# -----------------------------------------------------------------------------
# 11. 最终 GPT-like 模型：Embedding 后依次经过四个 Block 与 ln_f
# -----------------------------------------------------------------------------

class GPTLanguageModel(nn.Module):
    """当前路线：idx → Embedding → 四个 Block → ln_f → logits。"""

    def __init__(self):
        # 先初始化 nn.Module，使下面的 Embedding、Blocks、ln_f 和 lm_head
        # 都被 PyTorch 正确登记，之后 optimizer 才能找到它们的参数。
        super().__init__()

        # Embedding 只建立每个位置最初的 64 维表示。
        self.embedding = TokenPositionEmbedding()

        # 列表推导式会调用 Block(...) 四次，因此创建的是四套独立参数。
        # * 把这四个 Block 从列表中拆开，交给 nn.Sequential 顺序连接。
        # Sequential 会把 Block 1 的输出交给 Block 2，不是让四个 Block 并行。
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        )

        # ln_f 是 final LayerNorm：四个 Block 全部结束后做最后一次数值整理。
        # 它不是第五个 Block，也不包含 Attention、FeedForward 或残差相加。
        self.ln_f = nn.LayerNorm(n_embd)

        # lm_head 相当于 Unembedding / W_U，对每个位置单独做 64 → 65。
        # 权重 shape 是 (65,64)：65 行分别为 65 个候选字符打分，
        # 每一行都会读取当前位置最终向量内部的全部 64 个数。
        # 它与 Attention 的 64→64 self.proj 职责不同，也不是 W_E 的自动逆运算。
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        """完成一次前向传播，返回三维 logits 以及标量 loss（或 None）。"""

        # idx 是模型输入的字符 ID，shape 为 (B,T)。targets 默认是 None，
        # 表示调用者可以暂时不提供答案；以后计算 loss 时才会使用 targets。

        # 第一部分：只做 Embedding，得到每个位置的 64 维初始表示。
        x = self.embedding(idx)  # (B,T) → (B,T,64)

        # 四个 Block 前后接力；每个 Block 都保持 (B,T,64)，所以可以连续传递。
        blocks_output = self.blocks(x)

        # 最终 LayerNorm 仍只整理每个位置内部的 64 个数，shape 不变。
        final_output = self.ln_f(blocks_output)

        # 对所有 B 包、所有 T 个位置使用同一套 lm_head 参数。
        # 每个位置得到 65 个原始候选分数；这些 logits 还不是概率。
        logits = self.lm_head(final_output)  # (B,T,64) → (B,T,65)

        if targets is None:
            # 生成时没有标准答案，所以只返回 logits，不计算 loss。
            loss = None
        else:
            # logits 的最后一维是 V=65 个候选字符，不再是内部向量维度 E=64。
            B, T, V = logits.shape

            # 交叉熵把每个 (b,t) 位置看作一道独立的 65 分类题。
            # view 只按原顺序排队，不重新计算或打乱任何位置：
            # (B,T,V)=(16,32,65) → (B*T,V)=(512,65)。
            # 课程源码复用 logits 这个名字；这里另起 logits_for_loss，
            # 让模型最终返回的 logits 始终保持易检查的三维 (B,T,V)。
            logits_for_loss = logits.view(B * T, V)

            # targets[b,t] 是同一道题的正确字符 ID。
            # 按与 logits 完全相同的 (b,t) 顺序排成 512 个答案 ID。
            targets_for_loss = targets.view(B * T)

            # cross_entropy 直接接收原始 logits 和正确类别 ID；不需要提前
            # 手写 Softmax，也不需要把 ID 展开成 65 维 one-hot。
            # 默认对 B*T 道题的误差取平均，得到一个 0 维标量张量 loss。
            loss = F.cross_entropy(logits_for_loss, targets_for_loss)

        # logits 始终保持 (B,T,V)，方便之后生成；loss 为标量或 None。
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """在已有字符 ID 后逐个采样并追加新 ID。"""

        # 生成一次只追加一个字符；循环多少次，就生成多少个新字符。
        for _ in range(max_new_tokens):
            # idx 会不断变长，但模型的位置表最多只有 block_size=32 行。
            # 因此只把最近 32 个 ID 交给模型；更早 ID 保留在最终返回文本中。
            idx_cond = idx[:, -block_size:]

            # 生成没有标准答案 targets，所以 loss=None；这里只需要 logits。
            logits, _ = self(idx_cond)  # (B,T,65)

            # 每包只在最后位置预测“接下来一个字符”。
            # : 保留所有 batch，-1 取最后位置，: 保留全部 65 个候选分数。
            logits = logits[:, -1, :]  # (B,T,65) → (B,65)

            # Softmax 沿 65 个候选字符把原始分数变成一排和为 1 的概率。
            probabilities = F.softmax(logits, dim=-1)  # (B,65)

            # multinomial 按概率抽取一个字符 ID；num_samples=1 得到 (B,1)。
            # 这里使用抽样而不是 argmax，因此同一上下文可能生成不同后续。
            idx_next = torch.multinomial(probabilities, num_samples=1)

            # dim=1 是序列位置维；把新 ID 接到每一包已有序列的末尾。
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# -----------------------------------------------------------------------------
# 12. 评估：只测量 train/val 平均 loss，不更新参数
# -----------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model):
    """分别估计训练集与验证集的平均 loss。"""

    # no_grad 让本函数不建立反向传播计算图；这里不会调用 backward 或 step。
    # eval() 关闭训练专用行为，例如 Dropout；当前 dropout=0.0，但结构仍应保留。
    model.eval()
    average_losses = {}

    # split 依次取字符串 "train" 和 "val"，分别从两段数据中抽题。
    for split in ["train", "val"]:
        # 先准备 eval_iters 个空位，保存每个随机 batch 的标量 loss。
        losses = torch.zeros(eval_iters)

        for evaluation_step in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)

            # loss.item() 把 0 维张量取成普通数字，存入当前空位。
            losses[evaluation_step] = loss.item()

        # 多个随机 batch 取平均，比只看一个 batch 的波动更小。
        average_losses[split] = losses.mean().item()

    # 评估完成后恢复训练模式，后面的训练循环才能继续正常更新。
    model.train()
    return average_losses


# -----------------------------------------------------------------------------
# 13. 当前检查点：短训练、定期评估与训练后生成
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # 与完成版顺序一致：先创建模型和优化器，再进入训练循环。
    model = GPTLanguageModel()
    model = model.to(device)

    # model.parameters() 交出模型中全部可训练参数；AdamW 负责根据梯度
    # 决定每个参数实际改多少。learning_rate 控制每次更新的大致步幅。
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    print("device:", device)
    print("文本字符数:", len(text))
    print("词表大小:", vocab_size)
    print("训练轮数:", max_iters)

    for iteration in range(max_iters):
        # 在第 0、2、4 轮更新前评估当前参数；最后一轮也保证会评估一次。
        # estimate_loss 只测量，不会清梯度、反向传播或修改参数。
        if iteration % eval_interval == 0 or iteration == max_iters - 1:
            average_losses = estimate_loss(model)
            print(
                f"evaluation at iteration {iteration}: "
                f"train loss {average_losses['train']:.4f}, "
                f"val loss {average_losses['val']:.4f}"
            )

        # 每一轮重新随机抽一批题；模型因此会逐步看到不同文本片段。
        xb, yb = get_batch("train")

        # 使用这一轮更新前的当前参数做前向传播，得到本轮标量 loss。
        logits, loss = model(xb, yb)

        # 清除上一轮梯度；否则 PyTorch 会把新旧梯度累加。
        optimizer.zero_grad(set_to_none=True)

        # 只计算本轮 loss 对全部可训练参数的梯度，尚未修改参数。
        loss.backward()

        # AdamW 读取本轮梯度并完成一次参数更新。
        optimizer.step()

        # iteration 从 0 开始；打印时加 1，更符合“第 1—5 轮”的阅读习惯。
        print(
            f"iteration {iteration + 1}/{max_iters}, "
            f"loss {loss.item():.4f}"
        )

    print("最后一轮 xb.shape:", xb.shape)
    print("最后一轮 yb.shape:", yb.shape)
    print("最后一轮 logits.shape:", logits.shape)

    # 训练结束后切换到评估模式，关闭训练专用行为。
    model.eval()

    # ID 0 是排序后词表中的第一个字符；这里把它当作生成起点。
    # context.shape=(1,1)：一包文本，当前只有一个字符 ID。
    context = torch.zeros((1, 1), dtype=torch.long, device=device)

    # 当前只生成 100 个新字符，便于 CPU 快速演示；课程完成版生成 2000 个。
    generated_ids = model.generate(context, max_new_tokens=100)
    generated_text = decode(generated_ids[0].tolist())

    print("生成 ID shape:", generated_ids.shape)
    print("生成文本（只训练 5 轮时内容杂乱是正常现象，不是编码乱码）:")
    print(generated_text)

    # 当前停止线：最终 GPT-like 模型的完整机制链已经跑通。
