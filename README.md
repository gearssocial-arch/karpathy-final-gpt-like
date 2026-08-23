# Karpathy Final GPT-like Model

基于 Andrej Karpathy《[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)》的字符级 GPT-like Transformer 学习工程。它以一个可追踪、可复现的 Git 仓库记录从数据批次到最终训练与文本生成的实现过程。

## 项目边界

- 仅实现课程中的**第二个（最终）字符级 GPT-like Transformer**。
- 明确不实现前面的 Bigram `65 × 65` 查表基线。
- `train.py` 是唯一的模型实现文件，随学习进展逐步扩展。
- 不包含课程笔记、Notebook、历史 PyCharm 练习或其他机器学习材料。

## 当前检查点

当前已实现数据准备、两张 Embedding 表和四头因果 Attention：

```text
Tiny Shakespeare 原始文本
→ 65 个字符的词表与 encode/decode
→ 字符 ID 张量
→ train_data / val_data
→ get_batch
→ xb / yb: (B,T) = (16,32)

[Embedding 模块：只建立每个位置的初始表示]
→ Token Embedding: (B,T) → (B,T,64)
→ Position Embedding: (T) → (T,64)
→ x = tok_emb + pos_emb: (B,T,64)

[Attention 模块：只让位置读取自己和前文]
→ Q/K/V: (B,T,64) → (B,T,16)
→ QKᵀ + causal mask + Softmax: (B,T,T)
→ wei @ v: (B,T,16)
→ 四个独立 Head 沿最后一维拼接: (B,T,64)
→ Attention 输出投影: (B,T,64) → (B,T,64)
```

代码也按这个边界拆分：`TokenPositionEmbedding` 只处理 Embedding，`Head` 只处理单头 Attention，`MultiHeadAttention` 只负责创建四个独立 Head、拼接并投影，`GPTLanguageModel` 只负责按顺序连接模块。

此版本尚未加入 MLP、Block、loss 或训练循环。这是刻意保留的可运行检查点；`targets` 已进入 `forward` 接口，但要到计算 loss 时才会使用。

## 快速开始

要求：Python 3.11（或兼容版本）与 PyTorch。

```powershell
git clone https://github.com/gearssocial-arch/karpathy-final-gpt-like.git
cd karpathy-final-gpt-like
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python prepare_data.py
python train.py
```

成功运行后会打印计算设备、词表大小、`xb/yb:(16,32)`、`x:(16,32,64)`、多头输出 `(16,32,64)`，以及部分 token ID。数据集由 `prepare_data.py` 从 Karpathy 课程使用的公开 Tiny Shakespeare 源下载到 `data/input.txt`；该本地副本不提交到 Git。

## 与主控笔记的对齐规则

- 代码以当前主控笔记为学习入口，核心变量、运算顺序和 shape 表达保持一致，例如 `B,T = idx.shape`、`B,T,C = x.shape`、`tok_emb/pos_emb` 与 `k/q/wei/v/out`。
- 为了让初学阶段可以逐行解释，代码会保留少量教学展开，例如普通循环版 `encode/decode/get_batch`、显式的 `position_ids`，以及相互分开的 Embedding 与 Attention 模块。
- 数据下载和缺失文件提示属于可复现工程所需的补充，不改变课程模型机制。
- 如果笔记与课程最终源码发生冲突，先明确记录冲突并核实机制，再同步修正笔记与代码，不让两边暗中分叉。

## 代码路线

1. 读取文本、分词和构造 `(B,T)` 训练批次（已完成）。
2. Token Embedding + Position Embedding，得到 `(B,T,64)`（已完成）。
3. 单个因果 `Head`，得到 `(B,T,16)`（已完成）。
4. `MultiHeadAttention`：四个独立 Head 拼接、投影回 `(B,T,64)`（当前）。
5. `FeedForward`、残差连接、LayerNorm 与 `Block`（下一步）。
6. `lm_head`、交叉熵 loss、AdamW 训练和 train/validation 评估。
7. 因果采样生成字符文本。

## 给教师查看的方式

- 以仓库的 `main` 分支呈现目前可运行的版本。
- 每完成一个可解释的里程碑，形成一次小而清楚的 Git commit。
- 在展示或提交时，提供一个固定 commit hash 或 Git tag（例如 `v0.1-data-batches`），使老师看到的代码、README 和结果始终对应同一版本。

Git 记录的是主动提交的版本快照；将 commit `push` 到 GitHub/Gitee 后，远程仓库才会同步为老师可见的最新状态。
