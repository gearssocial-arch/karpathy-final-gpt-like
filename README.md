# Karpathy Final GPT-like Model

基于 Andrej Karpathy《[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)》的字符级 GPT-like Transformer 学习工程。它以一个可追踪、可复现的 Git 仓库记录从数据批次到最终训练与文本生成的实现过程。

## 项目边界

- 仅实现课程中的**第二个（最终）字符级 GPT-like Transformer**。
- 明确不实现前面的 Bigram `65 × 65` 查表基线。
- `train.py` 是唯一的模型实现文件，随学习进展逐步扩展。
- 不包含课程笔记、Notebook、历史 PyCharm 练习或其他机器学习材料。

## 当前检查点

当前已走通完整前向传播、交叉熵 loss、短训练、train/validation 评估与因果采样生成：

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

[FeedForward 模块：只加工每个位置内部的向量]
→ Linear: (B,T,64) → (B,T,256)
→ ReLU: (B,T,256) → (B,T,256)
→ Linear + Dropout: (B,T,256) → (B,T,64)

[Block：把两个模块放进 Pre-LayerNorm 残差结构]
→ x + Attention(LayerNorm(x)): (B,T,64)
→ x + FeedForward(LayerNorm(x)): (B,T,64)

[四个 Block 前后接力，参数互不相同]
→ x₀ → Block 1 → x₁ → Block 2 → x₂ → Block 3 → x₃ → Block 4 → x₄
→ ln_f: (B,T,64) → (B,T,64)

[lm_head：为每个位置的下一字符候选打分]
→ Linear: (B,T,64) → (B,T,65)
→ logits[b,t,:]：位置 (b,t) 对 65 个候选字符的原始分数

[训练分支：把每个位置看作一道 65 分类题]
→ logits_for_loss: (B,T,65) → (B*T,65) = (512,65)
→ targets_for_loss: (B,T) → (B*T) = (512,)
→ cross_entropy → loss：一个标量

[一次参数更新]
→ zero_grad：清除旧梯度
→ backward：计算本轮梯度，但不修改参数
→ AdamW step：读取梯度并真正修改参数

[短训练循环]
→ 每一轮重新 get_batch("train")
→ 使用更新后的当前参数重新计算 loss
→ 重复 zero_grad → backward → step，共 5 轮

[定期评估]
→ model.eval() + torch.no_grad()
→ 分别抽取多个 train/val batch，只计算 loss
→ 各自取平均后恢复 model.train()

[因果采样生成]
→ 只保留最近 block_size 个已有 ID
→ 取最后位置的 65 个 logits
→ Softmax → multinomial 抽取一个新 ID
→ 沿序列维追加并重复
```

`Pre-LayerNorm` 表示每个子模块先接收经过数值整理的输入；残差主路仍保留未经该子模块覆盖的旧 `x`。Attention 和 FeedForward 产生的都是 `(B,T,64)` 更新量，因此可以与旧 `x` 对应位置、对应维度逐项相加。第一条残差完成后的新 `x`，才会继续进入第二次 LayerNorm 和 FeedForward。

这里的 `4 * n_embd = 256` 表示 MLP 特意扩大的中间工作空间，与前面的“四个 Attention head”不是一回事。第一层的 `W_up:(256,64)` 为每个位置产生 256 个中间分数；ReLU 提供非线性；第二层的 `W_down:(64,256)` 再把这些响应组合成一张 64 维更新向量。两层 `Linear` 都只处理最后一维，因此不会让不同位置在 MLP 内互相读取。

代码也按这个边界拆分：`TokenPositionEmbedding` 只处理 Embedding，`Head` 只处理单头 Attention，`MultiHeadAttention` 负责四头拼接与投影，`FeedForward` 只做逐位置 MLP，`Block` 负责两次 LayerNorm 和两条残差连接，`GPTLanguageModel` 负责连接 Embedding、四个 Block、`ln_f` 与 `lm_head`。

最终机制链已经完整。为了让普通 CPU 可以较快运行，当前使用 `max_iters=5`、`eval_interval=2`、`eval_iters=2`，训练后生成 100 个新字符；课程完成版使用 5000 轮、更充分的评估和 2000 个生成字符。这是运行规模差异，不改变模型机制。

## 快速开始

要求：Python 3.11（或兼容版本）与 PyTorch。

```powershell
git clone https://github.com/gearssocial-arch/karpathy-final-gpt-like.git
cd karpathy-final-gpt-like
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONUTF8="1"
python prepare_data.py
python train.py
```

`$env:PYTHONUTF8="1"` 只负责让 Windows PowerShell 正确显示程序中的中文提示；它不会改变训练数据、模型参数或生成结果。

两个 Python 文件的职责不同：

- `prepare_data.py` 只下载 `train.py` 需要的数据；第一次运行成功后通常不必重复执行。
- `train.py` 读取数据、定义模型，并在文件末尾真正完成短训练、评估和生成。

成功运行后会打印 5 轮训练 loss、第 0/2/4 轮更新前的平均 train/val loss，以及 100 个新字符。短训练只用于验证完整流程，生成内容大多仍会杂乱；这表示模型尚未学会字符规律，**不是编码乱码**。若要得到像 Shakespeare 的文本，需要显著增加训练轮数。数据集由 `prepare_data.py` 从 Karpathy 课程使用的公开 Tiny Shakespeare 源下载到 `data/input.txt`；该本地副本不提交到 Git。

## 新手阅读顺序

不需要第一次就从头到尾记住所有 PyTorch 语法。建议按 `train.py` 中的编号阅读：

1. 先读第 1—5 部分，确认文本怎样变成 `(B,T)` 的 `xb/yb`。
2. 再读第 6 部分，确认字符 ID 怎样变成 `(B,T,64)` 的初始向量。
3. 接着读第 7—10 部分，分别理解 Attention、FeedForward 和一个 Block。
4. 再读第 11 部分，跟住 `idx → logits → loss` 的完整前向传播。
5. 最后读第 12—13 部分，区分评估、训练更新和生成三条分支。

遇到注释较长的地方，先看每个模块开头的输入输出 shape，再回头看具体语法。完整复习主线位于项目学习笔记 `06_第二个GPT-like模型整体思路.md`；该笔记不复制进本公开代码仓库。

## 与主控笔记的对齐规则

- 代码以当前主控笔记为学习入口，核心变量、运算顺序和 shape 表达保持一致，例如 `B,T = idx.shape`、`B,T,C = x.shape`、`tok_emb/pos_emb` 与 `k/q/wei/v/out`。
- 为了让初学阶段可以逐行解释，代码会保留少量教学展开，例如普通循环版 `encode/decode/get_batch`、显式的 `position_ids`、相互分开的 Embedding 与 Attention 模块、不覆盖原三维 `logits` 的 `logits_for_loss`，以及显式接收模型对象的 `estimate_loss(model)`。
- 数据下载和缺失文件提示属于可复现工程所需的补充，不改变课程模型机制。
- 如果笔记与课程最终源码发生冲突，先明确记录冲突并核实机制，再同步修正笔记与代码，不让两边暗中分叉。

## 代码路线

1. 读取文本、分词和构造 `(B,T)` 训练批次（已完成）。
2. Token Embedding + Position Embedding，得到 `(B,T,64)`（已完成）。
3. 单个因果 `Head`，得到 `(B,T,16)`（已完成）。
4. `MultiHeadAttention`：四个独立 Head 拼接、投影回 `(B,T,64)`（已完成）。
5. `FeedForward`：逐位置完成 `64→256→ReLU→64`（已完成）。
6. 一个 Pre-LayerNorm `Block`：Attention/MLP 各有一条残差支路（已完成）。
7. 四个独立 Block 前后接力，再经过最终 `ln_f`（已完成）。
8. `lm_head`：逐位置完成 `64→65`，得到原始 logits（已完成）。
9. 同序整理 logits/targets 的 shape 并计算交叉熵 loss（已完成）。
10. 一次 `zero_grad→backward→AdamW step` 参数更新（已完成）。
11. 每轮重新取 batch 的多轮训练循环（已完成）。
12. `no_grad/eval` 下估计 train/validation 平均 loss（已完成）。
13. 因果采样生成字符文本（当前完成点）。

## 给教师查看的方式

- 以仓库的 `main` 分支呈现目前可运行的版本。
- 每完成一个可解释的里程碑，形成一次小而清楚的 Git commit。
- 在展示或提交时，提供一个固定 commit hash 或 Git tag（例如 `v0.1-data-batches`），使老师看到的代码、README 和结果始终对应同一版本。

Git 记录的是主动提交的版本快照；将 commit `push` 到 GitHub/Gitee 后，远程仓库才会同步为老师可见的最新状态。
