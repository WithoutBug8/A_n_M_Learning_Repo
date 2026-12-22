# LLM 基础概念介绍

> **语言模型（Language Model, LM）** 的核心任务是：对一段自然语言文本序列 $W = (w_1, w_2, \dots, w_T)$ 建模，计算该序列出现的联合概率 $P(w_1, w_2, \dots, w_T)$，或者根据已有上下文预测下一个词的条件概率 $P(w_t \mid w_1, \dots, w_{t-1})$。

根据概率链式法则，任意句子的联合概率可以分解为：

$$P(w_1, w_2, \dots, w_T) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_1, w_2) \cdots P(w_T \mid w_1, \dots, w_{T-1}) = \prod_{t=1}^{T} P(w_t \mid w_1, \dots, w_{t-1})$$

---

## 一、语言模型的发展历程

### 1. 统计语言模型：N-gram 语言模型

直接根据链式法则计算长序列的条件概率在统计上非常困难（历史上下文组合呈指数级爆炸，绝大多数长序列在语料中根本没出现过）。

- **核心思想**：引入**马尔可夫假设（Markov Assumption）**——任意一个词的出现，**只与它前面出现的有限的 $N-1$ 个词有关**，而与更早的词无关：

$$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-N+1}, \dots, w_{t-1})$$

  - **Uni-gram（1-gram）**：各词相互独立，$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t)$
  - **Bi-gram（2-gram）**：一阶马尔可夫假设，只依赖前 1 个词，$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-1})$
  - **Tri-gram（3-gram）**：二阶马尔可夫假设，只依赖前 2 个词，$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-2}, w_{t-1})$

#### Bi-gram 的计算原理与示例

使用**极大似然估计（MLE）**，通过统计大规模语料库中的词频与二元组共现频次来估计条件概率：

$$P(w_t \mid w_{t-1}) = \frac{C(w_{t-1}, w_t)}{C(w_{t-1})}$$

其中 $C(w_{t-1}, w_t)$ 表示词对 $(w_{t-1}, w_t)$ 连续出现的次数，$C(w_{t-1})$ 表示词 $w_{t-1}$ 出现的总次数。通常会引入句首符 `<BOS>` 和句尾符 `<EOS>`。

**计算示例**：假设语料库共有 3 句话：
1. `<BOS> 我 喜欢 深度 学习 <EOS>`
2. `<BOS> 我 喜欢 自然 语言 处理 <EOS>`
3. `<BOS> 他 喜欢 深度 学习 <EOS>`

计算句子 `我 喜欢 深度 学习` 的概率：

$$\begin{aligned}
P(\text{我 喜欢 深度 学习}) &= P(\text{我} \mid \text{<BOS>}) \cdot P(\text{喜欢} \mid \text{我}) \cdot P(\text{深度} \mid \text{喜欢}) \cdot P(\text{学习} \mid \text{深度}) \cdot P(\text{<EOS>} \mid \text{学习}) \\
&= \frac{C(\text{<BOS>, 我})}{C(\text{<BOS>})} \cdot \frac{C(\text{我, 喜欢})}{C(\text{我})} \cdot \frac{C(\text{喜欢, 深度})}{C(\text{喜欢})} \cdot \frac{C(\text{深度, 学习})}{C(\text{深度})} \cdot \frac{C(\text{学习, <EOS>})}{C(\text{学习})} \\
&= \frac{2}{3} \times \frac{2}{2} \times \frac{2}{3} \times \frac{2}{2} \times \frac{2}{2} = \frac{4}{9} \approx 0.444
\end{aligned}$$

**N-gram 的局限性**：
1. **数据稀疏与零概率问题**：若测试句中出现语料库未见过的组合（例如 `喜欢 大模型`），$C(\text{喜欢, 大模型}) = 0$，会导致整个句子概率为 0（通常需要拉普拉斯平滑、Kneser-Ney 平滑等缓解）。
2. **维度灾难（空间开销大）**：词表大小为 $V$ 时，N-gram 组合数为 $O(V^N)$，$N$ 稍微增大存储开销便急剧膨胀。
3. **无法捕捉长距离依赖与语义相似性**：无法理解“猫”和“狗”在语义上相近，也难以建模超出窗口 $N$ 的上下文关联。

---

### 2. 神经网络语言模型（NNLM）与预训练语言模型（PLM）

为了克服 N-gram 的稀疏性和泛化不足问题，研究者引入了神经网络和词向量（Word Embedding）：
- **早期神经网络语言模型**：将离散的词映射为低维稠密的连续向量（如 Bengio 的 NNLM、Word2Vec），再通过 **RNN / LSTM / GRU** 等循环网络建模序列依赖，但存在长距离梯度消失、难以并行训练的问题。
- **Transformer 与预训练范式**：2017 年 Transformer 提出自注意力机制（Self-Attention），彻底解决了长距离依赖和并行计算瓶颈。随后发展为**在大规模无标注语料上预先训练（Pre-train）神经网络模型，学习通用的语言表示，再针对具体下游任务进行微调（Fine-tune）**。

#### 预训练语言模型向大语言模型（LLM）演进的三个阶段

1. **第一阶段：预训练 + 微调时代（约 2018–2019）**
   - 设计一系列自监督训练目标（如掩码语言模型 MLM、下一句预测 NSP），遵循 **Pre-train and Fine-tuning（预训练-微调）** 范式。
   - 参数量通常在千万到数亿级，需要针对每个下游任务单独准备标注数据并微调模型权重。
   - **典型代表**：BERT、RoBERTa、GPT-1、GPT-2。

2. **第二阶段：规模扩展与涌现阶段（约 2020–2022）**
   - 逐步扩大模型参数量（数十亿至千亿级）与训练语料规模，验证了 **Scaling Laws（缩放定律）**，同时探索不同模型架构与统一任务范式。
   - 出现了 **In-Context Learning（上下文学习 / Few-shot）** 等涌现能力，无需修改权重即可通过提示词完成多种任务。
   - **典型代表**：GPT-3、T5、PaLM。

3. **第三阶段：AIGC 与通用对话时代（2022 年末至今）**
   - 模型参数规模步入**千亿级乃至万亿级**（同时也涌现出高性价比的中小参数模型及 MoE 混合专家架构），模型架构以**自回归（Decoder-only）**为绝对主流。
   - 结合**指令微调（SFT）**、**人类反馈强化学习（RLHF / DPO）**以及推理增强（Reasoning / CoT），使模型具备强大的对话、推理、代码与多模态生成能力，全面走向 AIGC 时代。
   - **典型代表**：ChatGPT（GPT-4 系列）、Claude、Gemini、LLaMA、Qwen、DeepSeek 等。

---

## 二、语言模型的评估指标

### 1. Accuracy / Precision / Recall / F1-score

主要用于**判别式/分类类 NLP 任务**（如文本分类、情感分析、命名实体识别 NER、抽取式问答等），基于混淆矩阵中的 4 个基本统计量定义：
- **TP（True Positive）**：真实为正，预测为正
- **FP（False Positive）**：真实为负，预测为正（误报）
- **TN（True Negative）**：真实为负，预测为负
- **FN（False Negative）**：真实为正，预测为负（漏报）

| 指标 | 计算公式 | 含义与适用场景 |
| :--- | :--- | :--- |
| **Accuracy（准确率）** | $\frac{TP + TN}{TP + TN + FP + FN}$ | 预测正确的样本占总样本的比例；类别均衡时直观有效，类别极度不平衡时容易失真 |
| **Precision（精确率/查准率）** | $\frac{TP}{TP + FP}$ | 预测为正的样本中，真正为正的比例；关注“别乱报”（如垃圾邮件过滤） |
| **Recall（召回率/查全率）** | $\frac{TP}{TP + FN}$ | 所有真实为正的样本中，被成功找出来的比例；关注“别漏报”（如违禁内容审核、疾病筛查） |
| **F1-score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Precision 和 Recall 的调和平均数，综合衡量两者，适合类别不平衡任务 |

---

### 2. BLEU（Bilingual Evaluation Understudy）

- **定义**：常用于评估**机器翻译**等文本生成任务的指标，将生成质量的好坏定义为**模型译文与人类参考译文的一致性程度**。
- **取值范围**：**0 到 1**（有时也乘以 100 表示为 0~100），**越接近 1 表示翻译质量越好**。
- **核心原理**：
  1. **基于 N-gram 的修正精确率（Modified / Clipped Precision）**：统计候选译文中的 N-gram 在参考译文中出现的比例。为了防止模型通过重复输出同一个常见词“刷分”，对每个 N-gram 的匹配次数做**截断（Clip）**，上限不超过它在参考译文中出现的最大次数。
     > *截断示例*：参考译文为 `the cat is on the mat`（`the` 出现 2 次），若模型输出 `the the the the`，不截断时 1-gram 精确率为 $4/4 = 1.0$；截断后最多计 2 次，修正精确率 $p_1 = 2/4 = 0.5$。
  2. **简短惩罚因子（Brevity Penalty, BP）**：如果模型只生成很短的句子，精确率很容易拿满分，因此当候选译文长度 $c$ 小于参考译文长度 $r$ 时引入惩罚：
     $$BP = \begin{cases} 1, & \text{if } c > r \\ \exp\left(1 - \frac{r}{c}\right), & \text{if } c \le r \end{cases}$$
  3. **综合公式**：将 1-gram 到 $N$-gram 的修正精确率做几何平均，再乘以简短惩罚（通常取 $N=4$，均匀权重 $w_n = \frac{1}{N}$）：
     $$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \ln p_n\right)$$

#### BLEU 1-gram 和 2-gram 计算示例

- **参考译文（Reference, $R$）**：`the cat is on the mat`（长度 $r = 6$）
- **候选译文（Candidate, $C$）**：`the cat is on mat`（长度 $c = 5$）

1. **计算 1-gram 修正精确率 $p_1$**：
   - $C$ 的 1-gram：`the`、`cat`、`is`、`on`、`mat`（共 5 个）
   - 均在 $R$ 中出现，且次数未超过 $R$ 中频次，匹配数 = 5
   - $p_1 = \frac{5}{5} = 1.0$

2. **计算 2-gram 修正精确率 $p_2$**：
   - $R$ 的 2-gram：`the cat`、`cat is`、`is on`、`on the`、`the mat`（共 5 个）
   - $C$ 的 2-gram：`the cat`、`cat is`、`is on`、`on mat`（共 4 个）
   - 匹配的 2-gram：`the cat`、`cat is`、`is on`（共 3 个）
   - $p_2 = \frac{3}{4} = 0.75$

3. **计算简短惩罚因子 $BP$**：
   - 由于 $c = 5 \le r = 6$，$BP = \exp\left(1 - \frac{6}{5}\right) = e^{-0.2} \approx 0.8187$

4. **计算 BLEU-2（取 $w_1 = w_2 = 0.5$）**：
   $$\text{BLEU-2} = BP \cdot \sqrt{p_1 \cdot p_2} = 0.8187 \times \sqrt{1.0 \times 0.75} \approx 0.8187 \times 0.8660 \approx 0.709$$

---

### 3. ROUGE（Recall-Oriented Understudy for Gisting Evaluation）

- **定义**：在**自动摘要、问答、机器翻译**等领域非常常见的评估指标，通过将模型生成的摘要或回答与人工编写的参考答案进行比较得到得分。取值范围同样为 **0 到 1**，越接近 1 越好。
- **核心特点**：与 BLEU 侧重**精确率（Precision）**不同，ROUGE 最初的设计核心侧重**召回率（Recall）**——衡量参考答案中有多少关键信息被模型成功生成了出来（实际评估中常同时报告 Recall、Precision 和 F1）。

#### 常见变体

1. **ROUGE-N**：基于 N-gram 重合度的召回率（最常用的是 **ROUGE-1** 和 **ROUGE-2**）：
   $$\text{ROUGE-N}_{\text{Recall}} = \frac{\sum_{S \in \{\text{Ref}\}} \sum_{\text{gram}_n \in S} \text{Count}_{\text{match}}(\text{gram}_n)}{\sum_{S \in \{\text{Ref}\}} \sum_{\text{gram}_n \in S} \text{Count}(\text{gram}_n)}$$
   - 分子是候选文本与参考文本**重合的 N-gram 数量**，分母是**参考文本中 N-gram 的总数**。

2. **ROUGE-L**：基于**最长公共子序列（Longest Common Subsequence, LCS）**计算。与 ROUGE-N 不同，LCS 不要求匹配词严格连续，只要相对顺序一致即可，能够更好地反映句子级语序结构。

#### ROUGE-N 计算示例（沿用上面的句子，便于与 BLEU 对比）

- **参考文本（Reference, $R$）**：`the cat is on the mat`（6 个 1-gram，5 个 2-gram）
- **生成文本（Candidate, $C$）**：`the cat is on mat`（5 个 1-gram，4 个 2-gram）

- **ROUGE-1**：
  - 重合 1-gram：`the`（1 次）、`cat`、`is`、`on`、`mat`，共 5 个
  - $\text{Recall} = \frac{5}{6} \approx 0.833$，$\text{Precision} = \frac{5}{5} = 1.0$，$\text{F1} = \frac{2 \times 1.0 \times 5/6}{1.0 + 5/6} = \frac{10}{11} \approx 0.909$
- **ROUGE-2**：
  - 重合 2-gram：`the cat`、`cat is`、`is on`，共 3 个
  - $\text{Recall} = \frac{3}{5} = 0.60$，$\text{Precision} = \frac{3}{4} = 0.75$，$\text{F1} = \frac{2 \times 0.75 \times 0.60}{0.75 + 0.60} = \frac{2}{3} \approx 0.667$
- **ROUGE-L**：
  - 最长公共子序列为 `the cat is on mat`，长度 = 5
  - $\text{Recall} = \frac{5}{6} \approx 0.833$，$\text{Precision} = \frac{5}{5} = 1.0$，$\text{F1} \approx 0.909$

> **BLEU vs ROUGE 小结**：
> - **BLEU** 偏向**精确率（Precision）**：生成的词有多少在参考里？更适合**翻译**（要求译文准确、不胡说）。
> - **ROUGE** 偏向**召回率（Recall）**：参考里的要点有多少被生成出来了？更适合**摘要**（要求不漏掉关键信息）。
> - **共同局限**：两者均基于表面词面匹配（n-gram overlap），难以识别同义替换（如 `happy` 与 `glad`），因此在现代 LLM 评测中常结合 BERTScore、LLM-as-a-Judge 或基准测试集（MMLU、GSM8K、HumanEval 等）共同评估。

---

### 4. PPL（Perplexity，困惑度）

- **定义**：用于度量一个概率分布或语言模型预测样本的好坏程度。**语言模型越好，对真实句子的预测概率越高，PPL 越小**（最小理论值为 1）。
- **数学公式**：对于长度为 $N$ 的测试序列 $W = (w_1, w_2, \dots, w_N)$，PPL 定义为句子联合概率的倒数开 $N$ 次方，等价于**平均交叉熵损失（Cross-Entropy Loss）的指数**：

$$\text{PPL}(W) = P(w_1, w_2, \dots, w_N)^{-\frac{1}{N}} = \exp\left(-\frac{1}{N} \sum_{i=1}^{N} \log P(w_i \mid w_1, \dots, w_{i-1})\right) = \exp(\mathcal{L}_{\text{CE}})$$

- **直观理解**：PPL 可以理解为模型在预测下一个词时的**平均分支因子（平均候选词数量）**。
  - 若模型对每一步真实词都预测出 $0.5$ 的概率，则 $\text{PPL} = (0.5)^{-1} = 2$（相当于每次在 2 个等概率候选中猜）。
  - 若模型非常笃定且准确，每一步预测概率均为 $0.9$，则 $\text{PPL} = (0.9)^{-1} \approx 1.11$。
  - 若在 10,000 词表上均匀乱猜（$P = 10^{-4}$），则 $\text{PPL} = 10000$。
- **使用注意**：PPL 受**分词器（Tokenizer）和词表大小**影响极大，因此不同分词器的模型不能直接跨模型裸比 PPL；此外，PPL 低仅说明语言流畅度与语料拟合度好，不完全等价于复杂推理或指令遵循能力强。

---

## 三、LLM 的主要架构

现代大语言模型几乎全部基于 **Transformer** 架构演化而来，按照组件组合方式可分为三大类：

### 1. Encoder-only（仅编码器架构）

- **典型范式**：**自编码模型（AutoEncoder, AE）**。核心原理是在输入文本中随机 Mask（遮蔽）掉一部分 Token，利用**双向上下文（上文 + 下文）**来预测被遮蔽的词，类似于“**完形填空**”（MLM，Masked Language Modeling）。
- **结构组成**：
  - **最底层（Embedding 模块）**：将输入文本转为向量表示（Token Embedding + Position Embedding + Segment Embedding）。
  - **中间层（多层 Transformer Encoder 模块）**：使用**双向自注意力机制（Bidirectional Self-Attention）**，每个 Token 都能看到序列中所有其他 Token，充分提取深层语义特征。
  - **最上层（预训练/微调任务头）**：预训练时接 MLM/NSP 头；下游微调时替换为分类头、序列标注头等。
- **代表模型**：BERT、RoBERTa、ALBERT、DeBERTa。
- **优缺点与适用场景**：
  - **优点**：双向上下文表征能力极强，非常适合**自然语言理解（NLU）**任务，如文本分类、情感分析、命名实体识别（NER）、语义相似度匹配、Embedding 检索等。
  - **缺点**：预训练与生成任务存在差异（含 `[MASK]` 标记），不擅长直接做开放式长文本生成。

---

### 2. Decoder-only（仅解码器架构）

- **现状**：**目前大语言模型的绝对主流架构**。
- **典型范式**：**自回归模型（Autoregressive Model, AR）**。从左向右逐词预测下一个 Token（Next Token Prediction / Causal Language Modeling, CLM）。
- **核心机制**：使用**因果掩码自注意力（Causal / Masked Self-Attention）**——通过上三角注意力掩码屏蔽未来位置，使得每个位置**只能利用上文（左侧已出现）的信息，而看不到下文**，防止预测时的信息泄露。
- **结构组成**：
  - **最底层（Embedding 模块）**：Token Embedding（现代 LLM 多在注意力层使用旋转位置编码 **RoPE** 替代绝对位置编码）。
  - **中间层（多层 Transformer Decoder 模块）**：移除 Cross-Attention，仅保留 **Masked Self-Attention + FFN**（搭配 RMSNorm、SwiGLU 等改进）。
  - **最上层（LM Head）**：线性映射层 + Softmax，输出词表上每个词的概率分布。
- **代表模型**：GPT 系列（GPT-1/2/3/4）、LLaMA 系列、Claude、Gemini、Qwen、DeepSeek、Mistral 等。
- **优缺点与适用场景**：
  - **优点**：
    1. 天然契合文本生成任务，通过 Prompt / 指令微调可将几乎所有理解与生成任务统一为“续写”范式；
    2. 训练效率高（一次前向传播即可对序列中所有位置并行计算 Loss）；
    3. 推理阶段可利用 **KV Cache** 缓存历史键值对，大幅加速生成；
    4. 实践证明在大参数规模下 **Scaling Law** 效果与涌现能力最优。
  - **缺点**：单向注意力在纯理解/向量检索任务上天然不如双向注意力直观（需借助特定提示或对比学习适配）。

---

### 3. Encoder-Decoder（编码器-解码器架构）

- **典型范式**：**Seq2Seq（Sequence-to-Sequence，序列到序列）模型**，将一个输入序列映射到另一个输出序列。
- **核心原理与结构组成**：
  - **Encoder（编码器）**：采用**双向自注意力**，充分读取并理解完整的输入序列，生成富含全局语义的上下文隐藏表示（Hidden States）。
  - **Decoder（解码器）**：采用**掩码自注意力（Masked Self-Attention）**处理已生成的目标序列，再通过**交叉注意力（Cross-Attention）**将 Decoder 状态与 Encoder 的输出进行交互，从而自回归地逐词生成目标序列。
  - **典型预训练目标**：如 T5 的 **Span Corruption（片段掩码恢复）**、BART 的 **去噪自编码（Denoising Autoencoder）**。
- **代表模型**：原始 Transformer、**T5**、**FLAN-T5**、**BART**、mT5。
- **优缺点与适用场景**：
  - **优点**：结合了双向理解（Encoder）与自回归生成（Decoder）的优势，非常适合输入输出有明确转换关系的任务，如**机器翻译、文本摘要、文本改写、问答系统**等；在中小参数规模下做特定 Seq2Seq 任务性价比很高。
  - **缺点**：参数分为编码器和解码器两部分，架构和工程实现相对复杂；在超大规模预训练与通用多轮对话场景中，扩展效率与灵活性不如统一的 Decoder-only 架构。
