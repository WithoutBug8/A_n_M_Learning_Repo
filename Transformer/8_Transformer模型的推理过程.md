# Transformer 模型的推理过程（Inference）

> Transformer 的推理过程（以机器翻译 `"我 是 一条 狗"` $\to$ `"I am a dog"` 为例）可以概括为两句话：**Encoder 一次性并行把源句子“读懂”并编码成语义信息；Decoder 像打字机一样，结合编码信息一个词一个词地自回归生成译文，直到吐出 `<eos>` 结束。**

![Transformer推理过程讲义](./img/transformer_inference.png)

---

## 一、以讲义为例：完整走一遍推理流程（`"我 是 一条 狗"` $\to$ `"I am a dog"`）

### 阶段 1：编码器（Encoder）—— 并行阅读，只运行 1 次

1. 将整句中文 `["我", "是", "一条", "狗"]` 一次性输入 Encoder。
2. 依次经过前面学过的所有模块：
   - **词嵌入（Embedding）** + **位置编码（Positional Encoding）**
   - 重复 $N$ 层（原始论文 $N=6$）：**多头自注意力（MHA）** $\to$ **残差与层归一化（Add & Norm）** $\to$ **前馈网络（FFN）** $\to$ **Add & Norm**
3. 输出 4 个融合了整句上下文的向量，即图中的**“编码信息”（Memory）**。
   - **关键点**：整次翻译过程中，Encoder **只需要算这一次**，得到的编码信息会被缓存下来，供 Decoder 后面每一步反复查询。

---

### 阶段 2：解码器（Decoder）—— 自回归生成，逐词循环输出

Decoder 推理时不知道完整译文，必须按时间步**一个词一个词往外吐**（图中黄色回传箭头）：

| 解码步数 | Decoder 当前输入 | 结合 Encoder 编码信息后预测的下一个词 | 说明 |
| :---: | :--- | :---: | :--- |
| **第 1 步** | `[<bos>]` | **`I`** | `<bos>`（Begin of Sentence）作为“开始翻译”的启动信号 |
| **第 2 步** | `[<bos>, I]` | **`am`** | 把上一步生成的 `I` 拼回输入末尾，继续预测 |
| **第 3 步** | `[<bos>, I, am]` | **`a`** | 看到已生成的 `I am`，预测下一个词 `a` |
| **第 4 步** | `[<bos>, I, am, a]` | **`dog`** | 看到 `I am a`，对应源句里的 `"狗"`，预测出 `dog` |
| **第 5 步** | `[<bos>, I, am, a, dog]` | **`<eos>`** | 预测出结束符 `<eos>`（End of Sentence），**停止循环！** |

最终去掉首尾特殊符号，得到完整译文：**`"I am a dog"`**。

---

## 二、看懂左侧架构图里的 3 个关键衔接点

### 1. Decoder 内部为什么有**两层**注意力？

对照讲义左图，每层 Decoder 包含两个不同的多头注意力模块：

| 模块名称 | $Q, K, V$ 来自哪里？ | 核心作用 |
| :--- | :--- | :--- |
| **Masked Multi-Head Attention**（下层，掩码自注意力） | $Q, K, V$ 全来自 **Decoder 自身已生成的译文** | 让已生成的英文词互相参考（保证语法通顺），同时用**因果掩码**禁止前面的词偷看未来词 |
| **Multi-Head Attention**（中层，**交叉注意力 Cross-Attention**） | **$Q$ 来自 Decoder**，**$K, V$ 来自 Encoder 的编码信息** | **连接中英文的桥梁**：用当前译文去“提问”源句编码信息，决定下一步该重点翻译哪个中文词（如生成 `dog` 时重点关注 `"狗"`） |

### 2. 最后的 `Linear + Softmax` 怎么把向量变成英文单词？

1. Decoder 最高层在当前最新位置输出一个 $d_{\text{model}}$ 维（如 512 维）的向量；
2. **`Linear` 层**：把它投影到目标词表大小 $V$（如 30000 维），得到词表中每个词的原始打分（Logits）；
3. **`Softmax` 层**：将打分转为总和为 1 的概率分布（`Outputs Probabilities`）；
4. **解码选词**：选出概率最高的词（贪心解码 Greedy Search，或用 Beam Search / Top-p 采样）作为当前步的输出，并反馈给下一步。

### 3. 为什么左图底部写着 `Outputs shifted right`？（训练 vs. 推理对比）

| 对比维度 | 训练阶段（Training） | 推理阶段（Inference） |
| :--- | :--- | :--- |
| **标准答案是否已知** | 已知完整答案 `I am a dog <eos>` | 未知，只能靠模型自己一步步猜 |
| **Decoder 运行方式** | 把目标句**右移一位**变成 `[<bos>, I, am, a, dog]` **一次性并行输入**（Teacher Forcing），靠 `Masked MHA` 遮住未来词防作弊 | **串行自回归循环**：每一步只能预测 1 个新词，再拼到输入末尾送入下一步，直到生成 `<eos>` |
| **速度特点** | 训练高度并行，速度快 | 逐词生成较慢（工程上常用 **KV Cache** 缓存历史 $K, V$ 加速） |

---

## 三、推理过程中的因果掩码（逐步扩张的下三角矩阵）

![掩码注意力机制-推理过程中的因果掩码](./img/causal_mask_inference.png)

以讲义中逐步生成 `["<bos>", "I", "like", "playing", "ball"]` 为例，在不使用 KV Cache 的标准推理流程中，每一步都要把**截至当前已生成的全部词**送入 Decoder，并对当前长度 $L$ 施加 $L \times L$ 的上三角因果掩码：

| 推理步数 | 当前输入 $X$（长度 $L$） | 加因果掩码 + Softmax 后的注意力权重矩阵 $A$（$L \times L$） | 取最后一行预测 |
| :---: | :--- | :--- | :---: |
| **第 1 步** | `[<bos>]`（$L=1$） | `[[1]]` | `I` |
| **第 2 步** | `[<bos>, I]`（$L=2$） | `[[1, 0], [0.25, 0.75]]` | `like` |
| **第 3 步** | `[<bos>, I, like]`（$L=3$） | `[[1, 0, 0], [0.25, 0.75, 0], [0.1, 0.3, 0.6]]` | `playing` |
| **第 4 步** | `[<bos>, I, like, playing]`（$L=4$） | `[[1, 0, 0, 0], [0.25, 0.75, 0, 0], [0.1, 0.3, 0.6, 0], [0.1, 0.1, 0.4, 0.4]]` | `ball` |

### 两个关键收获

1. **推理时本来就没有未来词，为什么还要加因果掩码？**
   - 当输入 `[<bos>, I, like]` 时，如果不加因果掩码，前面的 `<bos>` 和 `I` 就会回头看到后面的 `like`，导致它们在隐藏层的向量表示与**训练阶段（只能看左侧历史词）不一致**，进而让高层特征失真；
   - 加上因果掩码后，每一步里**已生成历史词的注意力分布与训练时完全一致**。
2. **为什么这 4 张图直接引出了大模型加速神器 —— KV Cache？**
   - 仔细观察 4 张图右上角的矩阵 $A$：**第 4 步的前 3 行，和第 3 步的矩阵完全一模一样！** 前面算过的历史词的 $K、V$ 和注意力表示根本不会因为新词加入而改变；
   - 因此工程优化中只需把历史算好的 $K、V$ 缓存起来（**KV Cache**），第 4 步时只需为新词 `playing` 单独计算 $q_4, k_4, v_4$，拿 $q_4$ 与缓存的 $[k_1, k_2, k_3, k_4]$ 算出最后一行 `[0.1, 0.1, 0.4, 0.4]` 即可，大幅降低重复计算。

---

## 四、推理流程核心代码逻辑（PyTorch 风格）

```python
import torch

@torch.no_grad()
def greedy_decode(model, src_ids, bos_id, eos_id, max_len=50):
    """
    以贪心解码演示 Transformer 完整推理过程
    src_ids: (1, L_src)，例如 ["我", "是", "一条", "狗"] 对应的 Token ID
    """
    model.eval()

    # 1. 编码阶段：Encoder 只运行 1 次，得到源句的“编码信息”
    memory = model.encode(src_ids)  # (1, L_src, d_model)

    # 2. 解码阶段初始化：Decoder 输入先放一个起始符 <bos>
    tgt_ids = torch.tensor([[bos_id]], device=src_ids.device)  # (1, 1)

    # 3. 自回归循环：每次预测下一个词，直到生成 <eos> 或达到最大长度
    for _ in range(max_len):
        # 构造当前长度 L 的上三角因果掩码（与上图 1×1 -> 2×2 -> 3×3 -> 4×4 对应）
        L = tgt_ids.size(1)
        causal_mask = torch.triu(
            torch.full((L, L), float("-inf"), device=src_ids.device), diagonal=1
        )

        # Decoder 结合历史输入 tgt_ids、因果掩码与编码信息 memory，输出词表打分
        logits = model.decode(tgt_ids, memory, tgt_mask=causal_mask)  # (1, L, vocab_size)

        # 只取最后一个位置的打分，选出概率最高的下一个词（等价于 Softmax 后取最大）
        next_token_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (1, 1)

        # 拼接到输入序列末尾（图中黄色回传箭头）
        tgt_ids = torch.cat([tgt_ids, next_token_id], dim=1)

        # 如果吐出了结束符 <eos>，立刻结束推理
        if next_token_id.item() == eos_id:
            break

    return tgt_ids  # 例如 [<bos>, I, am, a, dog, <eos>]
```

> **衔接现代大语言模型（GPT / LLaMA / Qwen / DeepSeek）**：
> 现代对话大模型把左侧的 **Encoder 去掉了**，只保留 **Decoder-Only** 架构——把你的提问（Prompt）直接当作已输入的“前文”，然后用**一模一样的自回归循环**一个字一个字往外吐回答（这就是你看到 ChatGPT 像打字机一样逐字输出的底层原因！）。
