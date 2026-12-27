# Transformer 模型的训练过程（Training）

> 与推理时“逐词循环输出”不同，Transformer 在训练时已知标准答案，因此采用 **Teacher Forcing（教师强制） + 因果掩码（Causal Mask）**：**一次性并行**将整句输入和目标句全部送入模型，一次前向传播同时算出所有位置的损失，再通过**反向传播（图中红色箭头）**端到端同步更新 Decoder 和 Encoder 的全部参数。

![Transformer训练过程讲义](./img/transformer_training.png)

---

## 一、看懂讲义里的完整训练流程（`"我 是 一条 狗"` $\to$ `"I am a dog"`）

### 1. 前向传播（图中黑色箭头向上：全部并行，一次算完！）

- **Encoder 输入**：`["我", "是", "一条", "狗"]` $\to$ 一次性编码出整句的**编码信息**。
- **Decoder 输入（`Outputs shifted right`，右移一位）**：`["<bos>", "I", "am", "a", "dog"]`（深棕色 5 个方块**同时并行送入**，没有推理时的黄色循环箭头！）。
- **监督标签（标准答案 Target）**：`["I", "am", "a", "dog", "<eos>"]`（与 Decoder 输入恰好错开一位）。

一次前向传播就能同时得到 5 个位置的预测输出 `O`，并分别与标准答案对比计算**交叉熵损失（Cross-Entropy Loss）**：

| 位置 | Decoder 输入 | 掩码后可见的历史词 | 预测目标（标准答案） | 对应损失 |
| :---: | :---: | :--- | :---: | :---: |
| 1 | `<bos>` | `<bos>` | **`I`** | $L(\text{I})$ |
| 2 | `I` | `<bos>, I` | **`am`** | $L(\text{am})$ |
| 3 | `am` | `<bos>, I, am` | **`a`** | $L(\text{a})$ |
| 4 | `a` | `<bos>, I, am, a` | **`dog`** | $L(\text{dog})$ |
| 5 | `dog` | `<bos>, I, am, a, dog` | **`<eos>`** | $L(\text{<eos>})$ |

把所有有效位置的损失取平均，得到这一句话的总损失：

$$\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T} L(y_t) = \frac{1}{5}\Big(L(\text{I}) + L(\text{am}) + L(\text{a}) + L(\text{dog}) + L(\text{<eos>})\Big)$$

### 2. 反向传播（图中红色箭头向下、向左：端到端一起学！）

- 算出总损失 $\mathcal{L}$ 后，梯度沿**红色箭头**从顶部一路回传：
  1. 先回传到 **Decoder**，更新输出线性层、FFN、交叉注意力、掩码自注意力以及目标词嵌入矩阵；
  2. 再穿过中间“编码信息”处的**红色向左箭头**回传到 **Encoder**，同步更新源语言多头注意力、FFN 和源词嵌入矩阵。
- 由此，整个 Transformer 的所有权重（包括第 1 节学的词嵌入矩阵、第 3 节学的 $W^q, W^k, W^v$ 等）全部端到端联合训练完成。

---

## 二、训练阶段最核心的两个机制

### 1. 什么是 Teacher Forcing（教师强制）？

训练时直接把**标准答案** `[<bos>, I, am, a, dog]` 喂给 Decoder，而不是拿模型上一步自己猜的词喂给下一步：
- **防止误差滚雪球**：刚训练时模型很容易猜错，如果把猜错的词传给下一步，后面全跟着跑偏、很难收敛；
- **解放并行算力**：不需要等上一步猜完才能算下一步，5 个位置可以一次性塞进 GPU 并行计算。

### 2. 因果掩码（Causal Mask / Look-Ahead Mask）的具体流程

既然 `["<bos>", "I", "am", "a", "dog"]` 是一次性并行输入 Decoder 的，如果不做遮挡，位置 1（`<bos>`）在算自注意力时就会直接“偷看”到后面位置 2 的 `"I"`——变成开卷抄答案，考试（推理）时就会彻底失效。

![掩码注意力机制-因果掩码讲义](./img/causal_mask.png)

结合讲义中 `["<bos>", "I", "like", "playing", "ball"]`（$L=5,\; d=5,\; d_k=3$）的矩阵计算流程，因果掩码分 4 步完成：

1. **线性投影生成 $Q, K, V$**：输入 $X_{(5\times 5)}$ 分别乘以 $W^q, W^k, W^v_{(5\times 3)}$，得到 $Q, K, V_{(5\times 3)}$。
2. **缩放点积 + 上三角掩码**：计算 $\text{Scores} = \frac{QK^\top}{\sqrt{d_k}} + \text{Mask}$，把 $5\times 5$ 矩阵中**主对角线右上方的未来位置全部设为 $-\infty$**，主对角线及左下角保留原始打分。
3. **经 Softmax 得到下三角注意力权重矩阵 $A = \text{softmax}(\text{Scores})$**：因为 $e^{-\infty} = 0$，右上角未来位置权重全部归零，每行权重之和依然严格等于 `1`（对应讲义右上角数值矩阵）：

| Query $\backslash$ Key | `<bos>` | `I` | `like` | `playing` | `ball` | 行和 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`<bos>`** | `1` | `0` | `0` | `0` | `0` | `1.00` |
| **`I`** | `0.25` | `0.75` | `0` | `0` | `0` | `1.00` |
| **`like`** | `0.1` | `0.3` | `0.6` | `0` | `0` | `1.00` |
| **`playing`** | `0.1` | `0.1` | `0.4` | `0.4` | `0` | `1.00` |
| **`ball`** | `0.1` | `0.15` | `0.15` | `0.3` | `0.3` | `1.00` |

4. **加权汇聚输出 $AV_{(5\times 3)}$**：以第 3 行 `"like"` 为例：
   $$O_{\text{like}} = 0.1\,v_{\text{<bos>}} + 0.3\,v_{\text{I}} + 0.6\,v_{\text{like}} + 0\cdot v_{\text{playing}} + 0\cdot v_{\text{ball}}$$
   可以看到，`"playing"` 和 `"ball"` 的权重严格为 `0`，**每个词只能吸收自己和历史词的信息，绝对看不到未来的词**——既实现了训练并行，又严格模拟了推理时的真实限制。

---

## 三、训练过程 vs. 推理过程核心对比

| 对比维度 | 训练（第 9 节） | 推理（第 8 节） |
| :--- | :--- | :--- |
| **Decoder 输入** | 标准答案右移一位 `[<bos>, I, am, a, dog]` | 从 `[<bos>]` 开始，每步拼回模型自己刚生成的词 |
| **计算方式** | **一次性并行**算出全部 5 个位置 | **循环串行**自回归，1 步只生成 1 个词 |
| **需要因果掩码？** | **必须**（防止并行输入时偷看未来答案） | 逐步生成时天然看不到未来词（按序列输入保持一致） |
| **是否有反向传播？** | **有**（红箭头回传更新 Decoder 与 Encoder） | **无**（`torch.no_grad()`，只做前向预测） |

---

## 四、PyTorch 极简单步训练代码

```python
import torch
import torch.nn as nn

# 假设词表大小 vocab_size = 10000，pad_id = 0
criterion = nn.CrossEntropyLoss(ignore_index=0)  # 自动忽略 <PAD> 位置的损失

def train_step(model, optimizer, src_ids, tgt_ids):
    """
    src_ids: (B, L_src)，如 ["我", "是", "一条", "狗"]
    tgt_ids: (B, L_tgt)，完整目标序列，如 ["<bos>", "I", "am", "a", "dog", "<eos>"]
    """
    model.train()
    optimizer.zero_grad()

    # 1. 构造右移输入与监督标签（错开 1 位）
    tgt_input = tgt_ids[:, :-1]   # ["<bos>", "I", "am", "a", "dog"]
    tgt_label = tgt_ids[:, 1:]    # ["I", "am", "a", "dog", "<eos>"]

    # 2. 构造上三角为 -inf 的因果掩码 (L, L)
    L = tgt_input.size(1)
    causal_mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1).to(src_ids.device)

    # 3. 一次性并行前向传播（Encoder + Decoder + Linear）: (B, L, vocab_size)
    logits = model(src_ids, tgt_input, tgt_mask=causal_mask)

    # 4. 计算所有位置的平均交叉熵损失
    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))

    # 5. 反向传播（图中红色箭头）：同步更新 Decoder 和 Encoder 权重
    loss.backward()
    optimizer.step()
    return loss.item()
```
