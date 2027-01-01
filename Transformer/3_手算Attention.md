# Self-Attention 手算全流程笔记：从 (B, T, D) 到最终输出

> **核心一句话**：Self-Attention 始终围绕 $(B, T, D)$ 这个形状展开。输入 $X$ 分别乘以 3 个权重矩阵，得到 $Q, K, V$。再用 $Q$ 和 $K$ 算出每句话内部的“注意力分配表”，最后用这张表对 $V$ 加权求和。**全程 B（Batch）维度互不串门。**

---

## 零、初始设定：构造输入张量 X

假设一次向模型输入 2 句话，每句话 4 个词。每个词经过 Embedding + 位置编码后是 3 维向量，打算投影成 2 维的 $Q, K, V$：

- **B = 2**（Batch Size）：Batch 0 为 “唱 跳 rap 篮球”，Batch 1 为 “鸡 你 太 美”
- **T = 4**（序列长度）：每句话 4 个 Token
- **D = 3**（输入维度）：每个词进入模型时的向量长度
- **$d_k = 2$**（投影维度）：投影后每个 $q, k, v$ 向量的长度

### 1. 输入张量 X，形状 (B=2, T=4, D=3)

**Batch 0（“唱 跳 rap 篮球”）**，形状 $(4, 3)$：

$$
X_0 = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 0 \\ 0 & 0 & 2 \end{bmatrix}
\begin{array}{l} \leftarrow \text{唱} \\ \leftarrow \text{跳} \\ \leftarrow \text{rap} \\ \leftarrow \text{篮球} \end{array}
$$

**Batch 1（“鸡 你 太 美”）**，形状 $(4, 3)$：

$$
X_1 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 1 & 1 \end{bmatrix}
\begin{array}{l} \leftarrow \text{鸡} \\ \leftarrow \text{你} \\ \leftarrow \text{太} \\ \leftarrow \text{美} \end{array}
$$

### 2. 三个共用的可训练权重矩阵，形状均为 $(D=3, d_k=2)$

所有句子、所有词共用同一套 $W^Q, W^K, W^V$：

$$
W^Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad
W^K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 0 & 0 \end{bmatrix}, \quad
W^V = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 0 & 1 \end{bmatrix}
$$

---

## 一、第一步：(B, T, D) 线性投影为 Q, K, V

- **公式**：$Q = XW^Q,\; K = XW^K,\; V = XW^V$
- **形状变化**：$(2, 4, 3)\ @\ (3, 2) \to (2, 4, 2)$（B 和 T 不变，只有最后一维从 3 压成 2）

### 1. 手算 Batch 0（“唱 跳 rap 篮球”）

**$Q_0 = X_0 W^Q$：**

- 唱 $[1, 0, 1] \times W^Q = [1\times 1+0\times 0+1\times 1,\ 1\times 0+0\times 1+1\times 0] = [2, 0]$
- 跳 $[0, 1, 1] \times W^Q = [0\times 1+1\times 0+1\times 1,\ 0\times 0+1\times 1+1\times 0] = [1, 1]$
- rap $[1, 1, 0] \times W^Q = [1\times 1+1\times 0+0\times 1,\ 1\times 0+1\times 1+0\times 0] = [1, 1]$
- 篮球 $[0, 0, 2] \times W^Q = [0\times 1+0\times 0+2\times 1,\ 0\times 0+0\times 1+2\times 0] = [2, 0]$

**$K_0 = X_0 W^K$：**

- 唱 $[1, 0, 1] \times W^K = [1\times 1+0\times 0+1\times 0,\ 1\times 1+0\times 1+1\times 0] = [1, 1]$
- 跳 $[0, 1, 1] \times W^K = [0\times 1+1\times 0+1\times 0,\ 0\times 1+1\times 1+1\times 0] = [0, 1]$
- rap $[1, 1, 0] \times W^K = [1\times 1+1\times 0+0\times 0,\ 1\times 1+1\times 1+0\times 0] = [1, 2]$
- 篮球 $[0, 0, 2] \times W^K = [0\times 1+0\times 0+2\times 0,\ 0\times 1+0\times 1+2\times 0] = [0, 0]$

**$V_0 = X_0 W^V$：**

- 唱 $[1, 0, 1] \times W^V = [1\times 1+0\times 1+1\times 0,\ 1\times 0+0\times 1+1\times 1] = [1, 1]$
- 跳 $[0, 1, 1] \times W^V = [0\times 1+1\times 1+1\times 0,\ 0\times 0+1\times 1+1\times 1] = [1, 2]$
- rap $[1, 1, 0] \times W^V = [1\times 1+1\times 1+0\times 0,\ 1\times 0+1\times 1+0\times 1] = [2, 1]$
- 篮球 $[0, 0, 2] \times W^V = [0\times 1+0\times 1+2\times 0,\ 0\times 0+0\times 1+2\times 1] = [0, 2]$

### 2. 手算 Batch 1（“鸡 你 太 美”）

**$Q_1 = X_1 W^Q$：**

- 鸡 $[1, 0, 0] \times W^Q = [1\times 1+0\times 0+0\times 1,\ 1\times 0+0\times 1+0\times 0] = [1, 0]$
- 你 $[0, 1, 0] \times W^Q = [0\times 1+1\times 0+0\times 1,\ 0\times 0+1\times 1+0\times 0] = [0, 1]$
- 太 $[0, 0, 1] \times W^Q = [0\times 1+0\times 0+1\times 1,\ 0\times 0+0\times 1+1\times 0] = [1, 0]$
- 美 $[1, 1, 1] \times W^Q = [1\times 1+1\times 0+1\times 1,\ 1\times 0+1\times 1+1\times 0] = [2, 1]$

**$K_1 = X_1 W^K$：**

- 鸡 $[1, 0, 0] \times W^K = [1\times 1+0\times 0+0\times 0,\ 1\times 1+0\times 1+0\times 0] = [1, 1]$
- 你 $[0, 1, 0] \times W^K = [0\times 1+1\times 0+0\times 0,\ 0\times 1+1\times 1+0\times 0] = [0, 1]$
- 太 $[0, 0, 1] \times W^K = [0\times 1+0\times 0+1\times 0,\ 0\times 1+0\times 1+1\times 0] = [0, 0]$
- 美 $[1, 1, 1] \times W^K = [1\times 1+1\times 0+1\times 0,\ 1\times 1+1\times 1+1\times 0] = [1, 2]$

**$V_1 = X_1 W^V$：**

- 鸡 $[1, 0, 0] \times W^V = [1\times 1+0\times 1+0\times 0,\ 1\times 0+0\times 1+0\times 1] = [1, 0]$
- 你 $[0, 1, 0] \times W^V = [0\times 1+1\times 1+0\times 0,\ 0\times 0+1\times 1+0\times 1] = [1, 1]$
- 太 $[0, 0, 1] \times W^V = [0\times 1+0\times 1+1\times 0,\ 0\times 0+0\times 1+1\times 1] = [0, 1]$
- 美 $[1, 1, 1] \times W^V = [1\times 1+1\times 1+1\times 0,\ 1\times 0+1\times 1+1\times 1] = [2, 2]$

### 3. 叠在一起看三维张量 (2, 4, 2)

```python
Q = [                      # shape (2, 4, 2)
    [   # Batch 0 (唱跳rap篮球)
        [2, 0],  # 唱
        [1, 1],  # 跳
        [1, 1],  # rap
        [2, 0],  # 篮球
    ],
    [   # Batch 1 (鸡你太美)
        [1, 0],  # 鸡
        [0, 1],  # 你
        [1, 0],  # 太
        [2, 1],  # 美
    ],
]
```

```python
K = [                      # shape (2, 4, 2)
    [   # Batch 0 (唱跳rap篮球)
        [1, 1],  # 唱
        [0, 1],  # 跳
        [1, 2],  # rap
        [0, 0],  # 篮球
    ],
    [   # Batch 1 (鸡你太美)
        [1, 1],  # 鸡
        [0, 1],  # 你
        [0, 0],  # 太
        [1, 2],  # 美
    ],
]
```

```python
V = [                      # shape (2, 4, 2)
    [   # Batch 0 (唱跳rap篮球)
        [1, 1],  # 唱
        [1, 2],  # 跳
        [2, 1],  # rap
        [0, 2],  # 篮球
    ],
    [   # Batch 1 (鸡你太美)
        [1, 0],  # 鸡
        [1, 1],  # 你
        [0, 1],  # 太
        [2, 2],  # 美
    ],
]
```

> ⚠️ **易错点：为什么 $d_k = 2$，而不是 3？**
>
> - $d_k$ 不是指“三维张量有 3 个轴”，也不是原始输入 $X$ 的 $D=3$。
> - $d_k$ 指**单个 Key 向量里有多少个数**，也就是 $Q, K$ 的形状 $(B, T, d_k)$ 中的最后一个数字。
> - 因为 $W^K$ 是 $3 \times 2$，原本 3 维的词向量被压成了 2 维。后面做点积时只有 2 对数字相乘相加，所以 $d_k = 2$。

---

## 二、第二步：三维矩阵乘法算相关性打分 $QK^\top$

- **形状变化**：$(2, 4, 2)\ @\ (2, 2, 4) \to (2, 4, 4)$

> 💡 **高维矩阵乘法口诀**：前面的 Batch 维度保持不变（逻辑上就是一个 `for b in range(2)` 循环），只对最后两个维度做转置和普通二维矩阵乘法。

### 1. 对 K 的最后两维做转置：`K.transpose(-2, -1)`

$(2, 4, 2) \to (2, 2, 4)$，每张 $4 \times 2$ 的矩阵各自行列互换：

$$
K_0^\top = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 1 & 1 & 2 & 0 \end{bmatrix}, \qquad
K_1^\top = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 1 & 1 & 0 & 2 \end{bmatrix}
$$

### 2. 各自做二维矩阵乘法 (4, 2) @ (2, 4) → (4, 4)

**Batch 0（$Q_0 K_0^\top$）：**

- 唱 $[2, 0] \times K_0^\top = [2\times 1+0\times 1,\ 2\times 0+0\times 1,\ 2\times 1+0\times 2,\ 2\times 0+0\times 0] = [2, 0, 2, 0]$
- 跳 $[1, 1] \times K_0^\top = [1\times 1+1\times 1,\ 1\times 0+1\times 1,\ 1\times 1+1\times 2,\ 1\times 0+1\times 0] = [2, 1, 3, 0]$
- rap $[1, 1] \times K_0^\top$ = 同“跳” $= [2, 1, 3, 0]$
- 篮球 $[2, 0] \times K_0^\top$ = 同“唱” $= [2, 0, 2, 0]$

**Batch 1（$Q_1 K_1^\top$）：**

- 鸡 $[1, 0] \times K_1^\top = [1\times 1+0\times 1,\ 1\times 0+0\times 1,\ 1\times 0+0\times 0,\ 1\times 1+0\times 2] = [1, 0, 0, 1]$
- 你 $[0, 1] \times K_1^\top = [0\times 1+1\times 1,\ 0\times 0+1\times 1,\ 0\times 0+1\times 0,\ 0\times 1+1\times 2] = [1, 1, 0, 2]$
- 太 $[1, 0] \times K_1^\top$ = 同“鸡” $= [1, 0, 0, 1]$
- 美 $[2, 1] \times K_1^\top = [2\times 1+1\times 1,\ 2\times 0+1\times 1,\ 2\times 0+1\times 0,\ 2\times 1+1\times 2] = [3, 1, 0, 4]$

---

## 三、第三步：缩放（除以 $\sqrt{d_k}$）

- **形状变化**：保持 $(2, 4, 4)$ 不变

这里 $d_k = 2$，所以 $\sqrt{d_k} = \sqrt{2} \approx 1.414$。把两张 $4 \times 4$ 表格里的每一个数逐个除以 1.414：

**Batch 0 缩放后（$\text{scores}_0$）：**

$$
\begin{bmatrix}
1.41 & 0.00 & 1.41 & 0.00 \\
1.41 & 0.71 & 2.12 & 0.00 \\
1.41 & 0.71 & 2.12 & 0.00 \\
1.41 & 0.00 & 1.41 & 0.00
\end{bmatrix}
\begin{array}{l} \leftarrow \text{唱} \\ \leftarrow \text{跳} \\ \leftarrow \text{rap} \\ \leftarrow \text{篮球} \end{array}
$$

**Batch 1 缩放后（$\text{scores}_1$）：**

$$
\begin{bmatrix}
0.71 & 0.00 & 0.00 & 0.71 \\
0.71 & 0.71 & 0.00 & 1.41 \\
0.71 & 0.00 & 0.00 & 0.71 \\
2.12 & 0.71 & 0.00 & 2.83
\end{bmatrix}
\begin{array}{l} \leftarrow \text{鸡} \\ \leftarrow \text{你} \\ \leftarrow \text{太} \\ \leftarrow \text{美} \end{array}
$$

---

## 四、第四步：按行做 Softmax（`dim=-1`）

- **形状变化**：保持 $(2, 4, 4)$ 不变
- **单行计算三步法**：每个数取 $e^x$ → 求这一行的总和 → 每个数除以总和

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

> 💡 **为什么必须是 `dim=-1`（按行做）？**
>
> - 形状 $(B, T_{\text{query}}, T_{\text{key}})$ 中，每一行代表“某一个词对整句话所有词的打分”。
> - 按行做 Softmax，才能保证每个词分出去的注意力总和正好是 100%（1.00），方便下一步做加权平均。
> - 如果误写成 `dim=1`（按列），单行权重和不为 1；误写成 `dim=0`（按 Batch），会把两句不相关的话混在一起归一化。

### 1. 手算 Batch 0 每一行（得到 $A_0$）

- **唱 / 篮球** $[1.41, 0.00, 1.41, 0.00]$：
  - $e^x = [4.10, 1.00, 4.10, 1.00]$，总和 $= 10.20$
  - 除以总和 $\approx [0.40, 0.10, 0.40, 0.10]$
- **跳 / rap** $[1.41, 0.71, 2.12, 0.00]$：
  - $e^x = [4.10, 2.03, 8.33, 1.00]$，总和 $= 15.46$
  - 除以总和 $\approx [0.27, 0.13, 0.54, 0.06]$

### 2. 手算 Batch 1 每一行（得到 $A_1$）

- **鸡 / 太** $[0.71, 0.00, 0.00, 0.71]$：
  - $e^x = [2.03, 1.00, 1.00, 2.03]$，总和 $= 6.06$
  - 除以总和 $\approx [0.33, 0.17, 0.17, 0.33]$
- **你** $[0.71, 0.71, 0.00, 1.41]$：
  - $e^x = [2.03, 2.03, 1.00, 4.10]$，总和 $= 9.16$
  - 除以总和 $\approx [0.22, 0.22, 0.11, 0.45]$
- **美** $[2.12, 0.71, 0.00, 2.83]$：
  - $e^x = [8.33, 2.03, 1.00, 16.95]$，总和 $= 28.31$
  - 除以总和 $\approx [0.29, 0.07, 0.04, 0.60]$

### 3. 最终的注意力权重矩阵（每行之和均为 1.00）

$$
A_0 = \begin{bmatrix}
0.40 & 0.10 & 0.40 & 0.10 \\
0.27 & 0.13 & 0.54 & 0.06 \\
0.27 & 0.13 & 0.54 & 0.06 \\
0.40 & 0.10 & 0.40 & 0.10
\end{bmatrix}, \qquad
A_1 = \begin{bmatrix}
0.33 & 0.17 & 0.17 & 0.33 \\
0.22 & 0.22 & 0.11 & 0.45 \\
0.33 & 0.17 & 0.17 & 0.33 \\
0.29 & 0.07 & 0.04 & 0.60
\end{bmatrix}
$$

---

## 五、第五步：与 V 相乘，加权汇总输出

- **公式**：$\text{Output} = AV$
- **形状变化**：$(2, 4, 4)\ @\ (2, 4, 2) \to (2, 4, 2)$

> 💡 **物理直觉**：$AV$ 的每一行，就是按该行的注意力百分比，把这句话里 4 个词的 $V$ 向量加权合成一个新的 2 维向量。

### 1. 手算 Batch 0 输出（$A_0 V_0$）

回顾 $V_0$：唱 $[1,1]$、跳 $[1,2]$、rap $[2,1]$、篮球 $[0,2]$

**唱 / 篮球：**

$$
\begin{aligned}
O_{\text{唱}} &= 0.40[1, 1] + 0.10[1, 2] + 0.40[2, 1] + 0.10[0, 2] \\
&= [0.40 + 0.10 + 0.80 + 0,\quad 0.40 + 0.20 + 0.40 + 0.20] = \mathbf{[1.30,\; 1.20]}
\end{aligned}
$$

**跳 / rap：**

$$
\begin{aligned}
O_{\text{跳}} &= 0.27[1, 1] + 0.13[1, 2] + 0.54[2, 1] + 0.06[0, 2] \\
&= [0.27 + 0.13 + 1.08 + 0,\quad 0.27 + 0.26 + 0.54 + 0.12] = \mathbf{[1.48,\; 1.19]}
\end{aligned}
$$

### 2. 手算 Batch 1 输出（$A_1 V_1$）

回顾 $V_1$：鸡 $[1,0]$、你 $[1,1]$、太 $[0,1]$、美 $[2,2]$

**鸡 / 太：**

$$
\begin{aligned}
O_{\text{鸡}} &= 0.33[1, 0] + 0.17[1, 1] + 0.17[0, 1] + 0.33[2, 2] \\
&= [0.33 + 0.17 + 0 + 0.66,\quad 0 + 0.17 + 0.17 + 0.66] = \mathbf{[1.16,\; 1.00]}
\end{aligned}
$$

**你：**

$$
\begin{aligned}
O_{\text{你}} &= 0.22[1, 0] + 0.22[1, 1] + 0.11[0, 1] + 0.45[2, 2] \\
&= [0.22 + 0.22 + 0 + 0.90,\quad 0 + 0.22 + 0.11 + 0.90] = \mathbf{[1.34,\; 1.23]}
\end{aligned}
$$

**美：**

$$
\begin{aligned}
O_{\text{美}} &= 0.29[1, 0] + 0.07[1, 1] + 0.04[0, 1] + 0.60[2, 2] \\
&= [0.29 + 0.07 + 0 + 1.20,\quad 0 + 0.07 + 0.04 + 1.20] = \mathbf{[1.56,\; 1.31]}
\end{aligned}
$$

### 3. 最终输出张量 (2, 4, 2)

```python
Output = [                 # shape (2, 4, 2)
    [   # Batch 0 (唱跳rap篮球)
        [1.30, 1.20],  # 唱
        [1.48, 1.19],  # 跳
        [1.48, 1.19],  # rap
        [1.30, 1.20],  # 篮球
    ],
    [   # Batch 1 (鸡你太美)
        [1.16, 1.00],  # 鸡
        [1.34, 1.23],  # 你
        [1.16, 1.00],  # 太
        [1.56, 1.31],  # 美
    ],
]
```

两张 $4 \times 2$ 的结果表叠在一起，就是最终形状为 $(2, 4, 2)$ 的输出张量。

---

## 附：完整公式与形状速查

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

| 步骤 | 操作 | 形状变化 |
|---|---|---|
| 1 | $Q, K, V = XW^Q, XW^K, XW^V$ | $(2,4,3) \to (2,4,2)$ |
| 2 | $QK^\top$ | $(2,4,2)\ @\ (2,2,4) \to (2,4,4)$ |
| 3 | $\div \sqrt{d_k}$ | $(2,4,4)$ 不变 |
| 4 | `softmax(dim=-1)` | $(2,4,4)$ 不变 |
| 5 | $AV$ | $(2,4,4)\ @\ (2,4,2) \to (2,4,2)$ |