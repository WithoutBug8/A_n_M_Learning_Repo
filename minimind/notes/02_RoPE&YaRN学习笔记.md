# RoPE 旋转位置编码 & YaRN 长度外推

> **RoPE（Rotary Position Embedding，旋转位置编码）** 是现代大模型（LLaMA、Qwen、DeepSeek、MiniMind 等）最核心的位置编码方式：它不在输入端“加”位置向量，而是把注意力层中的 $Q, K$ 向量按位置**旋转**对应角度，从而用**绝对位置的旋转，自然实现相对位置的注意力计算**。
>
> **YaRN（Yet another RoPE extensioN）** 则是解决 RoPE **长度外推**（推理文本比训练更长）的主流方法：它不对所有维度一刀切压缩，而是**按频率分而治之**（高频秒针不压缩、低频时针按倍率压缩、中频平滑过渡），让只训练过 `2048` 长度的模型也能稳定处理 `32768` 长文本。

![MiniMind Dense 架构图](./img/LLM-structure.jpg)

---

## 第一部分：RoPE 旋转位置编码

### 一、为什么要用 RoPE？（对比传统绝对位置编码）

之前学的传统正余弦位置编码（详见 [2_位置编码.md](../../Transformer/2_位置编码.md)）属于**绝对位置编码**：在进入模型最开头时，把位置编码直接**加**到词向量上（`X = Embedding + PE`）。

但自然语言里真正决定语义的往往是**相对距离**，而不是绝对下标。看下面两句话：
- 句子 A：`[我(0), 爱(1), 吃(2), 苹果(3)]` → “吃”和“苹果”相距 `3 - 2 = 1`
- 句子 B：`[今天(0), 中午(1), 我(2), 爱(3), 吃(4), 苹果(5)]` → “吃”和“苹果”相距 `5 - 4 = 1`

两句话里，“吃”和“苹果”的**绝对位置完全不同**，但它们的**相对关系一模一样**。

#### 传统正余弦位置编码（相加式）的数学痛点：产生“交叉噪声”

传统做法把位置向量 $P$ 直接**加**到词向量 $X$ 上，再乘权重得到 $Q, K$：

$$Q = W_q(X_m + P_m), \qquad K = W_k(X_n + P_n)$$

为了直观，先省略 $W_q, W_k$，直接把注意力点积 $\text{Score}$ 展开：

$$\begin{aligned}
\text{Score} &= (X_m + P_m)(X_n + P_n)^T \\
&= (X_m + P_m)(X_n^T + P_n^T) \\
&= \underbrace{X_m X_n^T}_{\text{纯语义}} + \underbrace{X_m P_n^T + P_m X_n^T}_{\text{交叉噪声}} + \underbrace{P_m P_n^T}_{\text{纯相对位置}}
\end{aligned}$$

可以看到展开后的 4 项里存在明显缺陷：
1. **$X_m X_n^T$（纯语义）** 和 **$P_m P_n^T$（纯相对位置）** 是我们想要的；
2. **$X_m P_n^T + P_m X_n^T$（交叉噪声）**：把“一个词的语义”和“另一个词的绝对位置”硬凑在一起做点积，毫无物理意义，纯粹是干扰噪声（而且实际乘上 $W_q, W_k$ 后，连 $P_m P_n^T$ 纯净的相对位置性质也会被投影破坏）；
3. **只加在最底层输入**：随着层数变深，位置信息容易衰减，且遇到超出训练长度的文本难以泛化。

#### RoPE 的破局思路（相乘 / 旋转式）

对应架构图 `LLM-structure.jpg` 中 GQA 里的 `RoPE` 模块：**不在输入端做加法，而是直接对每一层算完 $W_q, W_k$ 之后的 $Q$ 和 $K$ 做旋转**（不旋转 $V$）。最终点积化简为 $q^T R((n-m)\theta) k$，**彻底消除了交叉噪声**，语义与相对距离干净地融为一体！**降低了计算成本💰**

---

### 二、核心直觉与 2D 手算例子（为什么“旋转 = 相对位置”？）

#### 1. 二维旋转公式

把一个二维向量 $v = \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$ 绕原点逆时针旋转角度 $\alpha$，只需要左乘一个 **2×2 旋转矩阵**：

$$R(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}$$

展开后就是：

$$\begin{bmatrix} x'_1 \\ x'_2 \end{bmatrix} = \begin{bmatrix} x_1 \cos\alpha - x_2 \sin\alpha \\ x_2 \cos\alpha + x_1 \sin\alpha \end{bmatrix}$$

#### 2. 具体例子：看看点积发生了什么神奇的事！

假设每个位置向前走一步，就逆时针多转 $\theta = 10^\circ$（固定角速度）：
- 位置 $m$ 的查询向量 $q$ → 旋转 $m\theta$ 得到 $q' = R(m\theta)q$
- 位置 $n$ 的键向量 $k$ → 旋转 $n\theta$ 得到 $k' = R(n\theta)k$

回想向量点积的几何意义：$q' \cdot k' = \|q'\|\|k'\|\cos(\text{夹角})$。
1. **旋转不改变向量长度**（$\|q'\|=\|q\|,\; \|k'\|=\|k\|$）。
2. **夹角只取决于转角差**：
   - 在句子 A 里：“吃”在 $m=2$（转 $20^\circ$），“苹果”在 $n=3$（转 $30^\circ$）→ 两者相对多转了 **$30^\circ - 20^\circ = 10^\circ$**。
   - 在句子 B 里：“吃”在 $m=4$（转 $40^\circ$），“苹果”在 $n=5$（转 $50^\circ$）→ 两者相对多转的**依然是 $50^\circ - 40^\circ = 10^\circ$**！

#### 3. 数学证明（只用高中三角函数，3 步直接看懂！）

不用记“正交矩阵”，直接一步步展开就能看到为什么只剩相对位置差：

**第 1 步：把旋转后的点积写开**（用矩阵转置法则 $(AB)^T = B^T A^T$）

$$\text{Score} = (q')^T \cdot k' = \big(R(m\theta) q\big)^T \cdot \big(R(n\theta) k\big) = q^T \cdot R(m\theta)^T \cdot R(n\theta) \cdot k$$

**第 2 步：化简中间的 $R(m\theta)^T$**（记 $\alpha = m\theta$，转置 = 行列互换）

$$R(\alpha)^T = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}^T = \begin{pmatrix} \cos\alpha & \sin\alpha \\ -\sin\alpha & \cos\alpha \end{pmatrix}$$

回忆高中奇偶函数性质：**$\cos(-\alpha) = \cos\alpha$、$\sin(-\alpha) = -\sin\alpha$**，直接代换进去：

$$= \begin{pmatrix} \cos(-\alpha) & -\sin(-\alpha) \\ \sin(-\alpha) & \cos(-\alpha) \end{pmatrix} = R(-\alpha) = R(-m\theta)$$

> 一句话秒记：**旋转矩阵的转置 = 往反方向转回去！**

**第 3 步：把两次旋转合并**

一个向量先转 $\beta = n\theta$、再倒转 $-\alpha = -m\theta$，合起来就是直接旋转 $(n - m)\theta$（用两角和差公式乘开矩阵也能严格得到相同结果）：

$$R(-m\theta) \cdot R(n\theta) = R\big((n - m)\theta\big)$$

代回第 1 步，得到最终结论：

$$\text{Score} = q^T \cdot R\big((n - m)\theta\big) \cdot k$$

✨ **结论**：虽然我们只用每个 Token 自己的**绝对位置** $m$ 和 $n$ 各自做旋转，但一旦 $Q$ 和 $K$ 做点积算注意力分数，结果中只剩下**相对位置差 $(n - m)$**！

---

### 三、从 2 维推广到高维（分块对角旋转矩阵）

真实模型里，每个 Token 的向量不是 2 维，而是高维的（例如大型模型总维度 `4096`，或 MiniMind 中 `hidden_size = 512` 拆成 `8` 个头后，每个注意力头 `head_dim = 64` 维）。

#### 1. 高维怎么旋转？—— 构造“分块对角矩阵”

把 $d$ 维列向量 $x = [x_0, x_1, x_2, x_3, \dots, x_{d-2}, x_{d-1}]^T$ **两两分组**，变成 $d/2$ 对独立的 2D 平面向量（例如 64 维拆成 32 对，4096 维拆成 2048 对）。

对应的 $d \times d$ 高维旋转矩阵 $R_{\Theta, m}^d$ 就是一个**分块对角矩阵**——主对角线上排满 $2 \times 2$ 的小旋转矩阵，**其余所有位置全填 `0`**：

$$\underbrace{\begin{pmatrix}
\cos m\theta_0 & -\sin m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_0 & \cos m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_1 & -\sin m\theta_1 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_1 & \cos m\theta_1 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{\frac{d}{2}-1} & -\sin m\theta_{\frac{d}{2}-1} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{\frac{d}{2}-1} & \cos m\theta_{\frac{d}{2}-1}
\end{pmatrix}}_{(d,\; d)\text{ 分块对角矩阵}}
\begin{pmatrix}
x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-2} \\ x_{d-1}
\end{pmatrix}$$

#### 2. 手动按行乘一遍：为什么“各对之间完全互不干扰”？

拿矩阵的每一行去点乘右边的高维列向量 $x$（例如讲义里的 `[0.9, 0.21, ..., 1.23, ..., -0.3, 9.23]^T`）：
- **算第 0、1 维时**：矩阵第 0、1 行除了前两列，后面全是 `0`！乘完只剩下：
  $$\begin{aligned}
  x'_0 &= x_0 \cos(m\theta_0) - x_1 \sin(m\theta_0) + 0\cdot x_2 + 0\cdot x_3 + \cdots \\
  x'_1 &= x_0 \sin(m\theta_0) + x_1 \cos(m\theta_0) + 0\cdot x_2 + 0\cdot x_3 + \cdots
  \end{aligned}$$
  👉 **只旋转了第 0、1 维，完全不会干扰到第 2、3 维及后面所有维度！**
- **算第 2、3 维时**：矩阵第 2、3 行只有第 2、3 列非零，其余全 `0` → **只独立旋转 $(x_2, x_3)$**！
- **高维点积依然只依赖相对位置**：因为每对各自独立，高维点积等于这 $d/2$ 个 2D 平面点积的总和，每一对都满足 $(n - m)\theta_i$，所以加起来**整体依然严格只取决于相对距离 $(n - m)$**！

#### 3. 为什么每一对要配不同的转速 $\theta_i$？（多频率机制）

很多讲义入门时会先在每个小块里都写同一个 $\alpha$ 方便理解结构；实际 RoPE 中，第 $i$ 个 $2 \times 2$ 小块（$i = 0, 1, \dots, \frac{d}{2}-1$）会分配**不同的角速度 $\theta_i$**：

$$\theta_i = \frac{1}{\text{base}^{\frac{2i}{d}}} = \text{rope\_theta}^{-\frac{2i}{d}}$$

（早期 LLaMA 中 `rope_theta = 10000`，MiniMind / Qwen 等现代模型常增大到 `rope_theta = 1000000` 以更好地支持长文本。）

- **为什么要不同转速？** 如果所有对都用同一个角度 $\alpha$，转满 $360^\circ$ 后位置编码就会周期重复，分不清相隔一整圈的词；配上不同频率就像**时钟的秒针、分针、时针组合**：
  - **低维（$i$ 小，如 $i=0$）**：$\theta_0 = 1$ 弧度/Token，走约 $6.28$ 个词就转满一圈 → **像秒针（高频）**，专门精细捕捉相邻几个词的先后关系。
  - **高维（$i$ 大，如 $i=31$）**：$\theta_{31} \approx 10^{-6}$ 弧度/Token，走几百万个词才转一圈 → **像时针（低频）**，专门捕捉隔着几百上千字的远距离依赖。
  - **保证超长序列不重复/不重叠**：就像真实时钟里秒针每 60 秒就重复一次，但“时+分+秒”的**整体组合状态** 12 小时内绝不会重复；RoPE 用 32 组不同转速的指针组合起来，保证了即使序列非常长，整体旋转状态也极难撞车重复！

---

### 四、工程化简：从“极度稀疏大矩阵”到 `rotate_half`

看上面那个 $(d, d)$ 的分块对角矩阵，马上能发现一个惊人的浪费：
- 以讲义里的 `(4096, 4096)` 为例：总共有 $4096 \times 4096 \approx 1677\text{ 万}$ 个数，但真正非零的只有对角线上的 $4096 \times 2 = 8192$ 个数，**超过 99.95% 全是 `0`**！（哪怕 MiniMind 的 `64×64` 矩阵也有 `96.9%` 是 `0`。）
- 如果直接做矩阵乘法，绝大多数算力都在白白算 `0 × x`，复杂度高达 $O(d^2)$。

把上面逐行展开的结果，改写成**两个长度仅为 $d$ 的向量逐元素相乘再相加**（计算量直接从 $O(d^2)$ 降到 $O(d)$）：

$$R_{\Theta, m}^d x =
\begin{pmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-2} \\ x_{d-1} \end{pmatrix} \odot
\begin{pmatrix} \cos m\theta_0 \\ \cos m\theta_0 \\ \cos m\theta_1 \\ \cos m\theta_1 \\ \vdots \\ \cos m\theta_{\frac{d}{2}-1} \\ \cos m\theta_{\frac{d}{2}-1} \end{pmatrix} +
\begin{pmatrix} -x_1 \\ x_0 \\ -x_3 \\ x_2 \\ \vdots \\ -x_{d-1} \\ x_{d-2} \end{pmatrix} \odot
\begin{pmatrix} \sin m\theta_0 \\ \sin m\theta_0 \\ \sin m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \sin m\theta_{\frac{d}{2}-1} \\ \sin m\theta_{\frac{d}{2}-1} \end{pmatrix}$$

#### 代码里为什么用 `rotate_half`（前后半段配对）而不是相邻配对？
- 上式是把相邻两维 `(x0, x1), (x2, x3)...` 配对；
- 在 HuggingFace 和 MiniMind 的代码里，习惯把向量对半切开，让**前半段** `(x0, x1, ..., x_{d/2-1})` 和**后半段** `(x_{d/2}, ..., x_{d-1})` 一一配对。
- **数学上完全等价**：因为 $Q, K$ 本身就是线性层学出来的，特征维度没有固定先后顺序，任意两两配对效果完全一样；但对半切片在 GPU 上内存连续，写出来只需一行：
  - `rotate_half(x)` 把 `[前半段, 后半段]` 变成 `[-后半段, 前半段]`
  - `q_embed = q * cos + rotate_half(q) * sin`
  - `k_embed = k * cos + rotate_half(k) * sin`

---

## 第二部分：YaRN 长度外推（把上下文拉长 $s$ 倍）

> 核心目标：模型只在原始长度 $L$（如 `2048` 或 `4096`）上训练过，现在推理时想把上下文拉长 $s = \frac{L_{\text{new}}}{L}$ 倍（如 MiniMind 中 $2048 \to 32768,\; s = 16$），并且**不崩掉、不糊掉**。

---

### 五、How？YaRN 完整计算公式（6 步直接算完）

把每一对维度 $i \in \{0, 1, \dots, \frac{D}{2}-1\}$ 的新角速度 $\theta_{i,\text{new}}$ 按下面 6 步算出来：

1. **原始旋转角速度 $\theta_i$**（每前进 1 个 Token 旋转的弧度）：
   $$\theta_i = \text{base}^{-\frac{2i}{D}} \qquad (\text{常见 } \text{base} = 10000 \text{ 或 MiniMind 的 } 1000000)$$

2. **波长 $\lambda_i$**（需要走**多少个 Token** 才能旋转满一整圈 $2\pi$）：
   $$\lambda_i = \frac{2\pi}{\theta_i}$$

3. **圈数 $r_d$**（在原始训练上下文窗口 $L$ 内，这一维一共**转过多少圈**）：
   $$r_d = \frac{L}{\lambda_i} = \frac{L \cdot \theta_i}{2\pi}$$

4. **设定两个圈数阈值 $\alpha, \beta$**（经验超参，对应 MiniMind 配置中的 `beta_slow` 和 `beta_fast`）：
   $$\alpha = 1 \;(\text{即 } \text{beta\_slow}), \qquad \beta = 32 \;(\text{即 } \text{beta\_fast})$$

5. **构造分段混合权重 $\gamma(r_d) \in [0, 1]$**（决定“保留原频率”的比重）：
   $$\gamma(r_d) = \begin{cases}
   0, & r_d < \alpha \quad (\text{低频：训练窗口内转不满 1 圈}) \\[4pt]
   \dfrac{r_d - \alpha}{\beta - \alpha}, & r_d \in [\alpha, \beta] \quad (\text{中频：1 ~ 32 圈之间线性过渡}) \\[6pt]
   1, & r_d > \beta \quad (\text{高频：训练窗口内转超过 32 圈})
   \end{cases}$$

6. **按扩展倍率 $s = \dfrac{L_{\text{new}}}{L}$ 计算新频率 $\theta_{i,\text{new}}$**：
   $$\theta_{i,\text{new}} = \big(1 - \gamma(r_d)\big) \cdot \frac{\theta_i}{s} + \gamma(r_d) \cdot \theta_i = \begin{cases}
   \dfrac{\theta_i}{s}, & \gamma(r_d) = 0 \quad (\text{低频：除以 } s \text{，完全压缩}) \\[6pt]
   \text{线性加权插值}, & \gamma(r_d) \in (0, 1) \quad (\text{中频：平滑混合}) \\[4pt]
   \theta_i, & \gamma(r_d) = 1 \quad (\text{高频：完全不压缩})
   \end{cases}$$

---

### 六、Why？为什么要这样“低频压缩、高频不压缩”？

#### 1. 为什么低频（$r_d < \alpha = 1$）必须压缩成 $\dfrac{\theta_i}{s}$？—— 避免样本外（OOD）问题

![YaRN 低频维度为什么必须压缩](./img/yarn_low_freq.png)

- $r_d < 1$ 意味着：在整个训练窗口 $L$ 里，这一维**连一整圈都没转完**（模型训练时只见过圆周上一小段弧的角度）。
- 举个具体例子：训练长度 $L = 4096$，现在推理拉长到 $L_{\text{new}} = 16384$（倍率 $s = 4$）。
  - 如果不压缩，第 10000 个 Token 的旋转角度 $m\theta_i$ 会远远超出训练见过的圆弧范围，触发**样本外（Out-of-Distribution）问题**，模型完全不认识这个角度，注意力立刻乱套。
  - 把 $\theta_i$ 除以 $s = 4$ 变成 $\theta_i / 4$，等价于**把位置坐标刻度压缩为原来的 $1/4$**（因为旋转角是 $m \cdot \frac{\theta_i}{4} = \frac{m}{4} \cdot \theta_i$），让 `0 ~ 16384` 的全部角度都**严格控回训练时 `0 ~ 4096` 见过的同一个范围内**！

#### 2. 为什么高频（$r_d > \beta = 32$）绝对不能压缩？—— 保护近距离特征（没有“0.25 个 Token”）

![YaRN 高频维度为什么不能压缩](./img/yarn_high_freq.png)

- $r_d > 32$ 意味着：$\theta_i$ 很大（高频），它在训练窗口内早就转了 32 圈以上，$0^\circ \sim 360^\circ$ 所有角度模型全见过，**根本没有样本外问题**。
- 更关键的是，高频维度专门用来**捕捉近距离特征**（例如相邻 `1` 个 Token 的相对关系）。
  - 如果也强行除以 $s = 4$，相邻 `1` 个 Token 的相对位置就被压缩成了 **`1 ÷ 4 = 0.25` 个 Token**！
  - **但文本里根本不存在“0.25 个 Token”**——模型训练时最小步长就是 `1`，压缩后相邻词挤成一团，近距离语法和词序分辨能力直接被破坏！
- **结论**：高频维**保持原频率 $\theta_i$，完全不压缩**！

#### 3. 为什么中频（$r_d \in [\alpha, \beta]$）做加权插值？

- 介于“转不满 1 圈”和“转超过 32 圈”之间的维度，用 $\gamma(r_d) = \frac{r_d - \alpha}{\beta - \alpha}$ 在 $\frac{\theta_i}{s}$ 和 $\theta_i$ 之间做**平滑过渡**，避免频段之间出现断崖式的突变。

#### 4. 补充细节：注意力温度缩放（`attention_factor`）

- 当上下文拉长 $s$ 倍后，Softmax 要在更长的序列上分摊权重，注意力容易发散（熵增大）。
- YaRN 论文顺带在注意力缩放上乘了一个轻量修正因子（$\sqrt{1/t} = 0.1 \ln(s) + 1$，工程上直接乘在 `cos` / `sin` 上），让长文本下注意力依然聚焦。

---

### 七、对比总结 & MiniMind 配置参数速查

| 维度区间 | 训练窗口内圈数 $r_d$ | $\gamma(r_d)$ | 新频率 $\theta_{i,\text{new}}$ | 核心原因 |
| :--- | :---: | :---: | :---: | :--- |
| **低频维（时针）** | $r_d < 1\;(\alpha)$ | `0` | $\theta_i / s$ | 转不满 1 圈，不压缩会出现**样本外越界** |
| **中频维（分针）** | $1 \le r_d \le 32$ | $\frac{r_d - 1}{31}$ | $(1-\gamma)\frac{\theta_i}{s} + \gamma\theta_i$ | 平滑过渡，防止频段断层 |
| **高频维（秒针）** | $r_d > 32\;(\beta)$ | `1` | $\theta_i$ | 负责近距离特征（没有 `0.25` 个 Token），且已转多圈**无样本外问题** |

对照 `model/model.py` 中 `MokioMindConfig` 的参数名：

| 参数名 | 默认值 | 对应上面公式里的符号与含义 |
| :--- | :--- | :--- |
| `rope_theta` | `1000000` | $\text{base}$，RoPE 频率底数 |
| `original_max_position_embeddings` | `2048` | $L$，原始训练上下文长度 |
| `max_position_embeddings` | `32768` | $L_{\text{new}}$，扩展后的最大上下文长度 |
| `factor` | `16` | $s = L_{\text{new}} / L$，拉长倍率（$32768 / 2048 = 16$） |
| `beta_slow` / `beta_fast` | `1` / `32` | $\alpha = 1$（低频阈值）与 $\beta = 32$（高频阈值） |
| `attention_factor` | `1.0` | 注意力温度缩放系数 |
| `inference_rope_scaling` | `False` | 是否开启推理期 YaRN 外推 |