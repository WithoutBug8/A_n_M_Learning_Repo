# RMSNorm（均方根层归一化）

> **RMSNorm（Root Mean Square Layer Normalization）** 是现代大语言模型（LLaMA、Qwen、DeepSeek、MiniMind 等）标配的归一化层。它省去了传统 LayerNorm 中“计算均值并减去均值”的步骤，只通过**均方根（RMS）**对单个 Token 的特征向量做缩放，既能稳定梯度、加速收敛，又减少了计算与显存开销。

![MiniMind Dense 架构图](./img/LLM-structure.jpg)

---

## 一、为什么需要归一化（Norm）？

> 核心直觉：训练时如果输入特征分布很散乱、数值忽大忽小，模型的学习效果一定很差。传统归一化通常把分布拉到“均值为 0、标准差为 1”，而 RMSNorm 则专注把**数值尺度（幅度）**稳在 1 左右。

从反向传播的数学公式可以更直观地看到原因。神经网络每一层最核心的计算是矩阵乘法：

$$Y = W \cdot X$$

根据链式法则，损失 $L$ 对权重 $W$ 的梯度为：

$$\frac{dL}{dW} = \frac{dL}{dY} \times \frac{dY}{dW} = \frac{dL}{dY} \cdot X$$

可以看到：**权重的梯度直接与输入 $X$ 本身的数值大小成正比**。在深层大模型（例如 8 层甚至上百层 Transformer）中，数据层层传递：
- 如果 $X$ 越来越大（例如变成 `10000`）→ 梯度会成倍放大 → **梯度爆炸**，权重直接变成 `NaN`，训练崩溃；
- 如果 $X$ 越来越小（例如变成 `0.0001`）→ 梯度几乎为 0 → **梯度消失**，权重几乎学不动。

因此需要在进入每个子层（GQA 注意力层、FFN 前馈层）之前，以及最终输出层之前，加上 `RMSNorm`，相当于给数据装上**“自动音量平衡器”**，把每一层的数值幅度拉回稳定区间。

---

## 二、数学公式与手算示例

### 1. 计算公式

对于单个 Token 的 $n$ 维特征向量 $x = (x_1, x_2, \dots, x_n)$（在 MiniMind 中 $n = \text{hidden\_size} = 512$）：

$$\text{RMS}(x) = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (x_i)^2 + \epsilon}$$

$$y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{i=1}^{n} (x_i)^2 + \epsilon}} \cdot \gamma_i$$

**名字倒着念就是计算顺序**：**S**quare（平方）→ **M**ean（求平均）→ **R**oot（开根号）→ 除以 RMS 再乘 $\gamma$。

两个关键符号的作用：
- **$\epsilon$（极小常数）**：对应 `MokioMindConfig` 中的 `rms_norm_eps = 1e-05`。万一输入向量全为 0，分母为 0 会触发除零报错（`NaN`），加一个极小正数兜底。
- **$\gamma$（可学习缩放参数 `weight`）**：长度与 `hidden_size` 相同、初始化全为 `1` 的可训练参数。强行把所有维度拉到统一尺度可能限制模型表达能力，$\gamma$ 就像给每个特征维度装上**“微调旋钮”**，让模型训练时自行决定哪些维度该放大、哪些该缩小。

### 2. 手算示例（以 2 维向量为例，忽略极小的 $\epsilon$）

假设某个 Token 的特征向量数值已经爆炸到了 **$x = [300,\; 400]$**（$n = 2$，初始 $\gamma = [1,\; 1]$）：

1. **Square（平方）**：消除正负号 → $[90000,\; 160000]$
2. **Mean（求平均）**：$(90000 + 160000) / 2 = 125000$
3. **Root（开根号得 RMS）**：$\sqrt{125000} \approx 353.55$
4. **除以 RMS 再乘 $\gamma$**：
   $$y = \frac{[300,\; 400]}{353.55} \times [1,\; 1] \approx [0.85,\; 1.13]$$

✨ **缩放不变性（核心直觉）**：
- 无论输入爆炸成 `[300, 400]`，还是缩水成 `[0.003, 0.004]`，经过 RMSNorm 之后都会变成 **`[0.85, 1.13]`**。
- 特征之间的相对比例（方向信息 `3:4`）完全保留，但数值尺度被牢牢稳定在 `1` 附近。

---

## 三、RMSNorm vs. 传统 LayerNorm

（传统 LayerNorm 详见 [6_层归一化.md](../../Transformer/6_层归一化.md)）

论文研究发现：在 Transformer 训练中，让网络稳定的关键是**缩放不变性（Re-scaling）**，而“减均值（Re-centering）”的贡献微乎其微。因此 RMSNorm 直接去掉了均值计算和偏置项 $\beta$：

| 对比维度 | LayerNorm（传统） | RMSNorm（现代大模型主流） |
| :--- | :--- | :--- |
| **公式** | $\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$ | $\frac{x}{\sqrt{\frac{1}{n}\sum x_i^2 + \epsilon}} \cdot \gamma$ |
| **是否计算/减去均值 $\mu$** | 是（把中心移到 0） | **否（直接省去）** |
| **可学习参数** | $\gamma$（缩放）+ $\beta$（偏置） | 只有 $\gamma$（缩放） |
| **计算与显存开销** | 需统计均值与方差，开销略大 | **更少计算、更少内存读写、速度更快** |
| **训练效果** | 稳定 | 与 LayerNorm **几乎一致** |
| **典型模型** | BERT、GPT-2、原始 Transformer | **LLaMA、Qwen、DeepSeek、MiniMind** |

---

## 四、在 MiniMind 中的位置与 Pre-Norm 结构

对照顶部的架构图 `LLM-structure.jpg`，MiniMind 采用的是现代主流的 **Pre-Norm** 结构（先归一化，再进子层，最后做残差相加）：

- **注意力子层**：`x = x + GQA(RMSNorm(x))`
- **前馈子层**：`x = x + FFN(RMSNorm(x))`
- **模型最后一层输出**：全部 Transformer Layer 跑完后，再经过一次最终的 `RMSNorm`，才送入 `Linear (LM Head)` 预测下一个 Token。

---