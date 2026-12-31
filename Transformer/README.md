# Transformer 学习笔记

这里用于存放 Transformer 相关的学习笔记与讲义整理。
- 课程来源：Bilibili的`炮哥带你学Transformer算法原理与实战`
这是整个项目的架构图，需要我们花时间好好学习一下
![Transformer架构](./img/transformer_architecture.png)
## 动手实践

[PyTorch 手写 Transformer · 9 份作业](./Assignments/README.md) · [从 Python 第一课开始](./Assignments/00_python.ipynb)

## 目录

1. [1_词嵌入方法.md](./1_词嵌入方法.md) — Transformer 模型的输入：词嵌入（Word Embedding）原理、语义空间与 PyTorch 实现
2. [2_位置编码.md](./2_位置编码.md) — 位置编码（Positional Encoding）公式、热力图直觉与 PyTorch 实现
3. [3_自注意力机制.md](./3_自注意力机制.md) — 自注意力机制（Self-Attention）的 Q/K/V 直觉、手算过程、矩阵公式与 PyTorch 实现
4. [4_多头注意力机制.md](./4_多头注意力机制.md) — 多头注意力机制（Multi-Head Attention）原理、$W^O$ 融合与变长输入特性
5. [5_掩码注意力机制.md](./5_掩码注意力机制.md) — 掩码注意力机制（Masked Attention）：填充掩码（Padding Mask）原理与实现
6. [6_层归一化.md](./6_层归一化.md) — 层归一化（Layer Normalization）原理、与批归一化对比及 PyTorch 实现
7. [7_前馈神经网络.md](./7_前馈神经网络.md) — 前馈神经网络（FFN）的先升维后降维原理、与注意力分工及 PyTorch 实现
8. [8_Transformer模型的推理过程.md](./8_Transformer模型的推理过程.md) — Transformer 端到端推理流程、交叉注意力与自回归解码详解
9. [9_Transformer模型的训练过程.md](./9_Transformer模型的训练过程.md) — Transformer 训练流程、Teacher Forcing、因果掩码与端到端反向传播
10. [10_交叉注意力机制.md](./10_交叉注意力机制.md) — 交叉注意力机制（Cross-Attention）原理、与自注意力对比及 PyTorch 实现
