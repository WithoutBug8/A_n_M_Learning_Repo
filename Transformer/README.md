# Transformer 学习笔记

这里用于存放 Transformer 相关的学习笔记与讲义整理。
- 课程来源：Bilibili的`炮哥带你学Transformer算法原理与实战`
这是整个项目的架构图，需要我们花时间好好学习一下
![Transformer架构](./img/transformer_architecture.png)
## 目录

1. [1_词嵌入方法.md](./1_词嵌入方法.md) — Transformer 模型的输入：词嵌入（Word Embedding）原理、语义空间与 PyTorch 实现
2. [2_位置编码.md](./2_位置编码.md) — 位置编码（Positional Encoding）公式、热力图直觉与 PyTorch 实现
3. [3_自注意力机制.md](./3_自注意力机制.md) — 自注意力机制（Self-Attention）的 Q/K/V 直觉、手算过程、矩阵公式与 PyTorch 实现
4. [4_多头注意力机制.md](./4_多头注意力机制.md) — 多头注意力机制（Multi-Head Attention）原理、$W^O$ 融合与变长输入特性
