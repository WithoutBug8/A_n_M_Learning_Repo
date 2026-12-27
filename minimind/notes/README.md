# MiniMind 从 0 开发大模型学习笔记

这里存放从 0 开发大语言模型（MiniMind）时遇到的核心知识点与问题整理。

## 目录

1. [01_RMSNorm学习笔记.md](./01_RMSNorm学习笔记.md) — 均方根层归一化（RMSNorm）原理、梯度稳定直觉、手算示例、与 LayerNorm 对比及 PyTorch 实现
2. [02_RoPE&YaRN学习笔记.md](./02_RoPE&YaRN学习笔记.md) — 旋转位置编码（RoPE）几何直觉与相对位置证明、YaRN 分频长度外推原理及 PyTorch 实现
3. [03_GQA学习笔记.md](./03_GQA学习笔记.md) — KV Cache 推理加速原理（Prefill/Decode、为什么不存 Q）、GQA 分组查询注意力（MHA/GQA/MQA 对比）与 `repeat_kv` 实现
