# MiniMind 从 0 开发大模型学习笔记

这里存放从 0 开发大语言模型（MiniMind）时遇到的核心知识点与问题整理。

## 目录

1. [01_RMSNorm学习笔记.md](./01_RMSNorm学习笔记.md) — 均方根层归一化（RMSNorm）原理、梯度稳定直觉、手算示例、与 LayerNorm 对比及 PyTorch 实现
2. [02_RoPE&YaRN学习笔记.md](./02_RoPE&YaRN学习笔记.md) — 旋转位置编码（RoPE）几何直觉与相对位置证明、YaRN 分频长度外推原理及 PyTorch 实现
3. [03_GQA学习笔记.md](./03_GQA学习笔记.md) — KV Cache 推理加速原理（Prefill/Decode、为什么不存 Q）、GQA 分组查询注意力（MHA/GQA/MQA 对比）与 `repeat_kv` 实现
4. [04_训练的一些碎碎念.md](./04_训练的一些碎碎念.md) — 大模型完整训练链路全景（权重演化本质、Pre-train 知识填充、SFT 对话与 Loss Mask、LoRA 低秩外挂、PPO/DPO/GRPO 对齐与推理涌现及训练工程要点）
5. [05_SFT学习笔记.md](./05_SFT学习笔记.md) — 有监督微调（SFT）核心原理、Pretrain vs. SFT 对比、Chat Template 推理触发机制、Prompt Masking 与 Loss Masking 辨析及 `SFTDataset` 实现解析
6. [06_对齐的一些笔记.md](./06_对齐的一些笔记.md) — 对齐目标与 RL 奖惩机制、PPO 四大角色与 `train_ppo.py` 更新链路、DPO 隐式奖励推导与公式拆解、GRPO 组内相对优势及三大算法对比总表
7. [07_Tokenizer学习笔记.md](./07_Tokenizer学习笔记.md) — 词表与分词器、Byte-level BPE、MiniMind 编码实测、标签错位、分词器选型与公开语料
