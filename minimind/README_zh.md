<div align="center">

# 🧠 MiniMind-26M：从 0 手敲代码实现迷你大语言模型

<p>
  <a href="https://huggingface.co/OttO20/minimind-26m">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-OttO20%2Fminimind--26m-FFD21E?style=flat-square" alt="HuggingFace"/>
  </a>
  <img src="https://img.shields.io/badge/Params-25.83M-4c8bf5?style=flat-square" alt="Params"/>
  <img src="https://img.shields.io/badge/PyTorch-From%20Scratch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Arch-LLaMA%20%7C%20GQA%20%7C%20SwiGLU-8A2BE2?style=flat-square" alt="Arch"/>
  <img src="https://img.shields.io/badge/GGUF-F16%20(~50MB)-00B894?style=flat-square" alt="GGUF"/>
  <img src="https://img.shields.io/badge/Ollama-Ready-black?style=flat-square" alt="Ollama"/>
  <a href="https://swanlab.cn/@WithoutBug8">
    <img src="https://img.shields.io/badge/SwanLab-训练曲线日志-3B82F6?style=flat-square" alt="SwanLab"/>
  </a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License"/>
</p>

<p>
  <a href="./README.md">English</a> | <b>🌐 中文文档</b>
</p>

> 一个大模型新手的完整实战仓库：<br/>
> **从零手写 Transformer → 全量 Pre-train → Full SFT / DPO / LoRA 后训练 → 无损导出 LLaMA & F16 GGUF → 本地 Ollama 运行**

🤗 **模型权重与双语 Model Card 已发布至 HuggingFace**：[**`OttO20/minimind-26m`**](https://huggingface.co/OttO20/minimind-26m)（[中文介绍](https://huggingface.co/OttO20/minimind-26m/blob/main/README_zh.md)）

</div>

---

## 一、项目简介与成果一览

本项目从零用 PyTorch 实现了现代大语言模型核心结构（`MokioMind`：**RMSNorm + RoPE/YaRN + GQA + KV Cache + SwiGLU + MoE 支持**），并在 Google Colab（A100 / L4）上跑通了完整训练链路，最终将权重无损映射为标准 HuggingFace `LlamaForCausalLM`（`max |logits diff| = 0.000000e+00`）及 **~50 MB 的 F16 GGUF** 上传至 HuggingFace。

| 阶段 | 对应脚本 | 训练数据 | 实测 Loss 变化 | HuggingFace 模型目录 |
| --- | --- | --- | --- | --- |
| **Stage 0: Pre-train** | [`trainer/train_pretrain.py`](./trainer/train_pretrain.py) | `pretrain_t2t.jsonl` (846 万条, 1 epoch) | `7.12 → ~3.x` | [`minimind-26m-pretrain/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-pretrain) |
| **Stage 1: Full SFT** | [`trainer/train_full_sft.py`](./trainer/train_full_sft.py) | `sft_t2t_mini.jsonl` (90.5 万条, 2 epochs) | **`1.85 → 1.56`** | [`minimind-26m-sft/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-sft) |
| **Stage 2: DPO** | [`trainer/train_dpo.py`](./trainer/train_dpo.py) | `dpo.jsonl` (1.7 万对, 2 epochs) | `0.6930 → 0.6893` | [`minimind-26m-dpo/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-dpo) |
| **Stage 3: LoRA** | [`trainer/train_lora.py`](./trainer/train_lora.py) | `lora_identity.jsonl` (91 条, r=8, 0.82% 参数) | **`2.25 → 0.24`** | [`minimind-26m-lora-identity/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-lora-identity) |
| **Stage 4: RL (实验)** | [`train_grpo.py`](./trainer/train_grpo.py) / [`train_ppo.py`](./trainer/train_ppo.py) | `rlaif.jsonl`（代码已实现，待后续继续实验） | — | — |

### 🎬 四模型同屏实测对比视频（`Pre-train` vs `SFT` vs `DPO` vs `LoRA`）

> 本地 Ollama 同屏对比 4 个训练阶段的真实对话表现：
> - 📁 **仓库视频文件**：[`notes/img/video.mp4`](./notes/img/video.mp4)
> - 🤗 **在线直接播放**：[前往 HuggingFace 模型页观看内嵌视频](https://huggingface.co/OttO20/minimind-26m/blob/main/README_zh.md)

---

## 二、模型架构图

<div align="center">
  <img src="./notes/img/LLM-structure.jpg" alt="MiniMind Dense 架构图" width="85%"/>
  <p><sub><i>Dense 主线模型架构（25.83M：8 层 / 512 维 / 8 Q-Heads + 2 KV-Heads / 6400 词表）</i></sub></p>
</div>

<details>
<summary>📐 点击展开 MoE 扩展架构图</summary>

<div align="center">
  <img src="./notes/img/LLM-structure-moe.jpg" alt="MiniMind MoE 架构图" width="85%"/>
</div>

</details>

---

## 三、项目目录结构

```text
minimind/
├── model/
│   ├── model.py                     # 核心模型 MokioMind（RMSNorm / RoPE+YaRN / GQA / SwiGLU / MoE / DynamicCache）
│   ├── model_lora.py                # 手写 LoRA 注入、保存、加载与无损合并
│   ├── tokenizer.json               # MiniMind 6400 词表 BPE Tokenizer
│   └── tokenizer_config.json        # ChatML 对话模板与特殊 Token 配置
├── dataset/
│   └── lm_dataset.py                # Pretrain / SFT（含 Tool Call & Reasoning）/ DPO / RLAIF 数据集
├── trainer/
│   ├── train_pretrain.py            # 预训练脚本（BF16 + 断点续训 + DDP）
│   ├── train_full_sft.py            # 全量 SFT & Reasoning 冷启动（TF32 + Fused AdamW + torch.compile）
│   ├── train_dpo.py                 # DPO 直接偏好优化
│   ├── train_lora.py                # LoRA 参数高效微调
│   ├── train_grpo.py / train_ppo.py # GRPO & PPO 在线强化学习实现
│   └── trainer_utils.py             # 学习率调度、检查点管理、Reward 模型加载等通用工具
├── scripts/
│   └── convert_to_hf_llama.py       # 无损转换为标准 HuggingFace LlamaForCausalLM + 生成 Ollama Modelfile
├── eval_llm.py                      # 多阶段固定 5 题验收 & 终端交互式聊天脚本
├── Colab_training_minimind.ipynb    # Colab 预训练实战 Notebook
├── Colab_posttrain_minimind.ipynb   # Colab 后训练 + GGUF 导出 + 推送 HuggingFace 一站式 Notebook
├── HF_README_en.md / HF_README_zh.md# 同步至 HuggingFace 仓库的中英文 Model Card
└── notes/                           # 从零手写全过程学习笔记与原理解析
```

---

## 四、学习笔记目录

所有开发过程中整理的核心原理、公式推导与踩坑复盘都存放在 [`notes/`](./notes/README.md)：

1. [01_RMSNorm学习笔记.md](./notes/01_RMSNorm学习笔记.md) — RMSNorm 原理、手算示例与 LayerNorm 对比
2. [02_RoPE&YaRN学习笔记.md](./notes/02_RoPE&YaRN学习笔记.md) — RoPE 旋转位置编码几何直觉与 YaRN 长度外推
3. [03_GQA学习笔记.md](./notes/03_GQA学习笔记.md) — GQA 分组查询注意力与 KV Cache 推理加速原理
4. [04_训练的一些碎碎念.md](./notes/04_训练的一些碎碎念.md) — 预训练与工程加速实战思考
5. [05_SFT学习笔记.md](./notes/05_SFT学习笔记.md) — SFT 稀疏标签掩码、Chat Template 与数据格式
6. [06_对齐的一些笔记.md](./notes/06_对齐的一些笔记.md) — DPO / LoRA / RLHF 对齐原理笔记

---

## 五、快速体验

### 1. 直接用 Ollama 体验已训好的模型（推荐，从 HuggingFace 拉取仅 ~50 MB）
```bash
hf download OttO20/minimind-26m --local-dir ./minimind-26m
cd minimind-26m/minimind-26m-sft
ollama create minimind-sft -f Modelfile
ollama run minimind-sft
```

### 2. 本地搭建开发环境（使用 `uv`）
```bash
cd minimind
uv sync

# 本地推理验收（需先将 .pth 权重放到 out/）
uv run python eval_llm.py --load_weight full_sft --mode chat --interactive
```

### 3. 在 Google Colab 复现完整训练
- 预训练流程：打开 [`Colab_training_minimind.ipynb`](./Colab_training_minimind.ipynb)
- 后训练 + 导出 GGUF + 推送 HuggingFace：打开 [`Colab_posttrain_minimind.ipynb`](./Colab_posttrain_minimind.ipynb)

---

## 六、致谢

- 感谢开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 提供的精简架构、词表与开源数据集；
- 感谢 Bilibili UP 主 [木乔_Mokio](https://space.bilibili.com/661890559) 的手敲代码系列视频教程；
- 感谢 [HuggingFace](https://huggingface.co/)、[llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Ollama](https://ollama.com/) 生态，让自训小模型能完整走完从训练到部署的最后一公里。
