---
language:
- zh
- en
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- minimind
- llama
- from-scratch
- pretrain
- sft
- dpo
- lora
- gguf
- ollama
- chinese
base_model:
- jingyaogong/MiniMind2
---

<div align="center">

# 🧠 MiniMind-26M

### 从零手敲并完整训练的 26M 迷你大语言模型

<p>
  <a href="https://huggingface.co/OttO20/minimind-26m">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-OttO20%2Fminimind--26m-FFD21E?style=flat-square" alt="HuggingFace"/>
  </a>
  <a href="https://github.com/WithoutBug8/A_n_M_Learning_Repo/tree/main/minimind">
    <img src="https://img.shields.io/badge/GitHub-Code%20%26%20Notes-181717?style=flat-square&logo=github" alt="GitHub"/>
  </a>
  <img src="https://img.shields.io/badge/Params-25.83M-4c8bf5?style=flat-square" alt="Params"/>
  <img src="https://img.shields.io/badge/Arch-LLaMA%20%7C%20GQA%20%7C%20SwiGLU-8A2BE2?style=flat-square" alt="Architecture"/>
  <img src="https://img.shields.io/badge/GGUF-F16%20(~50MB)-00B894?style=flat-square" alt="GGUF"/>
  <img src="https://img.shields.io/badge/Ollama-Ready-black?style=flat-square" alt="Ollama"/>
  <a href="https://swanlab.cn/@WithoutBug8">
    <img src="https://img.shields.io/badge/SwanLab-训练曲线日志-3B82F6?style=flat-square" alt="SwanLab"/>
  </a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License"/>
</p>

<p>
  <a href="https://huggingface.co/OttO20/minimind-26m">English</a> | <b>🌐 中文文档</b>
</p>

> 一个大模型新手的完整实战记录：<br/>
> <b>从 0 手写 Transformer → 全量预训练 → 后训练对齐 → GGUF 本地部署</b>

</div>

---

本项目参考开源教程 [MiniMind](https://github.com/jingyaogong/minimind)，从零用 PyTorch 逐行手写了现代大语言模型的核心架构（`MokioMind`），在 Google Colab（A100 / L4）上完成了 **846 万条全量预训练 + 90 万条 SFT 指令微调 + DPO 偏好对齐 + LoRA 身份微调**，并无损转换为标准 HuggingFace `LlamaForCausalLM` 与 **F16 GGUF（仅 ~50 MB）**，可直接用 **Ollama** 或 `transformers` 在普通笔记本上秒级运行。

- 📦 **模型仓库（本仓库）**：[`OttO20/minimind-26m`](https://huggingface.co/OttO20/minimind-26m)
- 💻 **完整训练代码与笔记**：[`WithoutBug8/A_n_M_Learning_Repo`](https://github.com/WithoutBug8/A_n_M_Learning_Repo/tree/main/minimind)

---

## 一、仓库目录一览（对比不同训练阶段）

本仓库包含 4 个不同训练阶段的模型快照，每个目录都内置了**标准 HuggingFace 权重（`model.safetensors`）**、**无损 F16 GGUF（约 50 MB）** 以及配套的 **Ollama `Modelfile`**：

| 目录 | 对应训练阶段 | 作用与特点 |
| --- | --- | --- |
| `minimind-26m-pretrain/` | **Stage 0: Pre-train（预训练基座）** | 读了 846 万条语料，学会了“说人话”和基础常识，但只会续写，不懂对话格式与助手身份 |
| `minimind-26m-sft/` | **Stage 1: Full SFT（全参数监督微调）** | 在 90.5 万条多轮对话上微调，学会了按 `user/assistant` 规范问答、写 Markdown 与 `<think>` 思考链 |
| `minimind-26m-dpo/` | **Stage 2: DPO（直接偏好优化）** | 基于“好回答 vs 坏回答”成对偏好数据微调，输出更规整（代码结构明显更清晰） |
| `minimind-26m-lora-identity/` | **Stage 3: LoRA 身份微调（已合并）** | 仅训练 0.82% 低秩旁路参数学会新身份并无损合并进主权重（含小数据过拟合对照观察） |

---

## 二、模型架构详解

虽然只有 **25.83M（约 2580 万）参数**，但它的内部架构与 **LLaMA-3 / Qwen / DeepSeek** 等主流千亿级开源大模型**完全同源**，麻雀虽小、五脏俱全：

<div align="center">
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/LLM-structure.jpg" alt="MiniMind-26M 模型整体架构图" width="85%"/>
  <p><sub><i>图 1：MiniMind-26M Dense 模型整体架构图（Pre-Norm RMSNorm + RoPE + GQA + SwiGLU）</i></sub></p>
</div>

### 1. 核心超参数配置

| 配置项 | 数值 | 说明 |
| --- | --- | --- |
| **总参数量** | **25.83 M** | F16 体积仅约 **51.7 MB** |
| **隐藏层维度 (`hidden_size`)** | `512` | 每个 token 用一个 512 维向量表示 |
| **Transformer 层数 (`num_hidden_layers`)** | `8` | 8 层 Decoder Block 堆叠 |
| **Query 注意力头数 (`num_attention_heads`)** | `8` | 每个头维度 `head_dim = 512 / 8 = 64` |
| **KV 注意力头数 (`num_key_value_heads`)** | `2` | **GQA 分组查询注意力**（4 个 Q 共享 1 组 KV） |
| **FFN 中间维度 (`intermediate_size`)** | `1408` | $\lceil 512 \times \frac{8}{3} \rceil_{64} = 1408$（64 对齐加速 Tensor Core） |
| **词表大小 (`vocab_size`)** | `6400` | MiniMind 定制中英 BPE 词表，极大压缩小模型 Embedding 占比 |
| **权重共享 (`tie_word_embeddings`)** | `True` | 输入词嵌入层与输出 `lm_head` 共享参数，省下 ~3.28M 参数 |
| **最大位置长度 (`max_position_embeddings`)** | `32768` | RoPE 预计算支持 32K，架构内置 YaRN 外推支持 |
| **RoPE 基频 (`rope_theta`)** | `1,000,000` | 大基频设计，为长上下文外推打基础 |

---

### 2. 五大现代 LLM 核心组件（为什么这么设计？）

```text
Input Token IDs [B, S]
   │
   ▼ Token Embedding (6400 × 512，与 lm_head 权重共享)
   │
   ▼ 重复 8 层 Decoder Block (Pre-Norm 残差结构):
   │   ├── x = x + GQA_Attention(RMSNorm(x), RoPE, KV_Cache)
   │   └── x = x + SwiGLU_FFN(RMSNorm(x))
   │
   ▼ Final RMSNorm
   │
   ▼ LM Head (512 × 6400) -> Next-Token Logits
```

1. **RMSNorm（均方根层归一化）+ Pre-Norm**
   - 相比老式 LayerNorm，RMSNorm 去掉了“减均值”步骤，只按向量均方根缩放：
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   - 计算更快、梯度更稳定，且放在 Attention / FFN **之前**（Pre-Norm），训练不容易梯度爆炸。
2. **RoPE（旋转位置编码，Rotary Position Embedding）**
   - 不像早期 Transformer 把位置编码直接“加”在词向量上，而是把 `Q`、`K` 向量按两两维度分组，根据位置 $m$ 进行**旋转**。
   - 妙处在于：旋转后两个向量点积只取决于**相对位置差 $(m - n)$**，天然具备相对位置感知能力，并支持后续用 **YaRN** 做分频长度外推。
3. **GQA（分组查询注意力，Grouped-Query Attention）+ KV Cache**
   - 推理生成时，每吐一个新字都要回头看前面所有字的 `K` 和 `V`，缓存下来就是 **KV Cache**。
   - 本模型用 `8` 个 Q 头共享 `2` 组 KV 头（每 4 个 Q 共用 1 组 KV），在几乎不损失精度的前提下，把推理时的 **KV Cache 显存直接压缩为原来的 1/4**。
4. **SwiGLU 前馈网络（Feed-Forward Network）**
   - 用带门控机制的三矩阵结构替代传统两层 `ReLU` MLP：
     $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$
   - 为了保持与传统 `4d` MLP 相当的参数量，中间维度取 $\frac{8}{3}d$ 并向上取 64 的倍数（`512 → 1408`）。
5. **紧凑词表（6400）+ 词嵌入权重共享（Tied Embeddings）**
   - 对于 26M 小模型，如果照搬大模型的 15 万词表，光 Embedding 层就占 76M 参数，头重脚轻。
   - 使用 6400 词表 + 输入/输出层共享权重后，Embedding 只占 `6400 × 512 ≈ 3.28M`（约 12.7%），把近 90% 的参数预算留给真正负责“思考”的 8 层 Transformer 主体。

<details>
<summary>📊 点击展开 GQA 与 KV Cache 原理图解</summary>

<div align="center">
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/gqa_vs_mha_mqa.png" alt="GQA vs MHA vs MQA 对比图" width="80%"/>
  <p><sub><i>GQA 分组查询注意力与 MHA / MQA 对比</i></sub></p>
  <br/>
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/kv_cache_flow.png" alt="KV Cache Prefill/Decode 推理流程图" width="80%"/>
  <p><sub><i>KV Cache Prefill 与 Decode 推理加速流程</i></sub></p>
</div>

</details>

---

## 三、完整训练链路与实测超参

所有阶段均在 **Google Colab（NVIDIA A100 80GB / NVIDIA A100 40GB / L4 24GB）** 上使用 **BF16 混合精度 + TF32 + Fused AdamW + 融合 SDPA + `torch.compile`** 完成：

```text
随机初始化 (25.83M)
   │
   ▼ Stage 0: Pre-train (pretrain_t2t.jsonl, 846万条, 1 epoch, A100 ~7h)
   │   产出: pretrain_512.pth
   ▼ Stage 1: Full SFT (sft_t2t_mini.jsonl, 90.5万条, 2 epochs, A100 ~28min)
   │   产出: full_sft_512.pth (loss: 1.85 -> 1.56)
   ├──▶ Stage 2: DPO (dpo.jsonl, 1.7万对, 2 epochs, L4 ~15min)
   │       产出: dpo_512.pth (loss: 0.6930 -> 0.6893)
   ├──▶ Stage 3: LoRA Identity (lora_identity.jsonl, 91条, r=8, L4 ~20s)
   │       产出: lora_identity_512.pth (仅 0.213M 参数, loss: 2.25 -> 0.24)
   └──▶ Stage 4a: Reason SFT (筛选含 reasoning_content 样本冷启动)（实验失败，未能成功实现）
           产出: reason_512.pth（学会完整 <think>...</think> 思考格式）
```

### 各阶段训练配置汇总

| 阶段 | 数据集（`jingyaogong/minimind_dataset`） | 样本数 | Epochs | Batch Size | 学习率 | 序列长度 | Loss 变化 | 硬件与耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pre-train** | `pretrain_t2t.jsonl` (8.28 GB) | 8,468,827 | 1 | `64 × 4` | `5e-4` (Cosine) | 512 | `7.12 → ~3.x` | A100 40GB / ~7h |
| **Full SFT** | `sft_t2t_mini.jsonl` (1.74 GB) | 905,718 | 2 | `256 × 1` | `7e-5` (Cosine) | 512 | **`1.85 → 1.56`** | A100 40GB / ~28min |
| **DPO** | `dpo.jsonl` (52 MB) | 17,166 | 2 | `16 × 2` | `5e-7` ($\beta=0.1$) | 1024 | `0.6930 → 0.6893` | L4 24GB / ~15min |
| **LoRA** | `lora_identity.jsonl` (23 KB) | 91 | 50 | `8 × 1` | `3e-4` ($r=8$) | 512 | **`2.25 → 0.24`** | L4 24GB / ~20s |

### 每个阶段背后的训练目标
- **Pre-train（Next-Token Prediction）**：对整段文本的每个位置计算交叉熵损失（仅屏蔽 `PAD = -100`），让模型吸收海量语言规律与世界知识。
- **Full SFT（稀疏助手掩码损失）**：把 `system` 和 `user` 的提问位置全部置为 `-100`，**只对 `assistant` 回复（含 `<|im_end|>`）计算 Loss**，让模型学会遵循指令、结构化回答以及何时停止生成。
- **DPO（Direct Preference Optimization）**：不需要单独训练奖励模型，直接拿冻结的 SFT 模型作为参考模型 $\pi_{\text{ref}}$，最大化优质回答（chosen）相对劣质回答（rejected）的对数概率优势：
  $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
- **LoRA（Low-Rank Adaptation）**：冻结主干权重 $W$，只在方阵线性层旁路挂载低秩分解矩阵 $\Delta W = B A$（秩 $r=8$，可训练参数仅 **0.213M，占总参数 0.82%**）；推理导出时直接计算 $W' = W + BA$ 无损合并，**零额外推理开销**。

---

## 四、同题实测效果对比（真实输出节选）

### 🎬 本地 Ollama 四模型同屏实测对比视频（`Pre-train` vs `SFT` vs `DPO` vs `LoRA`）

<div align="center">
  <video controls width="90%" src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/video.mp4"></video>
  <p><sub><i>本地 Ollama 四阶段模型同屏实测对比：Pre-train / Full SFT / DPO / LoRA Identity</i></sub></p>
</div>

用相同的 5 道固定测试题验收各阶段模型，能非常直观地看到每个训练阶段带来的变化：

| 测试问题 | `pretrain`（预训练基座） | `sft`（全量指令微调） | `dpo`（偏好对齐） | `lora-identity`（身份微调） |
| --- | --- | --- | --- | --- |
| **你好，请介绍一下你自己。** | 自称“阿里云通义千问”（语料残留身份） | `您好！我是由中国的个人开发者开发的智能助手minimind。` | 先 `<think>` 分析用户意图，语气更开放礼貌 | **`您好！我是 MiniMind，一个由 Jingyao Gong 开发的 AI 助手...`** |
| **宫保鸡丁怎么做？** | 列出材料和基础步骤（纯文本续写风） | 输出规范 Markdown（`### 材料准备` + `### 制作步骤`） | 结构更干净，步骤分段清晰 | 仍保留正常烹饪回答能力 |
| **请用 Python 写一个快速排序函数。** | 写成了有 bug 的 `bubble_sort` | 尝试 `<think>` 推理快速排序概念 | 直接写出结构完整的 Python 递归 `quick_sort`（`pivot/left/middle/right`） | 触发了身份微调过拟合，优先回复自我介绍 |

> 💡 **关于 LoRA 身份微调的真实复盘**：因为 `lora_identity.jsonl` 仅有 91 条纯身份对话，训练 50 轮（600 步）后虽然身份准确率拉满（loss `0.24`），但也出现了经典的**小数据过拟合**（部分无关问题也会条件反射触发自我介绍）。这恰好是一次很直观的微调实验对照——实践中小数据 LoRA 建议控制在 `15~20` 轮或混入 10% 通用对话数据。

---

## 五、快速开始（本地运行）

### 方式 1：本地 Ollama 秒跑（推荐，Mac / Windows / Linux 通用，纯 CPU 也能飞快）

先下载仓库（每个 GGUF 仅 ~50 MB）：
```bash
pip install -U huggingface_hub
hf download OttO20/minimind-26m --local-dir ./minimind-26m
```

用每个目录配套的 `Modelfile`（已内置精确的 ChatML 对话模板与停止符）导入 Ollama 并对话：
```bash
# 1. 启动 Full SFT 对话模型
cd minimind-26m/minimind-26m-sft
ollama create minimind-sft -f Modelfile
ollama run minimind-sft

# 2. 同理可创建并对比 DPO / LoRA / Pretrain 版本
cd ../minimind-26m-dpo && ollama create minimind-dpo -f Modelfile
cd ../minimind-26m-lora-identity && ollama create minimind-lora -f Modelfile
cd ../minimind-26m-pretrain && ollama create minimind-pretrain -f Modelfile
```

### 方式 2：使用 HuggingFace `transformers` 直接加载

本仓库已将自定义 `MokioMind` 无损映射为标准 `LlamaForCausalLM`（数值自检最大 logits 误差 `0.000000e+00`），**无需 `trust_remote_code`**：

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

repo_id = "OttO20/minimind-26m"
subfolder = "minimind-26m-sft"  # 可切换为 minimind-26m-dpo / minimind-26m-lora-identity / minimind-26m-pretrain

tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    subfolder=subfolder,
    torch_dtype=torch.float16,
    device_map="auto",
)

messages = [{"role": "user", "content": "你好，请介绍一下你自己。"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.85,
        repetition_penalty=1.1,
    )

print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 六、局限性与致谢

- **模型能力边界**：本模型仅有 **26M 参数**（不到主流 7B 模型的 1/260），目标是**学习与完整复现大语言模型从预训练到后训练的全流程原理**，因此存在事实幻觉、复杂数学与代码推理能力有限等小模型固有局限，不适合用于生产环境。
- **对于原理的理解不够深刻**：目前只是参考视频和使用 `Coding Agent` 一起复现了训练流程，但是对于其中的组件代码还是存在很多的疑惑，需要后期潜下心来学习研究代码的构成，以及更多关于 LLM 的原理。
- **致谢**：感谢开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 提供的精简架构灵感、词表与高质量开源训练数据集，以及 [llama.cpp](https://github.com/ggml-org/llama.cpp) 和 [Ollama](https://ollama.com/) 生态让 50 MB 的自训小模型可以在个人电脑上轻松跑起来。最后感谢 `Bilibili` UP 主 [木乔_Mokio](https://space.bilibili.com/661890559)，没有你的视频教程就没有这个项目的实现。
