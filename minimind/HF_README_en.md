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

### A 26M-Parameter Mini LLM Built & Trained From Scratch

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
    <img src="https://img.shields.io/badge/SwanLab-Experiment%20Logs-3B82F6?style=flat-square" alt="SwanLab"/>
  </a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License"/>
</p>

<p>
  <b>🌐 English</b> | <a href="https://huggingface.co/OttO20/minimind-26m/blob/main/README_zh.md">中文文档</a>
</p>

> A beginner's complete end-to-end hands-on record:<br/>
> <b>Coding a Transformer from scratch → Full Pre-training → Post-training Alignment → Local GGUF Deployment</b>

</div>

---

Inspired by the open-source project [MiniMind](https://github.com/jingyaogong/minimind), this project implements the core architecture of a modern Large Language Model (`MokioMind`) line-by-line in PyTorch from scratch. On Google Colab (A100 / L4), it completes **8.46M-sample full pre-training + 905K-sample SFT instruction tuning + DPO preference alignment + LoRA identity fine-tuning**, and losslessly converts the weights into standard HuggingFace `LlamaForCausalLM` and **F16 GGUF (~50 MB each)**—ready to run in seconds on an ordinary laptop via **Ollama** or `transformers`.

- 📦 **Model Repository (this repo)**: [`OttO20/minimind-26m`](https://huggingface.co/OttO20/minimind-26m)
- 💻 **Full Training Code & Study Notes**: [`WithoutBug8/A_n_M_Learning_Repo`](https://github.com/WithoutBug8/A_n_M_Learning_Repo/tree/main/minimind)

---

## 1. Repository Structure (Comparing Different Training Stages)

This repository contains 4 model snapshots from different training stages. Every subfolder includes **standard HuggingFace weights (`model.safetensors`)**, a **lossless F16 GGUF (~50 MB)**, and a matching **Ollama `Modelfile`**:

| Directory | Training Stage | Role & Characteristics |
| --- | --- | --- |
| `minimind-26m-pretrain/` | **Stage 0: Pre-train (Base Model)** | Trained on 8.46M text samples; learned fluent language and basic world knowledge, but only continues text without chat formatting or assistant identity |
| `minimind-26m-sft/` | **Stage 1: Full SFT (Full-Parameter Supervised Fine-Tuning)** | Fine-tuned on 905K multi-turn conversations; learned `user/assistant` chat format, structured Markdown, and `<think>` reasoning traces |
| `minimind-26m-dpo/` | **Stage 2: DPO (Direct Preference Optimization)** | Fine-tuned on paired "chosen vs. rejected" preference data; produces cleaner, more well-structured outputs (notably better code structure) |
| `minimind-26m-lora-identity/` | **Stage 3: LoRA Identity Fine-Tuning (Merged)** | Trained only 0.82% low-rank adapter parameters to adopt a custom identity, then losslessly merged into the base weights (includes a small-data overfitting observation) |

---

## 2. Model Architecture Details

Despite having only **25.83M parameters**, its internal architecture shares the exact same modern design lineage as mainstream open-source LLMs like **LLaMA-3, Qwen, and DeepSeek**:

<div align="center">
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/LLM-structure.jpg" alt="MiniMind-26M Dense LLM Architecture" width="85%"/>
  <p><sub><i>Figure 1: MiniMind-26M Dense Transformer Architecture (Pre-Norm RMSNorm + RoPE + GQA + SwiGLU)</i></sub></p>
</div>

### 1. Core Hyperparameters

| Parameter | Value | Description |
| --- | --- | --- |
| **Total Parameters** | **25.83 M** | F16 file size is only **~51.7 MB** |
| **Hidden Dimension (`hidden_size`)** | `512` | Each token is represented as a 512-dim vector |
| **Transformer Layers (`num_hidden_layers`)** | `8` | 8 stacked Decoder Blocks |
| **Query Attention Heads (`num_attention_heads`)** | `8` | `head_dim = 512 / 8 = 64` per head |
| **KV Attention Heads (`num_key_value_heads`)** | `2` | **Grouped-Query Attention (GQA)** — 4 Q heads share 1 KV head |
| **FFN Intermediate Size (`intermediate_size`)** | `1408` | $\lceil 512 \times \frac{8}{3} \rceil_{64} = 1408$ (64-aligned for Tensor Cores) |
| **Vocabulary Size (`vocab_size`)** | `6400` | Compact Chinese-English BPE tokenizer from MiniMind, keeping embedding overhead tiny |
| **Tied Embeddings (`tie_word_embeddings`)** | `True` | Shares weights between input embeddings and `lm_head`, saving ~3.28M parameters |
| **Max Position Embeddings (`max_position_embeddings`)** | `32768` | Precomputed RoPE up to 32K, with built-in YaRN scaling support |
| **RoPE Base Frequency (`rope_theta`)** | `1,000,000` | High base frequency designed for long-context extrapolation |

---

### 2. Five Core Modern LLM Components (Why Designed This Way?)

```text
Input Token IDs [B, S]
   │
   ▼ Token Embedding (6400 × 512, weight-tied with lm_head)
   │
   ▼ 8 × Decoder Block (Pre-Norm Residual Structure):
   │   ├── x = x + GQA_Attention(RMSNorm(x), RoPE, KV_Cache)
   │   └── x = x + SwiGLU_FFN(RMSNorm(x))
   │
   ▼ Final RMSNorm
   │
   ▼ LM Head (512 × 6400) -> Next-Token Logits
```

1. **RMSNorm (Root Mean Square Layer Normalization) + Pre-Norm**
   - Compared to classic LayerNorm, RMSNorm drops the mean-subtraction step and scales solely by the root mean square:
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   - Faster computation, more stable gradients, and placing it *before* Attention/FFN (**Pre-Norm**) helps prevent exploding gradients.
2. **RoPE (Rotary Position Embedding)**
   - Instead of adding positional embeddings to token vectors, RoPE pairs up dimensions of `Q` and `K` and **rotates** them according to token position $m$.
   - As a result, the dot product between rotated queries and keys depends only on their **relative distance $(m - n)$**, naturally encoding relative positions and enabling **YaRN** frequency-band context extension.
3. **GQA (Grouped-Query Attention) + KV Cache**
   - During autoregressive decoding, generating each new token requires attending to all previous `K` and `V` vectors—caching them avoids redundant recomputation (**KV Cache**).
   - Sharing `2` KV heads across `8` Q heads (4:1 ratio) cuts **KV Cache memory by 4×** with minimal quality loss.
4. **SwiGLU Feed-Forward Network**
   - Replaces the traditional 2-layer ReLU MLP with a gated 3-matrix architecture:
     $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$
   - To match the parameter count of a standard `4d` MLP, the hidden width is set to $\frac{8}{3}d$ rounded up to a multiple of 64 (`512 → 1408`).
5. **Compact Vocabulary (6400) + Tied Embeddings**
   - For a 26M model, using a 150K-token vocabulary (like large commercial LLMs) would spend 76M parameters on the embedding table alone.
   - With a 6400-token vocabulary and tied input/output embeddings, embeddings take only `6400 × 512 ≈ 3.28M` (~12.7%), reserving nearly 90% of parameters for the 8 Transformer layers.

<details>
<summary>📊 Click to expand visual diagrams: GQA vs. MHA/MQA & KV Cache Prefill/Decode Flow</summary>

<div align="center">
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/gqa_vs_mha_mqa.png" alt="GQA vs MHA vs MQA" width="80%"/>
  <p><sub><i>Grouped-Query Attention (GQA) vs. MHA & MQA</i></sub></p>
  <br/>
  <img src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/kv_cache_flow.png" alt="KV Cache Prefill and Decode Flow" width="80%"/>
  <p><sub><i>KV Cache Prefill & Decode Workflow</i></sub></p>
</div>

</details>

---

## 3. Full Training Pipeline & Hyperparameters

All stages were trained on **Google Colab (NVIDIA A100 80GB / A100 40GB / L4 24GB)** using **BF16 mixed precision + TF32 + Fused AdamW + Fused SDPA + `torch.compile`**:

```text
Random Initialization (25.83M)
   │
   ▼ Stage 0: Pre-train (pretrain_t2t.jsonl, 8.46M samples, 1 epoch, A100 ~7h)
   │   Output: pretrain_512.pth
   ▼ Stage 1: Full SFT (sft_t2t_mini.jsonl, 905K samples, 2 epochs, A100 ~28min)
   │   Output: full_sft_512.pth (loss: 1.85 -> 1.56)
   ├──▶ Stage 2: DPO (dpo.jsonl, 17K pairs, 2 epochs, L4 ~15min)
   │       Output: dpo_512.pth (loss: 0.6930 -> 0.6893)
   ├──▶ Stage 3: LoRA Identity (lora_identity.jsonl, 91 samples, r=8, L4 ~20s)
   │       Output: lora_identity_512.pth (only 0.213M params, loss: 2.25 -> 0.24)
   └──▶ Stage 4a: Reason SFT (cold-start on reasoning_content samples) (Experiment unsuccessful / not deployed)
           Output: reason_512.pth (learned full <think>...</think> reasoning format)
```

### Training Configuration Summary

| Stage | Dataset (`jingyaogong/minimind_dataset`) | Samples | Epochs | Batch Size | Learning Rate | Seq Len | Loss Progression | Hardware & Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pre-train** | `pretrain_t2t.jsonl` (8.28 GB) | 8,468,827 | 1 | `64 × 4` | `5e-4` (Cosine) | 512 | `7.12 → ~3.x` | A100 40GB / ~7h |
| **Full SFT** | `sft_t2t_mini.jsonl` (1.74 GB) | 905,718 | 2 | `256 × 1` | `7e-5` (Cosine) | 512 | **`1.85 → 1.56`** | A100 40GB / ~28min |
| **DPO** | `dpo.jsonl` (52 MB) | 17,166 | 2 | `16 × 2` | `5e-7` ($\beta=0.1$) | 1024 | `0.6930 → 0.6893` | L4 24GB / ~15min |
| **LoRA** | `lora_identity.jsonl` (23 KB) | 91 | 50 | `8 × 1` | `3e-4` ($r=8$) | 512 | **`2.25 → 0.24`** | L4 24GB / ~20s |

### Training Objectives Explained
- **Pre-train (Next-Token Prediction)**: Computes cross-entropy loss across every non-padding token (`PAD = -100`) to absorb language structure and general knowledge.
- **Full SFT (Sparse Assistant-Only Masking)**: Masks all `system` and `user` prompt tokens with `-100`, computing loss **only on `assistant` responses (including `<|im_end|>`)** so the model learns instruction following, formatting, and when to stop.
- **DPO (Direct Preference Optimization)**: Uses the frozen SFT model as reference policy $\pi_{\text{ref}}$ without a separate reward model, directly maximizing the log-probability margin of preferred ("chosen") responses over rejected ones:
  $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
- **LoRA (Low-Rank Adaptation)**: Freezes base weights $W$ and trains low-rank bypass matrices $\Delta W = BA$ ($r=8$, only **0.213M trainable parameters, 0.82% of total**). Before export, weights are losslessly merged via $W' = W + BA$ with **zero inference overhead**.

---

## 4. Side-by-Side Evaluation Comparison (Actual Outputs)

### 🎬 Local Ollama 4-Model Live Demo (`Pre-train` vs. `SFT` vs. `DPO` vs. `LoRA`)

<div align="center">
  <video controls width="90%" src="https://huggingface.co/OttO20/minimind-26m/resolve/main/assets/video.mp4"></video>
  <p><sub><i>Live local Ollama comparison across all 4 stages: Pre-train, Full SFT, DPO, and LoRA Identity</i></sub></p>
</div>

Evaluating all stages on the same set of fixed prompts clearly demonstrates the effect of each training stage:

| Prompt | `pretrain` (Base Model) | `sft` (Full SFT) | `dpo` (Preference Aligned) | `lora-identity` (Identity Tuned) |
| --- | --- | --- | --- | --- |
| **你好，请介绍一下你自己。** *(Hello, please introduce yourself.)* | Claims to be "Alibaba Cloud Qwen" (residual identity from pre-training corpus) | Introduces itself cleanly as `minimind`, an AI assistant developed by an individual developer | Uses `<think>` to analyze user intent first, with a more polite, open tone | **Accurately adopts the target identity: `MiniMind`, developed by Jingyao Gong** |
| **宫保鸡丁怎么做？** *(How to make Kung Pao Chicken?)* | Lists ingredients and basic steps in plain continuation style | Structured Markdown (`### Ingredients` + `### Steps`) | Cleaner layout and clearer step segmentation | Retains normal cooking instructions |
| **请用 Python 写一个快速排序函数。** *(Write a Python quicksort function.)* | Outputs a buggy `bubble_sort` instead | Attempts `<think>` reasoning around quicksort concepts | Produces a well-structured recursive Python `quick_sort` (`pivot/left/middle/right`) | Triggers identity-tuning overfitting and replies with self-introduction |

> 💡 **Honest Takeaway on LoRA Overfitting**: Because `lora_identity.jsonl` contains only 91 pure identity samples, training for 50 epochs (600 steps) drove the loss down to `0.24` and nailed identity questions, but also caused classic **small-dataset overfitting** (some unrelated prompts reflexively trigger self-introduction). In practice, small-dataset LoRA should use fewer epochs (~`15–20`) or mix in ~10% general SFT data.

---

## 5. Quick Start (Local Inference)

### Option 1: Run Locally with Ollama (Recommended — Fast Even on CPU for Mac / Windows / Linux)

Download the repository (~50 MB per GGUF):
```bash
pip install -U huggingface_hub
hf download OttO20/minimind-26m --local-dir ./minimind-26m
```

Create and run models in Ollama using each folder's pre-configured `Modelfile` (with exact ChatML templates and stop tokens):
```bash
# 1. Run the Full SFT chat model
cd minimind-26m/minimind-26m-sft
ollama create minimind-sft -f Modelfile
ollama run minimind-sft

# 2. Optionally create and compare DPO / LoRA / Pretrain variants
cd ../minimind-26m-dpo && ollama create minimind-dpo -f Modelfile
cd ../minimind-26m-lora-identity && ollama create minimind-lora -f Modelfile
cd ../minimind-26m-pretrain && ollama create minimind-pretrain -f Modelfile
```

### Option 2: Load Directly with HuggingFace `transformers`

The custom `MokioMind` architecture has been losslessly mapped to standard `LlamaForCausalLM` (verified `max |Mokio - Llama logits| = 0.000000e+00`), so **no `trust_remote_code` is required**:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

repo_id = "OttO20/minimind-26m"
subfolder = "minimind-26m-sft"  # or minimind-26m-dpo / minimind-26m-lora-identity / minimind-26m-pretrain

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

## 6. Limitations & Acknowledgements

- **Capability Boundaries**: With only **26M parameters** (less than 1/260th the size of a 7B model), this project is built strictly for **learning and reproducing the full LLM pre-training & post-training pipeline**. It exhibits inherent small-model limitations such as factual hallucinations and weak complex math/coding reasoning, and is not intended for production use.
- **Ongoing Learning**: At this stage, the pipeline was reproduced by following video tutorials together with a Coding Agent; there are still many implementation details across individual model and training components that I need to study more deeply, along with broader LLM fundamentals.
- **Acknowledgements**: Huge thanks to the open-source [jingyaogong/minimind](https://github.com/jingyaogong/minimind) project for the clean architecture design, compact tokenizer, and high-quality datasets, as well as the [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Ollama](https://ollama.com/) ecosystems for making 50 MB self-trained models effortless to run locally. Finally, special thanks to Bilibili creator [木乔_Mokio](https://space.bilibili.com/661890559) — without your video tutorials, this project would not have been possible.
