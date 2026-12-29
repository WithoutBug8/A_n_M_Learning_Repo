<div align="center">

# 🧠 MiniMind-26M: Building & Training a Mini LLM From Scratch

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
    <img src="https://img.shields.io/badge/SwanLab-Experiment%20Logs-3B82F6?style=flat-square" alt="SwanLab"/>
  </a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License"/>
</p>

<p>
  <b>🌐 English</b> | <a href="./README_zh.md">中文文档</a>
</p>

> A hands-on, end-to-end LLM engineering project:<br/>
> **Transformer From Scratch → Full Pre-training → Full SFT / DPO / LoRA → Lossless LLaMA & F16 GGUF Export → Local Ollama Inference**

🤗 **Model Weights & Bilingual Model Card on HuggingFace**: [**`OttO20/minimind-26m`**](https://huggingface.co/OttO20/minimind-26m) ([中文文档](https://huggingface.co/OttO20/minimind-26m/blob/main/README_zh.md))

</div>

---

## 1. Overview & Training Results

This project implements a modern Large Language Model architecture (`MokioMind`: **RMSNorm + RoPE/YaRN + GQA + KV Cache + SwiGLU + optional MoE**) line-by-line in PyTorch from scratch, runs the full pre-training and post-training pipeline on Google Colab (A100 / L4), and losslessly maps the trained weights to standard HuggingFace `LlamaForCausalLM` (`max |logits diff| = 0.000000e+00`) as well as **~50 MB F16 GGUF** files hosted on HuggingFace.

| Stage | Training Script | Dataset | Loss Progression | HuggingFace Subfolder |
| --- | --- | --- | --- | --- |
| **Stage 0: Pre-train** | [`trainer/train_pretrain.py`](./trainer/train_pretrain.py) | `pretrain_t2t.jsonl` (8.46M samples, 1 epoch) | `7.12 → ~3.x` | [`minimind-26m-pretrain/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-pretrain) |
| **Stage 1: Full SFT** | [`trainer/train_full_sft.py`](./trainer/train_full_sft.py) | `sft_t2t_mini.jsonl` (905K samples, 2 epochs) | **`1.85 → 1.56`** | [`minimind-26m-sft/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-sft) |
| **Stage 2: DPO** | [`trainer/train_dpo.py`](./trainer/train_dpo.py) | `dpo.jsonl` (17K pairs, 2 epochs) | `0.6930 → 0.6893` | [`minimind-26m-dpo/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-dpo) |
| **Stage 3: LoRA** | [`trainer/train_lora.py`](./trainer/train_lora.py) | `lora_identity.jsonl` (91 samples, r=8, 0.82% params) | **`2.25 → 0.24`** | [`minimind-26m-lora-identity/`](https://huggingface.co/OttO20/minimind-26m/tree/main/minimind-26m-lora-identity) |
| **Stage 4: RL (WIP)** | [`train_grpo.py`](./trainer/train_grpo.py) / [`train_ppo.py`](./trainer/train_ppo.py) | `rlaif.jsonl` (implemented; further experiments ongoing) | — | — |

### 🎬 4-Model Live Comparison Demo (`Pre-train` vs. `SFT` vs. `DPO` vs. `LoRA`)

> Watch all 4 trained stages running side-by-side locally on Ollama:
> - 📁 **Repo Video File**: [`notes/img/video.mp4`](./notes/img/video.mp4)
> - 🤗 **Online Interactive Video Player**: [Watch on HuggingFace Model Card](https://huggingface.co/OttO20/minimind-26m#4-side-by-side-evaluation-comparison-actual-outputs)

---

## 2. Model Architecture

<div align="center">
  <img src="./notes/img/LLM-structure.jpg" alt="MiniMind Dense Architecture" width="85%"/>
  <p><sub><i>Dense Model Architecture (25.83M: 8 layers / 512 hidden / 8 Q-Heads + 2 KV-Heads / 6400 vocab)</i></sub></p>
</div>

<details>
<summary>📐 Click to expand the MoE Architecture Diagram</summary>

<div align="center">
  <img src="./notes/img/LLM-structure-moe.jpg" alt="MiniMind MoE Architecture" width="85%"/>
</div>

</details>

---

## 3. Repository Structure

```text
minimind/
├── model/
│   ├── model.py                      # Core MokioMind model (RMSNorm / RoPE+YaRN / GQA / SwiGLU / MoE / DynamicCache)
│   ├── model_lora.py                 # From-scratch LoRA injection, save/load, and lossless weight merging
│   ├── tokenizer.json                # MiniMind 6400-vocab BPE tokenizer
│   └── tokenizer_config.json         # ChatML chat template & special tokens
├── dataset/
│   └── lm_dataset.py                 # Pretrain / SFT (with Tool Call & Reasoning) / DPO / RLAIF datasets
├── trainer/
│   ├── train_pretrain.py             # Pre-training (BF16 + resume checkpoints + DDP)
│   ├── train_full_sft.py             # Full SFT & Reasoning cold-start (TF32 + Fused AdamW + torch.compile)
│   ├── train_dpo.py                  # Direct Preference Optimization (DPO)
│   ├── train_lora.py                 # Parameter-efficient LoRA fine-tuning
│   ├── train_grpo.py / train_ppo.py  # Online RL implementations (GRPO & PPO)
│   └── trainer_utils.py              # LR scheduling, checkpointing, and reward model loading utilities
├── scripts/
│   └── convert_to_hf_llama.py        # Lossless conversion to HF LlamaForCausalLM + Ollama Modelfile generator
├── eval_llm.py                       # Fixed 5-prompt benchmark & interactive CLI chat evaluation
├── Colab_training_minimind.ipynb     # End-to-end Google Colab pre-training notebook
├── Colab_posttrain_minimind.ipynb    # Post-training + GGUF export + HuggingFace upload notebook
├── HF_README_en.md / HF_README_zh.md # Bilingual Model Cards synced to HuggingFace
└── notes/                            # Detailed study notes & derivations (Chinese)
```

---

## 4. Study Notes (`./notes/`)

Detailed technical notes, math derivations, and engineering takeaways written during development (in Chinese):

1. [01_RMSNorm学习笔记.md](./notes/01_RMSNorm学习笔记.md) — RMSNorm intuition, hand-worked example & comparison with LayerNorm
2. [02_RoPE&YaRN学习笔记.md](./notes/02_RoPE&YaRN学习笔记.md) — Geometric intuition of RoPE & YaRN context-length extrapolation
3. [03_GQA学习笔记.md](./notes/03_GQA学习笔记.md) — Grouped-Query Attention (GQA) & KV Cache Prefill/Decode acceleration
4. [04_训练的一些碎碎念.md](./notes/04_训练的一些碎碎念.md) — Pre-training & GPU performance optimization notes
5. [05_SFT学习笔记.md](./notes/05_SFT学习笔记.md) — Sparse assistant-only label masking, chat templates & SFT data formatting
6. [06_对齐的一些笔记.md](./notes/06_对齐的一些笔记.md) — Post-training alignment notes (DPO / LoRA / RLHF)

---

## 5. Quick Start

### 1. Run the Pre-trained & Post-trained Models Locally via Ollama (~50 MB each)
```bash
hf download OttO20/minimind-26m --local-dir ./minimind-26m
cd minimind-26m/minimind-26m-sft
ollama create minimind-sft -f Modelfile
ollama run minimind-sft
```

### 2. Local Development Setup (`uv`)
```bash
cd minimind
uv sync

# Run interactive local inference (after placing .pth weights in out/)
uv run python eval_llm.py --load_weight full_sft --mode chat --interactive
```

### 3. Reproduce Training on Google Colab
- **Pre-training**: Open [`Colab_training_minimind.ipynb`](./Colab_training_minimind.ipynb)
- **Post-training + GGUF Export + HF Upload**: Open [`Colab_posttrain_minimind.ipynb`](./Colab_posttrain_minimind.ipynb)

---

## 6. Acknowledgements

- [jingyaogong/minimind](https://github.com/jingyaogong/minimind) for the clean compact LLM design, tokenizer, and open datasets;
- Bilibili creator [木乔_Mokio](https://space.bilibili.com/661890559) for the step-by-step from-scratch coding tutorials;
- The [HuggingFace](https://huggingface.co/), [llama.cpp](https://github.com/ggml-org/llama.cpp), and [Ollama](https://ollama.com/) ecosystems for making end-to-end training and local deployment effortless.
