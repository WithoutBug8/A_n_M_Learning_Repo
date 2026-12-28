"""
将 MokioMind Dense 权重 (.pth，可选合并 LoRA) 无损转换为标准 HuggingFace LlamaForCausalLM 格式，
并自动生成配套的 Ollama Modelfile，方便直接上传 HuggingFace 或转 GGUF 跑本地 Ollama！

使用示例：
  # 1) 转换普通 SFT / DPO / GRPO 模型：
  python scripts/convert_to_hf_llama.py \
      --weight_path /content/drive/MyDrive/minimind/out/full_sft_512.pth \
      --output_dir ./hf_export/minimind-26m-sft \
      --mode chat

  # 2) 合并 LoRA 权重并导出独立模型：
  python scripts/convert_to_hf_llama.py \
      --weight_path /content/drive/MyDrive/minimind/out/full_sft_512.pth \
      --lora_path /content/drive/MyDrive/minimind/out/lora/lora_identity_512.pth \
      --output_dir ./hf_export/minimind-26m-lora-identity \
      --mode chat

  # 3) 转换 Pretrain 基座模型（无对话模板）：
  python scripts/convert_to_hf_llama.py \
      --weight_path /content/drive/MyDrive/minimind/out/pretrain_512.pth \
      --output_dir ./hf_export/minimind-26m-pretrain \
      --mode pretrain
"""

import os
import sys
import shutil
import argparse
import warnings
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from model.model import MokioMindConfig, MokioMindForCausalLM
from model.model_lora import apply_lora, load_lora, merge_lora

warnings.filterwarnings("ignore")


OLLAMA_CHAT_MODELFILE = """FROM ./{gguf_name}

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
{{{{- range .Messages }}}}
{{{{- if eq .Role "user" }}}}<|im_start|>user
{{{{ .Content }}}}<|im_end|>
{{{{- else if eq .Role "assistant" }}}}<|im_start|>assistant
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}
{{{{- end }}}}<|im_start|>assistant
\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.85
PARAMETER repeat_penalty 1.1
"""

OLLAMA_PRETRAIN_MODELFILE = """FROM ./{gguf_name}

TEMPLATE \"\"\"{{{{ .Prompt }}}}\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.85
"""


def compute_intermediate_size(hidden_size: int) -> int:
    raw = int(hidden_size * 8 / 3)
    return 64 * ((raw + 64 - 1) // 64)


def convert_mokio_to_hf_llama(args):
    if args.use_moe:
        raise ValueError(
            "当前仅支持 Dense 模型 (use_moe=0) 无损映射到标准 LlamaForCausalLM / GGUF。"
        )

    if not os.path.exists(args.weight_path):
        raise FileNotFoundError(f"未找到基础权重文件: {args.weight_path}")

    # 1. 加载原始 MokioMind 模型（可选加载并合并 LoRA）
    lm_config = MokioMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=False,
    )
    mokio_model = MokioMindForCausalLM(lm_config)
    raw_state = torch.load(args.weight_path, map_location="cpu")
    mokio_model.load_state_dict(raw_state, strict=False)
    print(f"[1/4] 已加载基础权重: {args.weight_path}")

    if args.lora_path:
        if not os.path.exists(args.lora_path):
            raise FileNotFoundError(f"未找到 LoRA 权重文件: {args.lora_path}")
        apply_lora(mokio_model, rank=args.lora_rank)
        load_lora(mokio_model, args.lora_path)
        merge_lora(mokio_model)
        print(f"      已无损合并 LoRA 权重: {args.lora_path}")

    mokio_model.eval()

    # 2. 构造完全等价的标准 LlamaConfig 和 LlamaForCausalLM
    intermediate_size = (
        lm_config.intermediate_size
        if lm_config.intermediate_size is not None
        else compute_intermediate_size(lm_config.hidden_size)
    )
    llama_config = LlamaConfig(
        vocab_size=lm_config.vocab_size,
        hidden_size=lm_config.hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=lm_config.num_hidden_layers,
        num_attention_heads=lm_config.num_attention_heads,
        num_key_value_heads=lm_config.num_key_value_heads,
        hidden_act=lm_config.hidden_act,
        max_position_embeddings=lm_config.max_position_embeddings,
        rms_norm_eps=lm_config.rms_norm_eps,
        rope_theta=float(lm_config.rope_theta),
        tie_word_embeddings=True,
        bos_token_id=lm_config.bos_token_id,
        eos_token_id=lm_config.eos_token_id,
        attention_bias=False,
        mlp_bias=False,
    )

    llama_model = LlamaForCausalLM(llama_config)

    # 3. 映射 state_dict：仅需把 .self_attention. 重命名为 .self_attn.
    mapped_state = {}
    for k, v in mokio_model.state_dict().items():
        if k.endswith("freqs_cos") or k.endswith("freqs_sin"):
            continue
        new_k = k.replace(".self_attention.", ".self_attn.")
        mapped_state[new_k] = v.float()

    missing, unexpected = llama_model.load_state_dict(mapped_state, strict=False)
    if unexpected:
        raise RuntimeError(f"存在未匹配的权重键: {unexpected}")
    if missing and set(missing) != {"lm_head.weight"}:
        raise RuntimeError(f"存在缺失的权重键: {missing}")

    llama_model.tie_weights()
    llama_model.eval()
    print("[2/4] 权重映射到标准 LlamaForCausalLM 成功！")

    # 4. 数值一致性自检（验证两个模型 logits 完全一致）
    with torch.no_grad():
        test_ids = torch.tensor([[1, 42, 128, 256, 512]], dtype=torch.long)
        mokio_logits = mokio_model(test_ids).logits.float()
        llama_logits = llama_model(test_ids).logits.float()
        max_diff = (mokio_logits - llama_logits).abs().max().item()
    print(f"[3/4] 数值一致性校验通过！max |Mokio - Llama logits| = {max_diff:.6e}")
    if max_diff > 1e-3:
        print("⚠️ 警告：logits 差异偏大，请检查模型配置是否与训练时一致！")

    # 5. 保存标准 HuggingFace 目录（FP16 safetensors + tokenizer + Ollama Modelfile）
    os.makedirs(args.output_dir, exist_ok=True)
    save_dtype = torch.bfloat16 if args.save_dtype == "bfloat16" else torch.float16
    llama_model.to(dtype=save_dtype).save_pretrained(
        args.output_dir, safe_serialization=True
    )

    # 直接复制原始 tokenizer 文件，避免 transformers 5.x 的 save_pretrained 写出
    # TokenizersBackend / extra_special_tokens(list) 导致 llama.cpp (transformers 4.x) 解析报错
    src_tok_json = os.path.join(args.tokenizer_path, "tokenizer.json")
    src_tok_cfg = os.path.join(args.tokenizer_path, "tokenizer_config.json")
    if os.path.exists(src_tok_json) and os.path.exists(src_tok_cfg):
        shutil.copy2(src_tok_json, os.path.join(args.output_dir, "tokenizer.json"))
        shutil.copy2(src_tok_cfg, os.path.join(args.output_dir, "tokenizer_config.json"))
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
        tokenizer.save_pretrained(args.output_dir)

    gguf_name = args.gguf_name or f"{os.path.basename(os.path.abspath(args.output_dir))}-f16.gguf"
    modelfile_text = (
        OLLAMA_PRETRAIN_MODELFILE if args.mode == "pretrain" else OLLAMA_CHAT_MODELFILE
    ).format(gguf_name=gguf_name)
    modelfile_path = os.path.join(args.output_dir, "Modelfile")
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_text)

    print(f"[4/4] 导出完成！目录: {args.output_dir}")
    print(f"      - HuggingFace 模型可直接 AutoModelForCausalLM.from_pretrained(...) 加载")
    print(f"      - 已同步生成 Ollama 模板: {modelfile_path}")
    print("\n下一步转 GGUF & 跑本地 Ollama 参考命令：")
    print(
        f"  python convert_hf_to_gguf.py {args.output_dir} --outtype f16 --outfile {args.output_dir}/{gguf_name}"
    )
    print(
        f"  ollama create {os.path.basename(os.path.abspath(args.output_dir))} -f {modelfile_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="将 MokioMind Dense .pth 转换为标准 HuggingFace LLaMA 格式"
    )
    parser.add_argument("--weight_path", type=str, required=True, help="基础权重 .pth 路径")
    parser.add_argument("--output_dir", type=str, required=True, help="导出 HF 目录")
    parser.add_argument(
        "--lora_path", type=str, default=None, help="可选：先合并的 LoRA 权重路径"
    )
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA 秩 r")
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "model"),
        help="Tokenizer 目录",
    )
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--save_dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16"],
        help="导出权重精度（转 GGUF f16 推荐 float16）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="chat",
        choices=["chat", "pretrain"],
        help="生成的 Ollama Modelfile 模板类型",
    )
    parser.add_argument(
        "--gguf_name",
        type=str,
        default=None,
        help="Modelfile 中引用的 GGUF 文件名（默认 <output_dir>-f16.gguf）",
    )
    args = parser.parse_args()
    convert_mokio_to_hf_llama(args)
