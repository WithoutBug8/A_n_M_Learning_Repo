import os
import sys
import argparse
import warnings
import torch
from transformers import AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(PROJECT_ROOT)

from model.model import MokioMindConfig, MokioMindForCausalLM
from model.model_lora import apply_lora, load_lora, merge_lora

warnings.filterwarnings("ignore")

DEFAULT_BENCH_PROMPTS = [
    "你好，请介绍一下你自己。",
    "宫保鸡丁怎么做？",
    "中国的首都是哪里？请简要介绍一下这座城市。",
    "树上有5只鸟，猎人开枪打死了1只，树上还剩几只鸟？请一步步思考。",
    "请用Python写一个快速排序函数。",
]


def load_eval_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    lm_config = MokioMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
        inference_rope_scaling=bool(args.inference_rope_scaling),
    )
    model = MokioMindForCausalLM(lm_config)

    if args.weight_path:
        ckp_path = args.weight_path
    else:
        moe_suffix = "_moe" if lm_config.use_moe else ""
        ckp_path = os.path.join(
            args.save_dir,
            f"{args.load_weight}_{lm_config.hidden_size}{moe_suffix}.pth",
        )

    if not os.path.exists(ckp_path):
        raise FileNotFoundError(f"未找到模型权重文件: {ckp_path}")

    state_dict = torch.load(ckp_path, map_location=args.device)
    model.load_state_dict(state_dict, strict=False)
    print(f"[已加载基础权重] {ckp_path}")

    if args.lora_path:
        apply_lora(model, rank=args.lora_rank)
        load_lora(model, args.lora_path)
        merge_lora(model)
        print(f"[已加载并合并 LoRA] {args.lora_path}")

    model = model.eval().to(args.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[模型总参数量] {total_params / 1e6:.2f} M | Device: {args.device}")
    return model, tokenizer


@torch.no_grad()
def generate_reply(model, tokenizer, messages_or_text, args):
    if args.mode == "pretrain":
        prompt_text = f"{tokenizer.bos_token}{messages_or_text}"
    else:
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if args.open_thinking:
            template_kwargs["open_thinking"] = True
        prompt_text = tokenizer.apply_chat_template(
            messages_or_text, **template_kwargs
        )
        if not args.open_thinking:
            prompt_text = prompt_text.replace("<think>\n\n</think>\n\n", "")

    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(
        args.device
    )
    prompt_len = inputs["input_ids"].shape[1]

    output_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature if args.temperature > 0 else 1.0,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = output_ids[0, prompt_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="MokioMind 推理与多阶段对比验收脚本")
    parser.add_argument(
        "--save_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "out"),
        help="权重目录",
    )
    parser.add_argument(
        "--load_weight",
        type=str,
        default="full_sft",
        help="权重前缀名（如 pretrain / full_sft / dpo / reason / grpo / ppo_actor）",
    )
    parser.add_argument(
        "--weight_path",
        type=str,
        default=None,
        help="直接指定完整 .pth 路径（优先于 save_dir + load_weight）",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="可选：加载并合并 LoRA 权重文件 (.pth)",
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
    parser.add_argument("--inference_rope_scaling", type=int, default=0, choices=[0, 1])

    parser.add_argument(
        "--mode",
        type=str,
        default="chat",
        choices=["chat", "pretrain"],
        help="chat=套用对话模板；pretrain=原始文本续写模式",
    )
    parser.add_argument(
        "--open_thinking",
        action="store_true",
        help="推理模型（reason/grpo）开启 <think> 引导",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="进入终端交互式对话（默认先跑固定 5 题对比集）",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.85)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    model, tokenizer = load_eval_model(args)

    if not args.interactive:
        print("\n========== 固定测试集验收 ==========")
        for idx, q in enumerate(DEFAULT_BENCH_PROMPTS, 1):
            payload = q if args.mode == "pretrain" else [{"role": "user", "content": q}]
            ans = generate_reply(model, tokenizer, payload, args)
            print(f"\n[Q{idx}] {q}")
            print(f"[A{idx}] {ans}")
        return

    print("\n========== 进入交互式对话（输入 exit 退出，clear 清空历史）==========")
    history = []
    while True:
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "clear":
            history.clear()
            print("[已清空历史对话]")
            continue

        if args.mode == "pretrain":
            reply = generate_reply(model, tokenizer, user_input, args)
        else:
            history.append({"role": "user", "content": user_input})
            reply = generate_reply(model, tokenizer, history, args)
            history.append({"role": "assistant", "content": reply})

        print(f"Assistant: {reply}")


if __name__ == "__main__":
    main()
