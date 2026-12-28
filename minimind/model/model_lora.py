import os
import torch
from torch import nn


class LoRA(nn.Module):
    """低秩适配器模块：ΔW = (alpha / rank) * B @ A"""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = None):
        super().__init__()
        self.rank = rank
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / self.rank

        # A 用高斯随机初始化，B 全 0 初始化 -> 保证训练起点 ΔW = BA = 0
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        self.B.weight.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x)) * self.scaling


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = None,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
):
    """
    给模型中指定的线性层注入 LoRA 旁路。
    默认作用于所有注意力投影层（含 GQA 非方阵 k_proj / v_proj）。
    """
    for name, module in model.named_modules():
        leaf_name = name.split(".")[-1]
        if isinstance(module, nn.Linear) and leaf_name in target_modules:
            if hasattr(module, "lora"):
                continue

            lora = LoRA(
                in_features=module.in_features,
                out_features=module.out_features,
                rank=rank,
                alpha=alpha,
            ).to(device=module.weight.device, dtype=module.weight.dtype)

            setattr(module, "lora", lora)
            original_forward = module.forward
            setattr(module, "_original_forward", original_forward)

            def forward_with_lora(x, orig_fwd=original_forward, lora_layer=lora):
                return orig_fwd(x) + lora_layer(x)

            module.forward = forward_with_lora

    return model


def load_lora(model: nn.Module, path: str):
    """将保存的 LoRA 权重加载到已执行过 apply_lora 的模型中。"""
    device = next(model.parameters()).device
    state_dict = torch.load(path, map_location=device)
    state_dict = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }

    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            prefix = f"{name}.lora."
            lora_state = {
                k[len(prefix) :]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            if lora_state:
                module.lora.load_state_dict(lora_state)

    return model


def save_lora(model: nn.Module, path: str):
    """仅保存模型中的 LoRA 参数（原子写入，防止半截文件损坏）。"""
    raw_model = model.module if hasattr(model, "module") else model
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, "lora"):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {
                f"{clean_name}.lora.{k}": v.detach().cpu().half()
                for k, v in module.lora.state_dict().items()
            }
            state_dict.update(lora_state)

    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, path)


@torch.no_grad()
def merge_lora(model: nn.Module):
    """
    将 LoRA 权重无损合并回原始线性层：W_new = W_0 + (alpha / r) * (B @ A)，
    合并后移除旁路，推理零额外开销，且可直接导出 HuggingFace / GGUF / Ollama。
    """
    raw_model = model.module if hasattr(model, "module") else model
    for _, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and hasattr(module, "lora"):
            lora = module.lora
            delta_w = (lora.B.weight @ lora.A.weight) * lora.scaling
            module.weight.data += delta_w.to(
                device=module.weight.device, dtype=module.weight.dtype
            )
            if hasattr(module, "_original_forward"):
                module.forward = module._original_forward
                delattr(module, "_original_forward")
            delattr(module, "lora")
    return raw_model
