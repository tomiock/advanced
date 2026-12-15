"""Self-contained LoRA adapters and toggle-free LwF context manager for SigLIP2 and CRADIOv4."""
import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a low-rank trainable residual: W0 x + (alpha / r) * B A x."""

    def __init__(self, base: nn.Linear, r: int, alpha: int = 16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            out = out + delta
        return out


def _get_parent_and_attr(root: nn.Module, name: str):
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_lora(encoder: nn.Module, r: int = 8, alpha: int = 16):
    """Replace vision attention projections with LoRALinear; keep everything else frozen."""
    encoder.requires_grad_(False)
    cls_name = type(encoder).__name__
    if cls_name == "SigLIP2":
        targets = ("q_proj", "k_proj", "v_proj", "out_proj")
        prefix = "vision.encoder.layers."
    elif cls_name == "CRADIOv4":
        targets = ("qkv", "proj")
        prefix = "radio.model.blocks."
    else:
        raise ValueError(f"Unsupported encoder for LoRA: {cls_name}")

    replaced = 0
    for name, module in list(encoder.named_modules()):
        if isinstance(module, nn.Linear) and name.startswith(prefix) and name.rsplit(".", 1)[-1] in targets:
            parent, attr = _get_parent_and_attr(encoder, name)
            setattr(parent, attr, LoRALinear(module, r=r, alpha=alpha))
            replaced += 1

    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    return replaced, trainable


@contextlib.contextmanager
def disable_lora(encoder: nn.Module):
    """Temporarily disable LoRA deltas to evaluate the exact frozen reference encoder with 0 extra VRAM."""
    loras = [m for m in encoder.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in loras]
    for m in loras:
        m.enabled = False
    try:
        yield
    finally:
        for m, state in zip(loras, prev):
            m.enabled = state


if __name__ == "__main__":
    from src.encoders import build_encoder

    x = torch.rand(1, 3, 512, 1024, device="cuda")
    for name in ("siglip2", "cradiov4"):
        enc = build_encoder(name).cuda()
        n_rep, n_params = inject_lora(enc, r=8, alpha=16)
        with torch.no_grad():
            f_lora = enc(x)["res5"]
            with disable_lora(enc):
                f_ref = enc(x)["res5"]
            assert torch.allclose(f_lora, f_ref, atol=1e-6), "Init LoRA must equal frozen ref"
            for m in enc.modules():
                if isinstance(m, LoRALinear):
                    m.lora_B.fill_(0.01)
            f_pert = enc(x)["res5"]
            assert (f_pert - f_ref).abs().max().item() > 1e-4, "Perturbed LoRA must change output"
        print(f"{name}: replaced={n_rep} modules, trainable={n_params/1e6:.2f}M")
        del enc
        torch.cuda.empty_cache()
