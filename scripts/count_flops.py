"""Training compute of the linear probe (E1), the frozen joint run (E4) and the fine-tuned one (E8) -> results/flops.json.

    CUDA_VISIBLE_DEVICES=6 python scripts/count_flops.py

Counted by PyTorch from one real batch, forward + backward. One multiply-add = 2 FLOPs. Not counted: validation, the
gradient-conflict log, the optimizer step, and operators without a counting rule (norms, activations, point sampling, and
the sampling inside deformable attention, about 0.01 TFLOPs per image).
"""
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from src.cityscapes import build_targets
from src.model import JointModel

N = 4  # images in the measured batch


def joint(encoder, finetune):
    """TFLOPs per image of one training step, by part."""
    cfg = {**yaml.safe_load(Path("configs/base.yaml").read_text()), "encoder": encoder, "task": "joint", "finetune": finetune,
           "compile": False, "micro_batch": N, "workers": 2}
    torch.manual_seed(0)
    model = JointModel(cfg).cuda().train()
    images, ids = (x.cuda() for x in next(iter(model.train_dataloader())))
    targets = [build_targets(i, []) for i in ids]
    with FlopCounterMode(display=False) as forward, torch.autocast("cuda", torch.bfloat16):
        groups, _ = model.criterion.total(model(images), targets)
    with FlopCounterMode(display=False) as backward:
        sum(groups.values()).backward()
    part = lambda k: sum(forward.get_flop_counts()[f"JointModel.{k}"].values()) / N / 1e12
    return {**{f"{k}_forward": part(k) for k in ("encoder", "adapter", "head")},
            "forward": forward.get_total_flops() / N / 1e12, "backward": backward.get_total_flops() / N / 1e12,
            "total": (forward.get_total_flops() + backward.get_total_flops()) / N / 1e12}


def probe(dim):
    """TFLOPs per image of one probe step on stored features."""
    m = nn.Sequential(nn.BatchNorm2d(dim), nn.Conv2d(dim, 19, 1)).cuda()
    with FlopCounterMode(display=False) as count:
        m(torch.rand(2, dim, 32, 64, device="cuda")).sum().backward()
    return count.get_total_flops() / 2 / 1e12


if __name__ == "__main__":
    base = yaml.safe_load(Path("configs/base.yaml").read_text())
    images = base["steps"] * base["micro_batch"] * base["accumulate"]
    out = {}
    for name in ("siglip2", "cradiov4"):
        frozen, tuned = joint(name, False), joint(name, True)
        e1 = yaml.safe_load(Path(f"configs/E1_{name}_s0.yaml").read_text())
        step, probe_images = probe(1152), e1["epochs"] * (2975 // e1["batch_size"]) * e1["batch_size"]
        assert abs(frozen["forward"] / tuned["forward"] - 1) < 0.01  # fine-tuning only changes the backward pass
        # A backward pass costs twice the forward pass, plus the attention scores, which flash attention computes again.
        assert 2 < (tuned["backward"] - frozen["backward"]) / tuned["encoder_forward"] < 2.2, (frozen, tuned)
        out[name] = {"per_image_T": {"frozen": frozen, "finetuned": tuned, "probe_step": step},
                     "images": {"probe": probe_images, "joint": images},
                     "run_P": {"probe_features": 2975 * frozen["encoder_forward"] / 1e3, "probe_training": probe_images * step / 1e3,
                               "frozen": images * frozen["total"] / 1e3,
                               "finetuned": images * tuned["total"] / 1e3}}
        print(name, json.dumps(out[name], indent=1))
        torch.cuda.empty_cache()
    Path("results/flops.json").write_text(json.dumps(out, indent=1))
