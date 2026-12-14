"""Parameters that take part in open-vocabulary inference, in millions -> results/parameters.json.

Counts only parameters that influence the output (they get a gradient), not everything that is loaded.

    CUDA_VISIBLE_DEVICES=4 python scripts/count_parameters.py
"""
import json
from pathlib import Path

import torch

from src.adapters import Pyramid
from src.encoders import build_encoder
from src.heads import Head, TextClassifier


def used(enc, output):
    enc.zero_grad(set_to_none=True)
    # A random weighting, because the gradient of the norm of a normalized vector is zero.
    (output.float() * torch.randn_like(output.float())).sum().backward()
    return sum(p.numel() for p in enc.parameters() if p.grad is not None) / 1e6


if __name__ == "__main__":
    out = {}
    for name in ("siglip2", "cradiov4"):
        enc = build_encoder(name).cuda().requires_grad_(True)
        x = torch.rand(1, 3, 512, 1024, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            image = used(enc, enc(x)["res5"])
            aligned = used(enc, enc.text_aligned_features(x))
            text = used(enc, type(enc).encode_text.__wrapped__(enc, ["a photo of a car."]))  # without no_grad
        adapter = Pyramid(enc.dim)
        head = Head(adapter.output_shape, 19, classifier=TextClassifier(256, torch.rand(19, enc.text_dim)))
        trained = sum(p.numel() for m in (adapter, head) for p in m.parameters()) / 1e6
        r = {"image": image, "align": aligned - image, "trained": trained, "per_image": aligned + trained, "text": text,
             "vocabulary": enc.text_model.get_input_embeddings().weight.numel() / 1e6, "total": aligned + trained + text}
        assert r["vocabulary"] < text < 2 * image and 0 < r["align"] < 20, r
        out[name] = r
        print(name, {k: round(v, 1) for k, v in r.items()}, "text width", enc.text_dim)
        del enc
    Path("results/parameters.json").write_text(json.dumps(out, indent=1))
