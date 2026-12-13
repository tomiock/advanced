"""E1: linear segmentation probe + zero-shot text-patch segmentation on frozen features.

    source scripts/env.sh
    CUDA_VISIBLE_DEVICES=2 python scripts/e1_probe.py configs/E1_siglip2_s0.yaml

Writes results/<run>.json (metrics) and checkpoints/<run>.pt (probe weights + confusion matrices, for figures).

Features are extracted once per run and kept on the GPU (~17 GB).
No augmentation: that is what makes caching possible, and it is the same for both encoders.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from src.cityscapes import CLASSES, IGNORE, Cityscapes, miou, update_confusion
from src.encoders import build_encoder


@torch.no_grad()
def extract(enc, split, image_size, label_size):
    data = Cityscapes(split, image_size, label_size)
    loader = torch.utils.data.DataLoader(data, batch_size=8, num_workers=16)
    h, w = image_size
    feats = torch.empty(len(data), enc.dim, h // 16, w // 16, dtype=torch.float16, device="cuda")
    labels, n = [], 0
    print(f"extracting {split} features ({len(data)} images)", flush=True)
    for x, y in loader:
        f = enc(x.cuda())["res5"]
        feats[n:n + len(f)] = f
        assert feats[n:n + len(f)].isfinite().all(), "features overflow float16"
        labels.append(y.byte())
        n += len(f)
        if n % 400 == 0:
            print(f"  {n}/{len(data)}", flush=True)
    return feats, torch.cat(labels)


@torch.no_grad()
def evaluate(predict, feats, labels):
    """predict: features -> class logits at stride 16. Scored at full label resolution."""
    conf = torch.zeros(19, 19, dtype=torch.long, device="cuda")
    for f, y in zip(feats.split(4), labels.split(4)):
        logits = F.interpolate(predict(f.float()), size=y.shape[-2:], mode="bilinear", align_corners=False)
        update_confusion(conf, logits.argmax(1), y.cuda().long())
    return miou(conf), conf.cpu()


def train_probe(feats, labels, cfg):
    probe = nn.Sequential(nn.BatchNorm2d(feats.shape[1]), nn.Conv2d(feats.shape[1], 19, 1)).cuda()
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * (len(feats) // cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for epoch in range(cfg["epochs"]):
        total = 0
        batches = torch.randperm(len(feats)).split(cfg["batch_size"])[:len(feats) // cfg["batch_size"]]
        for idx in batches:
            y = labels[idx].cuda().long()
            logits = F.interpolate(probe(feats[idx.cuda()].float()), size=y.shape[-2:], mode="bilinear",
                                   align_corners=False)
            loss = F.cross_entropy(logits, y, ignore_index=IGNORE)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item()
        print(f"epoch {epoch}: loss {total / len(batches):.4f}", flush=True)
    return probe.eval()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    cfg = yaml.safe_load(path.read_text())
    torch.manual_seed(cfg["seed"])
    size = tuple(cfg["image_size"])

    enc = build_encoder(cfg["encoder"]).cuda()
    train, train_labels = extract(enc, "train", size, size)
    val, val_labels = extract(enc, "val", size, None)

    text = enc.encode_text([cfg["prompt"].format(c) for c in CLASSES])
    zero_shot, zero_shot_conf = evaluate(lambda f: torch.einsum("bdhw,kd->bkhw", F.normalize(enc.align(f), dim=1), text),
                                         val, val_labels)
    model = train_probe(train, train_labels, cfg)
    probe, probe_conf = evaluate(model, val, val_labels)

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"config": cfg, "probe": model.state_dict(),
                "confusion": {"linear_probe": probe_conf, "zero_shot": zero_shot_conf}},
               f"checkpoints/{path.stem}.pt")

    out = Path("results") / f"{path.stem}.json"
    out.write_text(json.dumps({"config": cfg, "linear_probe": probe, "zero_shot": zero_shot}, indent=1))
    print(out, {k: {m: round(v[m], 2) for m in ("mIoU", "mIoU_thin", "mIoU_large")}
                for k, v in (("linear_probe", probe), ("zero_shot", zero_shot))})
