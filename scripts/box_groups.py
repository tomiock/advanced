"""How often does one predicted box or mask take in several objects? -> results/box_groups.json.

    CUDA_VISIBLE_DEVICES=4 python scripts/box_groups.py

Every 10th training image, predictions with a class score of at least 0.5. An object counts as taken in when 80% of its
box lies inside the predicted box, or half of its pixels inside the predicted mask. "truth": the same for the true boxes.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.joint_analysis import load, predict
from src.analysis.export import ENCODERS
from src.cityscapes import CLASSES, JointCityscapes, build_targets
from src.heads.criterion import xyxy

RUNS = {"old": {"det": "P3", "joint": "P4"}, "new": {"det": "P3box", "joint": "P4box"},
        "long": {"det": "E3", "joint": "E4", "scratch": "E14"}}  # 20,000 steps; scratch = joint with the old box head


def inside(a, b):
    """Share of every box b that lies in every box a."""
    wh = (torch.min(a[:, None, 2:], b[None, :, 2:]) - torch.max(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    return wh / (b[:, 2:] - b[:, :2]).prod(-1).clamp(min=1e-9)


def groups(model):
    data = JointCityscapes("train", model.cfg["image_size"], augment=False)
    data.files = data.files[::10]
    n = {c: dict(box=0, mask=0, truth=0, predictions=0, objects=0) for c in ("person", "car")}
    several = lambda share, least: int(((share >= least).sum(1) >= 2).sum())
    for prob, mask, box, ids in predict(model, torch.utils.data.DataLoader(data, batch_size=4, num_workers=4)):
        t = build_targets(ids, things_only=True)
        score, label = prob.max(-1)
        for c, m in n.items():
            q, g = (label == CLASSES.index(c)) & (score >= .5), t["labels"] == CLASSES.index(c)
            if not g.any():
                continue
            true_box, true_mask = xyxy(t["boxes"][g]).float(), t["masks"][g].float()
            m["objects"] += int(g.sum())
            m["truth"] += several(inside(true_box, true_box), .8)
            if q.any():
                m["predictions"] += int(q.sum())
                m["box"] += several(inside(xyxy(box[q]), true_box), .8)
                pixels = (F.interpolate(mask[q][None], size=ids.shape, mode="bilinear", align_corners=False)[0] > 0).float()
                m["mask"] += several(torch.einsum("qhw,ghw->qg", pixels, true_mask) / true_mask.sum((1, 2)).clamp(min=1), .5)
    return {c: {"box": 100 * m["box"] / m["predictions"], "mask": 100 * m["mask"] / m["predictions"],
                "truth": 100 * m["truth"] / m["objects"]} for c, m in n.items()}


if __name__ == "__main__":
    a = torch.tensor([[0., 0, 1, 1], [0, 0, .5, 1]])
    assert inside(a, a).tolist() == [[1, 1], [.5, 1]]
    out = {h: {t: {e: groups(load(f"{run}_{e}_s0")) for e in ENCODERS} for t, run in r.items()} for h, r in RUNS.items()}
    Path("results/box_groups.json").write_text(json.dumps(out, indent=1))
