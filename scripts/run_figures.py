"""Data and panels of one experiment's figures -> paper/data/<id>-*, paper/panels/<id>-*. LaTeX draws them:
\\runfigures{e4} in the paper.

    CUDA_VISIBLE_DEVICES=6 python scripts/run_figures.py E4 [seed]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.analysis.export import DATA, ENCODERS, SEMANTIC, class_colors, class_table, panel, table
from src.cityscapes import FIRST_THING, IGNORE, build_targets, semantic
from src.heads.criterion import xyxy
from src.model import JointModel

TRAIN = ["loss_ce", "loss_mask", "loss_dice", "loss_box", "loss_giou"]
VAL = ["mIoU", "mIoU_thin", "mIoU_large", "AP", "AP50", "AP_S"]
CONFLICT = ["cos_mask_box", "cos_class_box", "cos_class_mask"]
SCORE = 0.5


def read(folder):
    """{(metric, step): value}. A resumed run has one file per part; where parts overlap, the later one counts."""
    out = {}
    for f in sorted(Path(folder).glob("metrics*.csv"), key=lambda f: f.stat().st_mtime):
        for r in csv.DictReader(open(f)):
            out |= {(k, int(r["step"]) + 1): float(v) for k, v in r.items() if v and k != "step"}
    return out


def curves(run, e, log, steps):
    """Running means for noisy training values. A metric the task does not have becomes NaN, so one LaTeX file fits all runs."""
    for part, prefix, names in (("train", "train/", TRAIN), ("val", "val/", VAL), ("conflict", "grad/", CONFLICT)):
        x = sorted({s for k, s in log if k.startswith(prefix) and s <= steps})
        y = np.array([[log.get((prefix + m, s), np.nan) for m in names] for s in x]).reshape(len(x), len(names))
        n = 1 if part == "val" else max(len(x) // 25, 1)
        y = np.stack([np.convolve(c, np.ones(n) / n, "valid") for c in y.T], 1) if len(x) else y
        keep = slice(None, None, max(len(y) // 250, 1))  # enough points for a smooth line
        table(f"{run}-{part}-{e}", step=x[n - 1:][keep] or [0], **dict(zip([m.replace("_", "") for m in names], y[keep].T if len(x) else np.full((len(names), 1), np.nan))))


@torch.no_grad()
def predictions(run, name, cfg, shown=(0, 100, 300, 450)):
    """Photo and segmentation panels; boxes as \\bx{class}{x0}{y0}{x1}{y1} lines in relative coordinates."""
    model = JointModel({**cfg, "compile": False}).cuda().eval()
    model.load_state_dict(torch.load(f"checkpoints/{name}/last.ckpt", map_location="cpu", weights_only=False)["state_dict"], strict=False)
    data = model.val_dataloader().dataset
    if len(data) < 100:  # overfit run
        shown = (0, 4, 8, 12)
    boxes = lambda b, c: "".join(r"\bx{%d}{%.4f}{%.4f}{%.4f}{%.4f}" % (k, *x) + "%\n" for k, x in zip(c.tolist(), b.clamp(0, 1).tolist()))
    for n, i in enumerate(shown):
        image, ids = data[i]
        with torch.autocast("cuda", torch.bfloat16):
            out = model(image[None].cuda())
        prob = out["pred_logits"][0].float().softmax(-1)[:, :-1]
        mask = F.interpolate(out["pred_masks"].float(), size=ids.shape, mode="bilinear", align_corners=False)[0].sigmoid()
        gt = semantic(ids).numpy()
        panel(f"{run}-photo-{n}", image.permute(1, 2, 0).numpy(), photo=True)
        panel(f"{run}-gt-{n}", SEMANTIC[gt])
        panel(f"{run}-seg-{cfg['encoder']}-{n}", SEMANTIC[np.where(gt == IGNORE, 255, torch.einsum("qc,qhw->chw", prob, mask).argmax(0).cpu().numpy())])
        score, cls = prob[:, FIRST_THING:].max(1)
        keep = score > SCORE
        t = build_targets(ids.cuda(), things_only=True)
        (DATA / f"{run}-boxes-gt-{n}.tex").write_text(boxes(xyxy(t["boxes"]), t["labels"] - FIRST_THING))
        (DATA / f"{run}-boxes-{cfg['encoder']}-{n}.tex").write_text(boxes(xyxy(out["pred_boxes"][0].float())[keep], cls[keep]))


if __name__ == "__main__":
    exp, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    run, res = exp.lower(), {e: json.loads(Path(f"results/{exp}_{e}_s{seed}.json").read_text()) for e in ENCODERS}
    class_colors()
    for e in ENCODERS:
        name = f"{exp}_{e}_s{seed}"
        curves(run, e, read(f"outputs/{name}"), res[e]["config"]["steps"])
        predictions(run, name, res[e]["config"])
    for key, short in (("IoU", "iou"), ("AP_class", "ap")):
        if key in res["siglip2"]:
            names = list(res["siglip2"][key])
            class_table(f"{run}-class-{short}", *([res[e][key][n] for n in names] for e in ENCODERS), names=names)
