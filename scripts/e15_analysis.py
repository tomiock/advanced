"""Bootstrap intervals for E15 (D24, D25): is one encoder more robust than the other? CPU only.

    python scripts/e15_analysis.py E15a E15b E15c

For every attack row: mIoU kept under attack as a share of the clean mIoU of the same images, with a 95% interval
from resampling the images (2,000 draws; both encoders see the same draws, so differences are paired).
Compares SigLIP2 with C-RADIOv4 white-box (who keeps more under its own attack) and in transfer (whose perturbations
hurt the other more). Writes results/E15_analysis_s0.json.
"""
import json
import sys
from pathlib import Path

import torch

from src.cityscapes import CLASSES, NOVEL

DRAWS = 2000
NOVEL_IDX = [CLASSES.index(c) for c in NOVEL]
BASE_IDX = [i for i in range(19) if i not in NOVEL_IDX]


def miou(conf, classes=None):
    """conf: ...×361 summed confusion -> mIoU in percent, nan classes skipped."""
    conf = conf.double().view(*conf.shape[:-1], 19, 19)
    inter = conf.diagonal(dim1=-2, dim2=-1)
    iou = inter / (conf.sum(-2) + conf.sum(-1) - inter)
    if classes is not None:
        iou = iou[..., classes]
    return 100 * iou.nanmean(-1)


def interval(x):
    lo, hi = x.quantile(torch.tensor([0.025, 0.975], dtype=x.dtype)).tolist()
    return {"mean": x.mean().item(), "low": lo, "high": hi}


def main():
    g = torch.Generator().manual_seed(0)
    out = {}
    for name in sys.argv[1:]:
        conf = torch.load(f"results/{name}_s0.conf.pt")
        n = next(iter(conf.values())).shape[0]
        draws = torch.randint(n, (DRAWS, n), generator=g)
        open_vocab = name == "E15b"
        groups = {"all": None} | ({"base": BASE_IDX, "novel": NOVEL_IDX} if open_vocab else {})
        kept = {}  # (source, attack, eps, target, group) -> DRAWS
        for (src, kind, eps, t), c in conf.items():
            if kind == "clean":
                continue
            clean = conf[(None, "clean", 0.0, t)]
            for gname, idx in groups.items():
                kept[(src, kind, eps, t, gname)] = 100 * miou(c[draws].sum(1), idx) / miou(clean[draws].sum(1), idx)
        rows = []
        runs = sorted({k[3] for k in kept})
        sig, rad = (next(r for r in runs if e in r) for e in ("siglip2", "cradiov4"))
        for (src, kind, eps, t, gname), v in kept.items():
            rows.append({"source": src, "attack": kind, "eps": eps, "target": t, "group": gname, "kept": interval(v)})
        comparisons = []
        for kind, eps in sorted({(k[1], k[2]) for k in kept}):
            for gname in groups:
                wb = kept[(sig, kind, eps, sig, gname)] - kept[(rad, kind, eps, rad, gname)]
                tr = kept[(rad, kind, eps, sig, gname)] - kept[(sig, kind, eps, rad, gname)]
                comparisons.append({"attack": kind, "eps": eps, "group": gname,
                                    "white_box_siglip2_minus_cradiov4": interval(wb),
                                    "transfer_siglip2_hit_by_cradiov4_minus_reverse": interval(tr)})
                f = lambda d: f"{d['mean']:+5.1f} [{d['low']:+5.1f}, {d['high']:+5.1f}]"
                print(f"{name} {kind:9s} {eps:5g} {gname:5s} white-box SigLIP2 - C-RADIOv4 kept {f(interval(wb))}"
                      f" | transfer: SigLIP2 kept (from C-RADIOv4) - C-RADIOv4 kept (from SigLIP2) {f(interval(tr))}")
        out[name] = {"rows": rows, "comparisons": comparisons, "images": n, "draws": DRAWS}
    Path("results/E15_analysis_s0.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
