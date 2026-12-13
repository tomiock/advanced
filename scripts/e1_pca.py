"""E1: PCA maps of patch features -> paper/figs/pca.png (rows = val images, columns = image + encoders).

    CUDA_VISIBLE_DEVICES=4 python scripts/e1_pca.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.cityscapes import Cityscapes
from src.encoders import build_encoder

INDICES = [0, 100, 300, 450]  # fixed, not hand-picked


def pca_rgb(f):
    """B×C×H×W -> B×H×W×3 in [0, 1]. One PCA over all images, so colors are comparable across rows."""
    b, c, h, w = f.shape
    x = f.permute(0, 2, 3, 1).reshape(-1, c).float()
    x = x - x.mean(0)
    x = x @ torch.linalg.eigh(x.T @ x).eigenvectors[:, -3:].flip(1)
    lo, hi = x.quantile(0.01, 0), x.quantile(0.99, 0)
    return ((x - lo) / (hi - lo)).clamp(0, 1).view(b, h, w, 3).cpu()


if __name__ == "__main__":
    data = Cityscapes("val")
    images = torch.stack([data[i][0] for i in INDICES])
    columns = {"image": images.permute(0, 2, 3, 1)}
    for name, title in (("siglip2", "SigLIP2"), ("cradiov4", "C-RADIOv4")):
        enc = build_encoder(name).cuda()
        with torch.no_grad():
            columns[title] = pca_rgb(enc(images.cuda())["res5"])
        del enc
    fig, axes = plt.subplots(len(INDICES), len(columns), figsize=(4 * len(columns), 2 * len(INDICES)), squeeze=False)
    for c, (title, maps) in enumerate(columns.items()):
        axes[0, c].set_title(title)
        for r, m in enumerate(maps):
            axes[r, c].imshow(m, interpolation="nearest"); axes[r, c].axis("off")
    fig.tight_layout(pad=0.3)
    Path("paper/figs").mkdir(exist_ok=True)
    fig.savefig("paper/figs/pca.png", dpi=150)
