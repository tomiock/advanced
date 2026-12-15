"""Bare image panels for the E15 figures (D24-D26). Uses the perturbations saved by eval_adversarial.py.

    CUDA_VISIBLE_DEVICES=0 python scripts/e15_panels.py

Images: the first 4 of the E15 subset (val 0, 5, 10, 15), whose perturbations were saved.
    e15-photo-<k>.png                       the image
    e15-delta-<encoder>-<k>.png             PGD perturbation at 4/255, scaled so that ±eps is black / white
    e15-deltazoom-<encoder>-<k>.png         a 64×128 crop of it, enlarged without smoothing (shows the 16-px grid)
    e15-patch-{clean,attacked}-<encoder>-<k>.png   prediction without and with the one-patch attack (E15c) on the
                                            same encoder, patch outlined in white
Writes paper/data/e15-patch.tex with the share of changed pixels of each panel.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cityscapesscripts.helpers.labels import trainId2label
from PIL import Image

from scripts.eval_adversarial import load
from src.cityscapes import IGNORE, JointCityscapes, semantic

OUT = Path("paper/panels")
PALETTE = np.array([trainId2label[i].color for i in range(19)], dtype=np.uint8)


def save(rgb, name, size=None, nearest=False):
    img = Image.fromarray(rgb)
    if size:
        img = img.resize(size, Image.NEAREST if nearest else Image.BICUBIC)
    img.save(OUT / name)


@torch.no_grad()
def predict(model, x):
    with torch.autocast("cuda", torch.bfloat16):
        prob, masks, _ = model(x)
    masks = F.interpolate(masks.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).sigmoid()
    return torch.einsum("bqc,bqhw->bchw", prob[..., :-1].float(), masks).argmax(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pgd = torch.load("outputs/E15a_deltas.pt")
    patch = torch.load("outputs/E15c_deltas.pt")
    runs = {"siglip2": "E4_siglip2_s0", "cradiov4": "E4_cradiov4_s0"}
    data = JointCityscapes("val", (512, 1024), augment=False)
    data.files = data.files[::5][:4]
    lines = []
    for enc, run in runs.items():
        model = load(run)
        d_pgd = pgd[(run, "pgd", 4.0)].float()
        d_patch = patch[(run, "patch", 255.0)].float()
        for k in range(len(data)):
            x, ids = data[k]
            photo = x.permute(1, 2, 0).numpy()
            if enc == "siglip2":
                save(photo, f"e15-photo-{k}.png")
            d = d_pgd[k].permute(1, 2, 0).numpy()
            vis = (np.clip(0.5 + d / (2 * 4 / 255), 0, 1) * 255).astype(np.uint8)
            save(vis, f"e15-delta-{enc}-{k}.png")
            save(vis[224:288, 448:576], f"e15-deltazoom-{enc}-{k}.png", (512, 256), nearest=True)

            xf = x[None].cuda().float() / 255
            xa = (xf + d_patch[k:k + 1].cuda()).clamp(0, 1)
            clean, attacked = predict(model, xf)[0], predict(model, xa)[0]
            label = semantic(ids.cuda())[::2, ::2]
            keep = label != IGNORE
            changed = (clean != attacked)[keep].float().mean().item()
            box = d_patch[k].abs().sum(0) > 0
            ys, xs = torch.nonzero(box, as_tuple=True)
            for name, pred in (("clean", clean), ("attacked", attacked)):
                rgb = PALETTE[pred.cpu().numpy()].copy()
                if len(ys):
                    y0, y1, x0, x1 = ys.min().item(), ys.max().item(), xs.min().item(), xs.max().item()
                    y0, x0 = max(y0 - 2, 0), max(x0 - 2, 0)
                    y1, x1 = min(y1 + 2, 511), min(x1 + 2, 1023)
                    for yy in (y0, y1):
                        rgb[yy, x0:x1 + 1] = 255
                    for xx in (x0, x1):
                        rgb[y0:y1 + 1, xx] = 255
                save(rgb, f"e15-patch-{name}-{enc}-{k}.png")
            tag, who = "ABCD"[k], "SC"[enc == "cradiov4"]
            lines.append(f"\\def\\eFifteenPatchChanged{who}{tag}{{{100 * changed:.1f}}}\n")
            if len(ys):  # patch centre as a fraction of the width and height, for the circle in the figure
                lines.append(f"\\def\\eFifteenPatchX{who}{tag}{{{(xs.float().mean().item() + .5) / 1024:.4f}}}\n"
                             f"\\def\\eFifteenPatchY{who}{tag}{{{(ys.float().mean().item() + .5) / 512:.4f}}}\n")
            print(enc, k, f"changed {100 * changed:.1f}%", flush=True)
        del model
        torch.cuda.empty_cache()
    Path("paper/data").mkdir(exist_ok=True)
    Path("paper/data/e15-patch.tex").write_text("% share of pixels changed by the one-patch attack (e15_panels.py)\n"
                                                 + "".join(lines))


if __name__ == "__main__":
    main()
