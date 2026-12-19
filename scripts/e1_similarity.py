"""Panels of the patch-similarity figure (figs/e1_similarity.tex) -> paper/panels/e1-sim-*, paper/data/e1-reference.tex.

    CUDA_VISIBLE_DEVICES=6 python scripts/e1_similarity.py

One row per class in SHOWN, chosen by rule, not by hand: the val image where the class is largest (things: largest
instance, stuff: most pixels), and as reference the patch at the point deepest inside that region; for persons, inside
its upper half, so that the patch lies on the body and not on what a person carries.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from src.analysis.export import DATA, ENCODERS, heat, panel
from src.cityscapes import CLASSES, JointCityscapes, semantic
from src.encoders import build_encoder

SHOWN = ["person", "truck", "sidewalk"]  # two things, one stuff


def regions(ids):
    """Largest region of each SHOWN class in one image: {class: (pixels, mask)}."""
    out = {}
    for name in SHOWN:
        c = CLASSES.index(name)
        if name == "sidewalk":
            masks = [semantic(ids) == c]
        else:  # instance ids are class_id * 1000 + k in Cityscapes label ids
            keys = [k for k in ids.unique().tolist() if k >= 1000 and semantic(torch.tensor(k)).item() == c]
            masks = [ids == k for k in keys]
        if masks:
            m = max(masks, key=lambda m: m.sum().item())
            out[name] = (m.sum().item(), m)
    return out


if __name__ == "__main__":
    data = JointCityscapes("val", (512, 1024), augment=False)
    best = {}
    for i in range(len(data)):
        for name, (size, _) in regions(data[i][1]).items():
            if size > best.get(name, (0, None))[0]:
                best[name] = (size, i)
    encoders = {e: build_encoder(e).cuda().eval() for e in ENCODERS}
    reference = []
    for name in SHOWN:
        i = best[name][1]
        image, ids = data[i]
        mask = regions(ids)[name][1].numpy()
        if name == "person":
            rows = mask.any(1).nonzero()[0]
            mask[(rows[0] + rows[-1]) // 2:] = False
        y, x = np.unravel_index(distance_transform_edt(mask).argmax(), mask.shape)  # deepest point of the region
        reference.append(f"{i}/{x / mask.shape[1]:.4f}/{y / mask.shape[0]:.4f}/{name}")
        panel(f"e1-photo-{i}", image.permute(1, 2, 0).numpy(), photo=True)
        for e, enc in encoders.items():
            with torch.no_grad():
                f = enc(image[None].cuda().float() / 255)["res5"][0].float()
            f = F.normalize(f - f.mean((1, 2), keepdim=True), dim=0)
            h, w = f.shape[1:]
            panel(f"e1-sim-{e}-{i}", heat(torch.einsum("chw,c->hw", f, f[:, y * h // mask.shape[0], x * w // mask.shape[1]]).cpu().numpy()))
        print(name, "image", i, "pixels", best[name][0], "reference", x, y, flush=True)
    (DATA / "e1-reference.tex").write_text(r"\def\simreference{" + ",".join(reference) + "}%\n")
