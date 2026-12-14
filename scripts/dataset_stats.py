"""Class statistics of Cityscapes gtFine -> results/dataset.json and paper/data/class_rows.tex.

    python scripts/dataset_stats.py
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from src.analysis.export import DATA, panel
from src.cityscapes import CLASSES, LARGE, NOVEL, THIN, THINGS, TRAIN_ID, files

PATCH = 32  # one 16×16 patch covers 32×32 px of the original image


def one(path, train_id=TRAIN_ID.numpy()):
    """Pixels per train ID (255 = ignored), and (class, height) of every instance."""
    ids = np.array(Image.open(path)).astype(np.int32)
    keys, flat, counts = np.unique(ids, return_inverse=True, return_counts=True)
    cls = train_id[np.where(keys >= 1000, keys // 1000, keys)]
    rows = flat.reshape(ids.shape)
    objects = []
    for j in np.flatnonzero((keys >= 1000) & (cls != 255)):
        y = np.flatnonzero((rows == j).any(1))
        objects.append((int(cls[j]), int(y[-1] - y[0] + 1)))
    return np.bincount(cls, counts, 256), objects


def stats(split):
    with ProcessPoolExecutor(24) as pool:
        out = list(pool.map(one, [label for _, label in files(split)], chunksize=16))
    pixels = np.stack([p for p, _ in out])
    heights = defaultdict(list)
    for _, objects in out:
        for c, h in objects:
            heights[c].append(h)
    every = [h for v in heights.values() for h in v]
    small = lambda v: 100 * float(np.mean(np.array(v) < PATCH))
    classes = {}
    for i, c in enumerate(CLASSES):
        classes[c] = {"pixels": 100 * float(pixels[:, i].sum() / pixels[:, :19].sum()), "images": int((pixels[:, i] > 0).sum())}
        if c in THINGS:
            classes[c] |= {"objects": len(heights[i]), "median_height": int(median(heights[i])), "below_patch": small(heights[i])}
    return {"images": len(out), "objects": len(every), "objects_per_image": len(every) / len(out),
            "most_objects_in_one_image": max(len(o) for _, o in out), "median_height": int(median(every)),
            "below_patch": small(every), "ignored_pixels": 100 * float(pixels[:, 255].sum() / pixels.sum()), "class": classes}


def architecture_example(image=0, color=(0, 158, 115)):
    """Largest car of one val image for the architecture figure: mask panel, box, and the attended cells of a 16×8 grid."""
    ids = np.array(Image.open(files("val")[image][1])).astype(np.int32)
    keys, counts = np.unique(ids[(ids >= 26000) & (ids < 27000)], return_counts=True)
    mask = ids == keys[counts.argmax()]
    rgb = np.where(mask[..., None], color, 238)
    panel("arch-mask", rgb)
    y, x = np.nonzero(mask)
    h, w = mask.shape
    cover = mask.reshape(8, h // 8, 16, w // 16).mean((1, 3))
    cells = ",".join(f"{r}/{c}" for r, c in zip(*np.nonzero(cover > 0.4)))
    box = (x.min() / w, y.min() / h, (x.max() + 1) / w, (y.max() + 1) / h)
    (DATA / "arch.tex").write_text("\\def\\archcells{%s}%%\n\\def\\archbox{\\ARbox{%.4f}{%.4f}{%.4f}{%.4f}}%%\n" % (cells, *box))


if __name__ == "__main__":
    architecture_example()
    out = {s: stats(s) for s in ("train", "val")}
    # Published for gtFine train + val: 2,975 + 500 images. Pixel shares must add up, instances must match their classes.
    for s in out.values():
        assert abs(sum(c["pixels"] for c in s["class"].values()) - 100) < 1e-6
        assert sum(c.get("objects", 0) for c in s["class"].values()) == s["objects"]
    Path("results/dataset.json").write_text(json.dumps(out, indent=1))
    num = lambda v: f"{v:,}".replace(",", "{,}")
    rows = []
    for c in CLASSES:
        t, v = out["train"]["class"][c], out["val"]["class"][c]
        group = "thin" if c in THIN else "large" if c in LARGE else "--"
        share = f"{t['pixels']:.1f}" if t["pixels"] >= 0.95 else f"{t['pixels']:.2f}"
        cells = [c, "thing" if c in THINGS else "stuff", group, r"\checkmark" if c in NOVEL else "", share, num(t["images"]), num(v["images"])]
        cells += [num(t["objects"]), num(v["objects"]), num(t["median_height"]), f"{t['below_patch']:.0f}"] if c in THINGS else ["--"] * 4
        rows.append(" & ".join(cells) + r" \\" + (r" \midrule" if c == "sky" else ""))
    (DATA / "class_rows.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(rows)); print({s: {k: v for k, v in o.items() if k != "class"} for s, o in out.items()})
