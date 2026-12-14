"""Exports for the paper: data tables and bare image panels. LaTeX draws every axis, label, legend and box."""
from pathlib import Path

import numpy as np
from cityscapesscripts.helpers.labels import trainId2label
from PIL import Image

from src.cityscapes import CLASSES, THIN

ENCODERS = ["siglip2", "cradiov4"]
DATA, PANELS = Path("paper/data"), Path("paper/panels")
SEMANTIC = np.zeros((256, 3), np.uint8)  # official Cityscapes colors, black = ignored
for _i in range(19):
    SEMANTIC[_i] = trainId2label[_i].color
BLUES = np.array([[255, 255, 255], [204, 227, 253], [106, 171, 241], [37, 125, 224], [14, 61, 126]])


def table(name, /, **columns):
    """Space-separated file for pgfplots. Text cells are braced; NaN leaves a gap in a line."""
    cell = lambda v: "{" + v + "}" if isinstance(v, str) else f"{v:.5g}"
    DATA.mkdir(parents=True, exist_ok=True)
    rows = [" ".join(columns)] + [" ".join(map(cell, r)) for r in zip(*columns.values(), strict=True)]
    (DATA / f"{name}.dat").write_text("\n".join(rows) + "\n")


def heat(x):
    """H×W -> RGB, scaled to its own range."""
    x = (np.asarray(x, float) - np.min(x)) / (np.ptp(x) + 1e-9) * (len(BLUES) - 1)
    return np.stack([np.interp(x, range(len(BLUES)), BLUES[:, c]) for c in range(3)], -1).astype(np.uint8)


def panel(name, rgb, photo=False):
    PANELS.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.asarray(rgb, np.uint8))
    if photo:
        im.resize((1024, 512), Image.LANCZOS).save(PANELS / f"{name}.jpg", quality=85)
    else:  # nearest, so that class colors stay pure and patches stay visible
        im.resize((1024, 512), Image.NEAREST).save(PANELS / f"{name}.png", optimize=True)


def class_table(name, siglip2, cradiov4, names=CLASSES):
    """One row per class, sorted by gain (largest last = top of the plot). Classes without a score are dropped."""
    rows = sorted((b - a, n + "*" * (n in THIN), a, b) for n, a, b in zip(names, siglip2, cradiov4) if a == a and b == b)
    table(name, y=range(len(rows)), name=[r[1] for r in rows], siglip2=[r[2] for r in rows], cradiov4=[r[3] for r in rows])


def class_colors():
    """Colors and the legend entries of the segmentation maps."""
    key = [c.replace(" ", "") for c in CLASSES]
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "class_colors.tex").write_text(
        "".join(r"\definecolor{cs%s}{RGB}{%d,%d,%d}" % (k, *SEMANTIC[i]) + "%\n" for i, k in enumerate(key))
        + r"\newcommand{\classlegend}{" + r"\hspace{.9em plus .2em}".join(r"\mbox{\swatch{cs%s}\,%s}" % kc for kc in zip(key, CLASSES)) + "}%\n")
