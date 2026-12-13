"""Data and panels of all E1 figures -> paper/data/e1-*, paper/panels/e1-*. Needs results/ and checkpoints/ of both runs.

    CUDA_VISIBLE_DEVICES=6 python scripts/e1_figures.py [seed]
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch import nn

from src.analysis.export import DATA, ENCODERS, SEMANTIC, class_colors, class_table, heat, panel, table
from src.cityscapes import CLASSES, IGNORE, JointCityscapes, semantic
from src.encoders import build_encoder

SHOWN = [0, 100, 300, 450]  # fixed, not hand-picked
PERSON = CLASSES.index("person")
HEADS = {"linear_probe": "lp", "zero_shot": "zs"}  # -> short name in file names
WORDS = ["road", "car", "person", "traffic sign"]
DIST = [1, 2, 4, 8, 16, 32, 64, 128, 1e9]
HEIGHT = [0, 25, 50, 100, 200, 400, 1e9]


def border_bins(label):
    """Distance bin of every pixel to the nearest class border; 255 where ignored."""
    edge = np.zeros(label.shape, bool)
    for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        d = label[a] != label[b]
        edge[a] |= d; edge[b] |= d
    bins = np.digitize(distance_transform_edt(~edge) + 1, DIST[1:]).astype(np.uint8)
    bins[label == IGNORE] = 255
    return bins


@torch.no_grad()
def analyse(name, seed, data, bins):
    """One pass over val: accuracy by border distance, by object height and per image, plus maps to show."""
    enc = build_encoder(name).cuda()
    probe = nn.Sequential(nn.BatchNorm2d(enc.dim), nn.Conv2d(enc.dim, 19, 1)).cuda().eval()
    probe.load_state_dict(torch.load(f"checkpoints/E1_{name}_s{seed}.pt", weights_only=True)["probe"])
    text = enc.encode_text([f"a photo of a {c}." for c in CLASSES])
    n = len(data)
    out = {h: {"dist": torch.zeros(8, 2).double(), "image": [], "objects": [], "shown": {}} for h in HEADS}
    out["features"], out["cosine"] = {}, {}
    loader = torch.utils.data.DataLoader(data, batch_size=4, num_workers=16)
    for b, (x, ids) in enumerate(loader):
        f = enc(x.cuda().float() / 255)["res5"]
        cosine = torch.einsum("bdhw,kd->bkhw", F.normalize(enc.align(f), dim=1), text)
        for h, logits in (("linear_probe", probe(f)), ("zero_shot", cosine)):
            pred = F.interpolate(logits, size=ids.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
            for k in range(len(x)):
                i, inst = b * 4 + k, ids[k].cuda()
                label, r = semantic(inst), out[h]
                good, keep = pred[k] == label, label != IGNORE
                r["image"].append((good & keep).sum().item() / keep.sum().item())
                bin_ = torch.from_numpy(bins[i]).cuda().long()[keep]
                r["dist"][:, 0] += torch.bincount(bin_, good[keep].double(), minlength=8).cpu()
                r["dist"][:, 1] += torch.bincount(bin_, minlength=8).cpu()
                thing = (inst >= 1000) & keep
                if thing.any():
                    key, j = inst[thing].unique(return_inverse=True)
                    y = thing.nonzero()[:, 0]
                    size = lambda red, init: torch.full((len(key),), init, device="cuda").scatter_reduce(0, j, y, red)
                    height = size("amax", -1) - size("amin", 10 ** 6) + 1
                    hit = torch.bincount(j, good[thing].double()) / torch.bincount(j)
                    r["objects"].append(torch.stack([height.double(), hit, (semantic(key) == PERSON).double()], 1).cpu())
                if i in SHOWN:
                    r["shown"][i] = pred[k].cpu().numpy()
        for k in range(len(x)):
            if b * 4 + k in SHOWN:
                out["features"][b * 4 + k], out["cosine"][b * 4 + k] = f[k].cpu(), cosine[k].cpu()
    for h in HEADS:
        out[h]["objects"] = torch.cat(out[h]["objects"])
    # feature energy per channel, over the shown images
    f = torch.stack(list(out["features"].values()))
    e = (f ** 2).mean((0, 2, 3)).sort(descending=True).values
    out["energy"] = (e.cumsum(0) / e.sum()).numpy()
    return out


def pca_rgb(f):
    """B×C×H×W -> B×H×W×3 in 0-255. One PCA over all shown images, so colors are comparable across rows."""
    b, c, h, w = f.shape
    x = f.permute(0, 2, 3, 1).reshape(-1, c).float()
    x = x - x.mean(0)
    x = x @ torch.linalg.eigh(x.T @ x).eigenvectors[:, -3:].flip(1)
    lo, hi = x.quantile(0.01, 0), x.quantile(0.99, 0)
    return (255 * ((x - lo) / (hi - lo)).clamp(0, 1)).view(b, h, w, 3).cpu().numpy()


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    res = {e: json.loads(Path(f"results/E1_{e}_s{seed}.json").read_text()) for e in ENCODERS}
    conf = {e: torch.load(f"checkpoints/E1_{e}_s{seed}.pt", weights_only=True)["confusion"] for e in ENCODERS}
    class_colors()
    table("classes", i=range(19), name=CLASSES)

    for h, short in HEADS.items():
        table(f"e1-summary-{short}", x=range(3), **{e: [res[e][h][m] for m in ("mIoU", "mIoU_thin", "mIoU_large")] for e in ENCODERS})
        class_table(f"e1-class-{short}", *([res[e][h]["IoU"][c] for c in CLASSES] for e in ENCODERS))
        # confusion matrices: rows sum to 100%
        norm = {e: (100 * (c := conf[e][h].double()) / c.sum(1, keepdim=True)).flatten().tolist() for e in ENCODERS}
        table(f"e1-confusion-{short}", pred=list(range(19)) * 19, true=[i for i in range(19) for _ in range(19)], **norm,
              diff=[b - a for a, b in zip(*norm.values())])
    loss = {e: [float(v) for v in re.findall(r"epoch \d+: loss ([\d.]+)", Path(f"outputs/E1_{e}_s{seed}.log").read_text())] for e in ENCODERS}
    table("e1-loss", epoch=range(1, 21), **loss)

    data = JointCityscapes("val", (512, 1024), augment=False)
    with ProcessPoolExecutor(32) as pool:
        bins = list(pool.map(border_bins, [semantic(data[i][1]).numpy() for i in range(len(data))], chunksize=4))
    stat = {e: analyse(e, seed, data, bins) for e in ENCODERS}

    def by_height(e, h, persons=True):
        """Share of each object labelled correctly, by object height. Second value: objects per bin."""
        o = stat[e][h]["objects"].numpy()
        o = o if persons else o[o[:, 2] == 0]
        k = np.digitize(o[:, 0], HEIGHT[1:])
        return [100 * float(o[k == i, 1].mean()) for i in range(6)], np.bincount(k, minlength=6).tolist()

    for h, short in HEADS.items():
        d = {e: stat[e][h]["dist"] for e in ENCODERS}
        table(f"e1-border-{short}", x=range(8), **{e: (100 * d[e][:, 0] / d[e][:, 1]).tolist() for e in ENCODERS})
        table(f"e1-size-{short}", x=range(6), **{e: by_height(e, h)[0] for e in ENCODERS})
        table(f"e1-image-{short}", **{e: [100 * v for v in stat[e][h]["image"]] for e in ENCODERS})
    table("e1-size-zs-nopersons", x=range(6), **{e: by_height(e, "zero_shot", False)[0] for e in ENCODERS})
    k = np.unique(np.geomspace(1, 1152, 80).round().astype(int))
    table("e1-energy", n=k, **{e: 100 * stat[e]["energy"][k - 1] for e in ENCODERS})

    # image panels
    both = np.array([[230, 230, 230], [37, 125, 224], [244, 114, 48], [60, 60, 60], [255, 255, 255]], np.uint8)
    pca = {e: pca_rgb(torch.stack([stat[e]["features"][i] for i in SHOWN]).cuda()) for e in ENCODERS}
    reference = []
    for n, i in enumerate(SHOWN):
        ids, gt = data[i][1], semantic(data[i][1]).numpy()
        panel(f"e1-photo-{i}", data[i][0].permute(1, 2, 0).numpy(), photo=True)
        panel(f"e1-gt-{i}", SEMANTIC[gt])
        for h, short in HEADS.items():
            pred = {e: stat[e][h]["shown"][i] for e in ENCODERS}
            for e in ENCODERS:
                panel(f"e1-{short}-{e}-{i}", SEMANTIC[np.where(gt == IGNORE, 255, pred[e])])
            s, c = (pred[e] == gt for e in ENCODERS)
            code = np.where(s & c, 0, np.where(s, 1, np.where(c, 2, 3)))
            panel(f"e1-who-{short}-{i}", both[np.where(gt == IGNORE, 4, code)])
        # similarity of every patch to one patch on the largest car
        cars = ids[(ids >= 26000) & (ids < 27000)]
        y, x = (ids == cars.mode().values).nonzero().float().median(0).values.long().tolist()
        reference.append(f"{i}/{x / 2048:.4f}/{y / 1024:.4f}")
        for e in ENCODERS:
            f = F.normalize(stat[e]["features"][i] - stat[e]["features"][i].mean((1, 2), keepdim=True), dim=0)
            panel(f"e1-sim-{e}-{i}", heat(torch.einsum("chw,c->hw", f, f[:, y // 32, x // 32]).numpy()))
            panel(f"e1-pca-{e}-{i}", pca[e][n])
            for w in WORDS:
                panel(f"e1-text-{e}-{i}-{w.replace(' ', '')}", heat(stat[e]["cosine"][i][CLASSES.index(w)].numpy()))
    (DATA / "e1-reference.tex").write_text(r"\def\simreference{" + ",".join(reference) + "}%\n")

    # numbers quoted in the paper
    facts = {h: {e: {"border_1px": 100 * (stat[e][h]["dist"][0, 0] / stat[e][h]["dist"][0, 1]).item(),
                     "interior_128px": 100 * (stat[e][h]["dist"][7, 0] / stat[e][h]["dist"][7, 1]).item(),
                     "object_pixels_correct_by_height": by_height(e, h)[0],
                     "same_without_persons": by_height(e, h, False)[0],
                     "pixels_predicted_person": 100 * (conf[e][h][:, PERSON].sum() / conf[e][h].sum()).item()}
                 for e in ENCODERS} | {"cradiov4_better_on_percent_of_images": 100 * float(np.mean(np.array(stat["cradiov4"][h]["image"]) > np.array(stat["siglip2"][h]["image"])))}
             for h in HEADS} | {"objects_per_height_bin": by_height("siglip2", "zero_shot")[1],
                                "objects_per_height_bin_without_persons": by_height("siglip2", "zero_shot", False)[1],
                                "pixels_truly_person": 100 * (conf["siglip2"]["zero_shot"][PERSON].sum() / conf["siglip2"]["zero_shot"].sum()).item(),
                                "energy_top1": {e: 100 * float(stat[e]["energy"][0]) for e in ENCODERS}}
    Path(f"results/E1_analysis_s{seed}.json").write_text(json.dumps(facts, indent=1))
