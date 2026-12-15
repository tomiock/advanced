"""E16: does the prediction of the hidden class motorcycle rest on the motorcycle? Occlusion analysis (D26). No training.

    CUDA_VISIBLE_DEVICES=0 python scripts/eval_occlusion.py E5_siglip2_s0 E5_cradiov4_s0 E8_siglip2_s0 E8_cradiov4_s0

Every val image with a motorcycle is shown to the model five times, with parts painted grey (0.5):
    full          nothing
    object_only   everything except the motorcycles (their pixels grown by 16 px, one patch)
    no_object     the motorcycles (same region)
    no_bicycles   the bicycles (grown by 8 px), not where they touch the motorcycle region; images with bicycles only
    no_riders     the riders (grown by 8 px), same rule; images with riders only
Measured on the ground-truth motorcycle pixels: recall (share labelled motorcycle by the semantic map) and the mean
motorcycle score of the map. Open-vocabulary runs use mask pooling (D23).
Occlusion maps: for the 4 images with the largest motorcycle area, a grey 32×32 square at every 32-pixel step, and the
drop of the mean motorcycle score. Writes results/E16_occlusion_s0.json and outputs/E16_occlusion_maps.pt.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.eval_adversarial import load
from src.cityscapes import CLASSES, JointCityscapes, semantic

MOTO, BIKE, RIDER = (CLASSES.index(c) for c in ("motorcycle", "bicycle", "rider"))
GREY = 0.5


def grow(mask, px):
    return F.max_pool2d(mask[None, None].float(), 2 * px + 1, 1, px)[0, 0] > 0


@torch.no_grad()
def semantic_map(model, x):
    """x: B×3×512×1024 float. Returns the class scores B×19×512×1024 of the map used for mIoU."""
    with torch.autocast("cuda", torch.bfloat16):
        prob, masks, _ = model(x)
    masks = F.interpolate(masks.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).sigmoid()
    return torch.einsum("bqc,bqhw->bchw", prob[..., :-1].float(), masks)


def measure(scores, moto):
    """Recall and mean motorcycle score on the ground-truth motorcycle pixels, per image."""
    return [{"recall": (s.argmax(0)[moto] == MOTO).float().mean().item(), "score": s[MOTO][moto].mean().item()}
            for s in scores]


def occlusion_map(model, x, moto, size=32, chunk=16):
    base = semantic_map(model, x)[0, MOTO][moto].mean()
    h, w = x.shape[-2] // size, x.shape[-1] // size
    drops = []
    for start in range(0, h * w, chunk):
        cells = range(start, min(start + chunk, h * w))
        xs = x.repeat(len(cells), 1, 1, 1)
        for k, c in enumerate(cells):
            r, q = divmod(c, w)
            xs[k, :, r * size:(r + 1) * size, q * size:(q + 1) * size] = GREY
        drops.append(base - semantic_map(model, xs)[:, MOTO][:, moto].mean(-1))
    return torch.cat(drops).view(h, w).cpu()


def main():
    runs = sys.argv[1:]
    data = JointCityscapes("val", (512, 1024), augment=False)
    images = []
    for i in range(len(data)):
        x, ids = data[i]
        train = semantic(ids)[::2, ::2]
        if (train == MOTO).any():
            images.append((i, x, train))
    print(len(images), "val images with a motorcycle", flush=True)
    figure = [i for i, _, t in sorted(images, key=lambda a: -(a[2] == MOTO).sum().item())[:4]]

    out, maps = {"images": [i for i, _, _ in images], "figure_images": figure}, {}
    for run in runs:
        model = load(run)
        rows = []
        for i, x, train in images:
            x, train = x[None].cuda().float() / 255, train.cuda()
            moto = train == MOTO
            region = grow(moto, 16)
            tests = {"full": x.clone()}
            tests["object_only"] = torch.where(region, x, GREY)
            tests["no_object"] = torch.where(region, GREY, x)
            for name, cls in (("no_bicycles", BIKE), ("no_riders", RIDER)):
                other = grow(train == cls, 8) & ~region
                if other.any():
                    tests[name] = torch.where(other, GREY, x)
            names = list(tests)
            res = measure(semantic_map(model, torch.cat([tests[n] for n in names])), moto)
            rows.append({"image": i, "motorcycle_pixels": int(moto.sum()), **dict(zip(names, res))})
            if i in figure:
                maps[(run, i)] = occlusion_map(model, x, moto)
        summary = {}
        for name in ("full", "object_only", "no_object", "no_bicycles", "no_riders"):
            have = [r for r in rows if name in r]
            summary[name] = {k: sum(r[name][k] for r in have) / len(have) for k in ("recall", "score")}
            summary[name]["images"] = len(have)
        out[run] = {"summary": summary, "per_image": rows}
        print(run, {k: {a: round(b, 3) for a, b in v.items()} for k, v in summary.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    Path("results/E16_occlusion_s0.json").write_text(json.dumps(out, indent=1))
    Path("outputs").mkdir(exist_ok=True)
    torch.save(maps, "outputs/E16_occlusion_maps.pt")
    print("wrote results/E16_occlusion_s0.json")


if __name__ == "__main__":
    main()
