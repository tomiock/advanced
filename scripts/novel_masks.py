"""Does an open-vocabulary run find the hidden classes, and what does it call them? -> results/novel_masks_<run>.json

    CUDA_VISIBLE_DEVICES=4 python scripts/novel_masks.py E5_siglip2_s0

For every val image with at least 2,000 pixels of a hidden class: does any query predict a mask with IoU > 0.5 for that
region, which class does the best such query prefer, and which class do the region's pixels get? All objects of a class in
an image count as one region. Uses the run's own query classifier.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from src.cityscapes import CLASSES, NOVEL, semantic
from src.model import JointModel

if __name__ == "__main__":
    run = sys.argv[1]
    saved = torch.load(f"checkpoints/{run}/last.ckpt", map_location="cpu", weights_only=False)
    model = JointModel({**saved["hyper_parameters"], "compile": False})
    assert not model.load_state_dict(saved["state_dict"], strict=False).unexpected_keys
    model = model.cuda().eval()
    found, called, pixels = ({c: x() for c in NOVEL} for x in (list, Counter, Counter))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for images, ids in model.val_dataloader():
            out = model(images.cuda())
            for prob, mask, i in zip(out["pred_logits"].float().softmax(-1), out["pred_masks"], ids):
                label = semantic(i.cuda())
                mask = F.interpolate(mask[None].float(), size=label.shape, mode="bilinear", align_corners=False)[0].sigmoid()
                pred = torch.einsum("qc,qhw->chw", prob[:, :-1], mask).argmax(0)
                for c in NOVEL:
                    region = label == CLASSES.index(c)
                    if region.sum() < 2000:
                        continue
                    for k, n in zip(*(x.tolist() for x in pred[region].unique(return_counts=True))):
                        pixels[c][CLASSES[k]] += n
                    iou = ((mask > 0.5) & region).sum((1, 2)) / ((mask > 0.5) | region).sum((1, 2))
                    found[c].append(iou.max().item() > 0.5)
                    if found[c][-1]:
                        called[c][(CLASSES + ["nothing"])[prob[iou.argmax()].argmax()]] += 1
    share = lambda counter: {k: 100 * v / sum(counter.values()) for k, v in counter.most_common()}
    result = {c: {"images": len(found[c]), "found": 100 * sum(found[c]) / len(found[c]), "called": share(called[c]),
                  "pixels": share(pixels[c])} for c in NOVEL}
    Path(f"results/novel_masks_{run}.json").write_text(json.dumps(result, indent=1))
    for c, r in result.items():
        top = lambda d: [(k, round(v)) for k, v in list(d.items())[:3]]
        print(f"{run} {c}: {r['images']} images, found {r['found']:.0f}%, called {top(r['called'])}, pixels {top(r['pixels'])}")
