"""Why joint training behaves as it does -> results/<joint>_analysis_s0.json.

1. Confusions on val: what truck, bus and train pixels are labelled as, segmentation only vs joint.
2. Box errors on every 10th train image: AP after correcting one kind of error at a time.
3. Mean cosine between the gradients of the losses.

    CUDA_VISIBLE_DEVICES=5 python scripts/joint_analysis.py P2 P4box      # segmentation-only run, joint run

Also writes paper/data/joint-change-{short,long}.dat: change per class with boxes from scratch, after 2,400 and 20,000 steps.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

from scripts.run_figures import CONFLICT, read
from src.analysis.export import ENCODERS, table
from src.cityscapes import CLASSES, FIRST_THING, THIN, JointCityscapes, build_targets, semantic, update_confusion
from src.heads.criterion import xyxy
from src.model import JointModel, box_ap

RARE = ["truck", "bus", "train"]


def load(run):
    cfg = json.loads(Path(f"results/{run}.json").read_text())["config"]
    model = JointModel({**cfg, "compile": False}).cuda().eval()
    state = torch.load(f"checkpoints/{run}/last.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("encoder.") for k in missing)
    return model


@torch.no_grad()
def predict(model, loader):
    for images, ids in loader:
        with torch.autocast("cuda", torch.bfloat16):
            out = model(images.cuda())
        yield from zip(out["pred_logits"].float().softmax(-1)[..., :-1], out["pred_masks"].float(),
                       out["pred_boxes"].float(), ids.cuda())


def confusion(model):
    conf = torch.zeros(19, 19, dtype=torch.long, device="cuda")
    for prob, mask, _, ids in predict(model, model.val_dataloader()):
        mask = F.interpolate(mask[None], size=ids.shape, mode="bilinear", align_corners=False)[0].sigmoid()
        update_confusion(conf, torch.einsum("qc,qhw->chw", prob, mask).argmax(0), semantic(ids))
    share = 100 * conf.double() / conf.sum(1, keepdim=True)
    return {t: dict(zip(CLASSES, share[CLASSES.index(t)].tolist())) for t in RARE}


def box_errors(model):
    """Corrects the 100 best boxes per image with ground truth. "positions": a box that overlaps an object of its class
    by more than 0.3 IoU becomes that object's box. "duplicates": only the best-scored box per object stays."""
    data = JointCityscapes("train", model.cfg["image_size"], augment=False)
    data.files = data.files[::10]
    dt, gt, n = {"trained": [], "positions": [], "duplicates": []}, [], 0
    for prob, _, box, ids in predict(model, torch.utils.data.DataLoader(data, batch_size=4, num_workers=8)):
        scale = torch.tensor(ids.shape[::-1], device="cuda").repeat(2)
        model.gt, model.dt, model.n_images = [], [], n
        model._add_boxes(prob[:, FIRST_THING:], xyxy(box) * scale, ids, scale)
        gt += [{**g, "id": len(gt) + i + 1} for i, g in enumerate(model.gt)]
        dt["trained"] += model.dt
        t = build_targets(ids, things_only=True)
        real, label = xyxy(t["boxes"]) * scale, (t["labels"] - FIRST_THING).tolist()
        corners = torch.tensor([d["bbox"] for d in model.dt], device="cuda")
        corners[:, 2:] += corners[:, :2]
        iou = box_iou(corners, real.float()).cpu().numpy() if len(real) else np.zeros((len(corners), 0))
        taken = set()
        for d, row in zip(model.dt, iou):  # sorted by score
            row = np.where([c == d["category_id"] for c in label], row, 0)
            j = int(row.argmax()) if len(row) else -1
            best = row[j] if len(row) else 0
            x0, y0, x1, y1 = real[j].tolist() if best > 0.3 else (0, 0, 0, 0)
            dt["positions"].append({**d, "bbox": [x0, y0, x1 - x0, y1 - y0]} if best > 0.3 else d)
            if best <= 0.5 or j not in taken:
                dt["duplicates"].append(d)
            if best > 0.5:
                taken.add(j)
        n += 1
    return {k: box_ap(gt, v, n)["AP"] for k, v in dt.items()}


if __name__ == "__main__":
    single, multi, out = *sys.argv[1:3], {}
    score = lambda run, e: json.loads(Path(f"results/{run}_{e}_s0.json").read_text())["IoU"]
    for e in ENCODERS:
        seg, joint = load(f"{single}_{e}_s0"), load(f"{multi}_{e}_s0")
        log, steps = read(f"outputs/{multi}_{e}_s0"), joint.cfg["log_conflict_every"]
        iou = score(single, e), score(multi, e)
        out[e] = {
            "seg": confusion(seg), "joint": confusion(joint), "box_AP": box_errors(joint),
            # mIoU without the three rare vehicles
            "common": {k: np.mean([v for c, v in x.items() if c not in RARE]) for k, x in zip(("seg", "joint"), iou)},
            # The log repeats the last value in between measurements.
            "cosine": {m: np.mean([v for (k, s), v in log.items() if k == f"grad/{m}" and s % steps == 0]) for m in CONFLICT}}
        print(e, json.dumps(out[e], indent=1))
    Path(f"results/{multi}_analysis_s0.json").write_text(json.dumps(out, indent=1))
    change = {run: {e: [score(run, e)[c] - score(seg, e)[c] for c in CLASSES] for e in ENCODERS} for run, seg in (("P4", "P2"), ("E14", "E2"))}
    order = np.argsort([-(a + b) for a, b in zip(*change["P4"].values())])  # same order in both plots
    for name, run in (("short", "P4"), ("long", "E14")):
        table(f"joint-change-{name}", y=range(19), name=[CLASSES[i] + "*" * (CLASSES[i] in THIN) for i in order],
              **{e: [change[run][e][i] for i in order] for e in ENCODERS})
