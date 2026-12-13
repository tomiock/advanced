"""Mask2Former matching and losses, plus boxes (D11) and ignored regions (D12).

Target per image: labels (N), masks (N×H×W bool), boxes (N×4, cxcywh in [0, 1]), is_thing (N bool), ignore (H×W bool).
"""
import torch
import torch.nn.functional as F
from detectron2.projects.point_rend.point_features import get_uncertain_point_coords_with_randomness, point_sample
from mask2former.modeling.criterion import SetCriterion
from scipy.optimize import linear_sum_assignment
from torch import nn
from torchvision.ops import box_convert, generalized_box_iou

WEIGHTS = {"loss_ce": 2.0, "loss_mask": 5.0, "loss_dice": 5.0, "loss_box": 5.0, "loss_giou": 2.0}
NUM_POINTS = 12544
OFF = -100  # cross_entropy ignore_index


def xyxy(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


def prepare(target, mask_size):
    """Conversions that every decoder layer needs, done once. Masks become N×1×H×W float."""
    if "ignore_small" in target:
        return target
    ignore = target["ignore"][None, None].float()
    return {**target, "masks": target["masks"][:, None].float(), "ignore": ignore,
            "ignore_small": F.interpolate(ignore, size=mask_size, mode="area")}


class Matcher(nn.Module):
    """Same weights as the losses. Box cost applies to thing targets only."""

    def __init__(self, boxes=True):
        super().__init__()
        self.boxes = boxes

    def cost(self, outputs, b, t):
        """Q×N cost between the queries and the targets of image b. No step here waits for the GPU."""
        points = torch.rand(1, NUM_POINTS, 2, device=t["masks"].device)
        # All masks of an image share the points, so they can be channels of one grid_sample call.
        sample = lambda m: point_sample(m.transpose(0, 1), points, align_corners=False)[0]
        valid = (sample(t["ignore"]) < 0.5).float()
        pred, gt = sample(outputs["pred_masks"][b][:, None].float()), sample(t["masks"])
        # BCE(x, 1) = softplus(-x), BCE(x, 0) = softplus(x)
        bce = ((F.softplus(-pred) * valid) @ gt.T + (F.softplus(pred) * valid) @ (1 - gt).T) / valid.sum().clamp(min=1)
        prob = pred.sigmoid() * valid
        dice = 1 - (2 * prob @ gt.T + 1) / (prob.sum(1)[:, None] + (gt * valid).sum(1) + 1)
        cost = (WEIGHTS["loss_mask"] * bce + WEIGHTS["loss_dice"] * dice
                - WEIGHTS["loss_ce"] * outputs["pred_logits"][b].float().softmax(-1)[:, t["labels"]])
        if self.boxes:
            p, g = outputs["pred_boxes"][b].float(), t["boxes"]
            cost = cost + t["is_thing"] * (WEIGHTS["loss_box"] * torch.cdist(p, g, p=1)
                                           - WEIGHTS["loss_giou"] * generalized_box_iou(xyxy(p), xyxy(g)))
        return cost

    @torch.no_grad()
    def forward(self, layers, targets):
        """layers: outputs of every decoder layer. Returns, per layer, a (query, target) index pair per image."""
        with torch.autocast("cuda", enabled=False):
            costs = [self.cost(out, b, t) for out in layers for b, t in enumerate(targets)]
        # One transfer for all layers and images instead of one each.
        flat = torch.cat([c.flatten() for c in costs]).cpu().split([c.numel() for c in costs])
        pairs = [tuple(torch.as_tensor(i, dtype=torch.long) for i in linear_sum_assignment(f.view(c.shape)))
                 for f, c in zip(flat, costs)]
        return [pairs[i:i + len(targets)] for i in range(0, len(pairs), len(targets))]

GROUP = {"loss_ce": "class", "loss_mask": "mask", "loss_dice": "mask", "loss_box": "box", "loss_giou": "box"}


class Criterion(SetCriterion):
    """Official criterion with all layers matched at once, and the three losses below replacing the official ones."""

    def __init__(self, num_classes, boxes=True):
        super().__init__(num_classes, Matcher(boxes), WEIGHTS, eos_coef=0.1,
                         losses=["labels", "masks"] + ["boxes"] * boxes,
                         num_points=NUM_POINTS, oversample_ratio=3.0, importance_sample_ratio=0.75)

    def forward(self, outputs, targets):
        layers = [outputs, *outputs.get("aux_outputs", [])]
        num_masks = max(sum(len(t["labels"]) for t in targets), 1)  # ponytail: one GPU per run, no all_reduce
        losses = {}
        for i, (out, indices) in enumerate(zip(layers, self.matcher(layers, targets))):
            for name in self.losses:
                values = getattr(self, f"loss_{name}")(out, targets, indices, num_masks)
                losses.update({k if i == 0 else f"{k}_{i - 1}": v for k, v in values.items()})
        return losses

    def total(self, outputs, targets):
        """Weighted loss of each group (class, mask, box) over all decoder layers, and the final layer's losses for logging."""
        losses = self(outputs, [prepare(t, outputs["pred_masks"].shape[-2:]) for t in targets])
        groups = {}
        for k, v in losses.items():
            name = "_".join(k.split("_")[:2])  # loss_ce_3 -> loss_ce
            groups[GROUP[name]] = groups.get(GROUP[name], 0) + WEIGHTS[name] * v
        return groups, {k: losses[k].detach() for k in WEIGHTS if k in losses}

    def loss_labels(self, outputs, targets, indices, _):
        logits = outputs["pred_logits"].float()
        classes = torch.full(logits.shape[:2], self.num_classes, device=logits.device)
        # D12: an unmatched query that mostly covers ignored pixels is neither right nor wrong.
        masks = (outputs["pred_masks"].detach() > 0).float()
        ignore = torch.cat([t["ignore_small"] for t in targets])
        on_ignored = (masks * ignore).sum((2, 3)) / masks.sum((2, 3)).clamp(min=1)
        classes = classes.masked_fill(on_ignored >= 0.5, OFF)
        classes[self._get_src_permutation_idx(indices)] = torch.cat(
            [t["labels"][j.to(t["labels"].device)] for t, (_, j) in zip(targets, indices)])
        loss = F.cross_entropy(logits.transpose(1, 2), classes, self.empty_weight, ignore_index=OFF, reduction="sum")
        weight = self.empty_weight[classes.clamp(min=0)] * (classes != OFF)
        return {"loss_ce": loss / weight.sum().clamp(min=0.1)}  # mean, but safe when every query is ignored

    def loss_masks(self, outputs, targets, indices, num_masks):
        pred = outputs["pred_masks"][self._get_src_permutation_idx(indices)][:, None].float()
        if len(pred) == 0:
            return {"loss_mask": pred.sum(), "loss_dice": pred.sum()}
        # Per image, so that the ignore map is sampled once instead of being copied for every mask.
        per_mask = [len(j) for _, j in indices]
        sample_gt = lambda points: torch.cat([
            point_sample(t["masks"][j.to(p.device)], p, align_corners=False)[:, 0]
            for t, p, (_, j) in zip(targets, points.split(per_mask), indices)])
        sample_ignore = lambda points: torch.cat([
            point_sample(t["ignore"], p.reshape(1, -1, 2), align_corners=False).view(p.shape[:2])
            for t, p in zip(targets, points.split(per_mask))])
        with torch.no_grad():
            # Ignored pixels are never supervised, so they stay uncertain and would attract the point sampler.
            ignore_small = torch.cat([t["ignore_small"].expand(n, -1, -1, -1) for t, n in zip(targets, per_mask)])
            points = get_uncertain_point_coords_with_randomness(
                torch.cat([pred, ignore_small], 1), lambda x: -x[:, :1].abs() - 1e6 * (x[:, 1:] >= 0.5),
                self.num_points, self.oversample_ratio, self.importance_sample_ratio)
            gt = sample_gt(points)
            valid = (sample_ignore(points) < 0.5).float()
        pred = point_sample(pred, points, align_corners=False)[:, 0]
        bce = F.binary_cross_entropy_with_logits(pred, gt, reduction="none")
        p = pred.sigmoid() * valid
        gt = gt * valid
        dice = 1 - (2 * (p * gt).sum(1) + 1) / (p.sum(1) + gt.sum(1) + 1)
        return {"loss_mask": ((bce * valid).sum(1) / valid.sum(1).clamp(min=1)).sum() / num_masks,
                "loss_dice": dice.sum() / num_masks}

    def loss_boxes(self, outputs, targets, indices, _):
        thing = torch.cat([t["is_thing"][j.to(t["is_thing"].device)] for t, (_, j) in zip(targets, indices)])
        pred = outputs["pred_boxes"][self._get_src_permutation_idx(indices)].float()
        gt = torch.cat([t["boxes"][j.to(t["boxes"].device)] for t, (_, j) in zip(targets, indices)])
        n = thing.sum().clamp(min=1)
        return {"loss_box": (F.l1_loss(pred, gt, reduction="none").sum(1) * thing).sum() / n,
                "loss_giou": ((1 - generalized_box_iou(xyxy(pred), xyxy(gt)).diag()) * thing).sum() / n}


if __name__ == "__main__":  # checks D11 and D12 on a hand-made image
    torch.manual_seed(0)
    H, W, Q, K = 64, 128, 5, 19
    road, car, ignored = (torch.zeros(H, W, dtype=torch.bool) for _ in range(3))
    road[40:], car[10:30, 20:60], ignored[:30, 80:] = True, True, True
    target = {"labels": torch.tensor([0, 13]), "masks": torch.stack([road, car]), "ignore": ignored,
              "boxes": torch.tensor([[0.5, 0.8, 1.0, 0.4], [40 / W, 20 / H, 40 / W, 20 / H]]),
              "is_thing": torch.tensor([False, True])}
    logit = lambda m: (m.float() * 20 - 10)
    empty = torch.zeros(H, W, dtype=torch.bool)
    # queries: car, on-ignored, road, nothing, on-background
    background = empty.clone(); background[32:38, :40] = True
    masks = torch.stack([logit(m) for m in (car, ignored, road, empty, background)])[None]
    logits = torch.zeros(1, Q, K + 1)
    logits[0, 0, 13] = logits[0, 2, 0] = logits[0, 3, K] = logits[0, 4, K] = 12
    logits[0, 1, 17] = 12  # confidently calls the ignored region a motorcycle
    boxes = torch.rand(1, Q, 4); boxes[0, 0] = target["boxes"][1]
    out = {"pred_logits": logits, "pred_masks": masks, "pred_boxes": boxes}
    crit = Criterion(K)
    nothing = prepare({k: v[:0] if k != "ignore" else v for k, v in target.items()}, (H, W))
    clear = prepare({**target, "ignore": empty}, (H, W))
    target = prepare(target, (H, W))
    ((src, tgt),), = crit.matcher([out], [target])
    assert dict(zip(tgt.tolist(), src.tolist())) == {0: 2, 1: 0}
    loss = crit(out, [target])
    assert all(v < 0.1 for v in loss.values()), loss  # perfect, up to bilinear blur at mask edges
    spill = {**out, "pred_masks": masks.clone()}
    spill["pred_masks"][0, 2] = logit(road | ignored)  # road mask leaks into the ignored region: free
    assert crit(spill, [target])["loss_mask"] < 0.15 < 0.5 < crit(spill, [clear])["loss_mask"]
    # Without ignore the motorcycle query is punished: 12 * 0.1 / (2 matched + 3 * 0.1) = 0.52
    assert abs(crit(out, [clear])["loss_ce"] - 0.52) < 0.01
    assert all(v.isfinite() for v in crit(out, [nothing]).values())
    print("ok", {k: round(v.item(), 5) for k, v in loss.items()})
