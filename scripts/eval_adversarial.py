"""E15: adversarial robustness of trained runs, with transfer between encoders (D24). No training.

    CUDA_VISIBLE_DEVICES=0 python scripts/eval_adversarial.py E15a E4_siglip2_s0 E4_cradiov4_s0
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_adversarial.py E15b E5_siglip2_s0 E5_cradiov4_s0 --attacks pgd --eps 2
    ... --check          fp32 against bf16 gradient signs on one batch, then stop
    ... --every 1 --attacks   clean scores on all 500 val images (must reproduce E4 / E6)
    ... --limit 4        smoke test: writes to outputs/, not results/
    ... --attacks pixels1 pixels100 patch --eps 255   sparse attacks (exploratory): the k pixels with the largest
                         gradient, or the one 16×16 patch (= one token) with the largest gradient, may take any value
    ... --attacks value1 value1rand --eps 255   one value of one colour channel (l0 = 1): of the 64 values with the
                         largest gradient, the one whose push to 0 or 1 raises the loss most; value1rand: a random one

Every perturbation is made on one run (the source) and scored on every run given (white-box on itself, transfer on the
others). Open-vocabulary runs are scored with mask pooling, the weights of D23. Writes results/<name>_s0.json.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.cityscapes import FIRST_THING, IGNORE, JointCityscapes, base_novel, miou, semantic, update_confusion
from src.heads import ensemble, pool_classify
from src.heads.criterion import xyxy
from src.model import JointModel, box_ap

POOL = (0.4, 0.8)  # D23


class Attackable(JointModel):
    pool = None  # (alpha, beta): add mask pooling (E6) on open-vocabulary runs

    def forward(self, x):
        """x: float B×3×H×W in [0, 1]. Unlike JointModel.forward, gradients reach the image."""
        res5 = self.encoder(x)["res5"]
        out = self.head(self.adapter(res5.contiguous(memory_format=torch.channels_last)))
        prob = out["pred_logits"].float().softmax(-1)
        if self.pool:
            c = self.head.decoder.class_embed
            prob = ensemble(prob, pool_classify(self.encoder.align(res5), out["pred_masks"], c.text), c.hidden,
                            *self.pool)
        return prob, out["pred_masks"], out["pred_boxes"]


def load(run):
    saved = torch.load(f"checkpoints/{run}/last.ckpt", map_location="cpu", weights_only=False)
    cfg = {**saved["hyper_parameters"], "compile": False}
    model = Attackable(cfg)
    missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not unexpected and not trained & set(missing), (unexpected, missing[:5])
    model.pool = POOL if cfg["open_vocab"] else None
    return model.requires_grad_(False).eval().cuda()


def seg_loss(prob, masks, label, per_image=False):
    """Cross-entropy of the semantic map used for mIoU (sum over queries of class prob × mask), at label size."""
    masks = F.interpolate(masks.float(), size=label.shape[-2:], mode="bilinear", align_corners=False).sigmoid()
    scores = torch.einsum("bqc,bqhw->bchw", prob[..., :-1], masks)
    loss = F.nll_loss(scores.clamp(min=1e-8).log(), label, ignore_index=IGNORE, reduction="none")
    if per_image:
        keep = (label != IGNORE).float()
        return (loss * keep).sum((1, 2)) / keep.sum((1, 2)).clamp(min=1)
    return loss[label != IGNORE].mean()


@torch.no_grad()
def one_value(model, x, label, random=False, candidates=64, chunk=8):
    """l0 = 1: change a single value of one colour channel to 0 or 1, whichever way its gradient points."""
    if random:
        idx = torch.randint(x[0].numel(), (len(x), 1), device=x.device)
        g = torch.randn(len(x), 1, device=x.device)
    else:
        with torch.enable_grad():
            xg = x.clone().requires_grad_(True)
            grad, = torch.autograd.grad(seg_loss(*model(xg)[:2], label), xg)
        g, idx = grad.flatten(1).abs().topk(candidates, dim=1)
        g = grad.flatten(1).gather(1, idx)
    out = x.clone()
    for b in range(len(x)):
        best, best_loss = None, -1.0
        for i in range(0, idx.shape[1], chunk):
            xs = x[b:b + 1].repeat(min(chunk, idx.shape[1] - i), 1, 1, 1).flatten(1)
            j = idx[b, i:i + chunk]
            xs[torch.arange(len(j)), j] = (g[b, i:i + chunk] > 0).float()
            xs = xs.view(-1, *x.shape[1:])
            with torch.autocast("cuda", torch.bfloat16):
                prob, masks, _ = model(xs)
            loss = seg_loss(prob, masks, label[b:b + 1].expand(len(xs), -1, -1).contiguous(), per_image=True)
            k = loss.argmax().item()
            if loss[k].item() > best_loss:
                best, best_loss = xs[k], loss[k].item()
        out[b] = best
    return out


def sparse_mask(model, x, label, kind):
    """1 on the pixels a sparse attack may change: top-k pixels or the top 16×16 patch by gradient magnitude."""
    xg = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(seg_loss(*model(xg)[:2], label), xg)
    sal = g.abs().sum(1, keepdim=True)  # B×1×H×W
    mask = torch.zeros_like(sal)
    if kind == "patch":
        best = F.avg_pool2d(sal, 16).flatten(1).argmax(1)
        w = sal.shape[-1] // 16
        for b, i in enumerate(best.tolist()):
            r, c = divmod(i, w)
            mask[b, :, 16 * r:16 * r + 16, 16 * c:16 * c + 16] = 1
    else:
        mask.flatten(1).scatter_(1, sal.flatten(1).topk(int(kind[6:]), dim=1).indices, 1)
    return mask


def attack(model, x, label, kind, eps, steps=10):
    """Returns the perturbed image and the attack loss before every step."""
    if kind.startswith("value1"):
        return one_value(model, x, label, random=kind == "value1rand"), []
    if kind.startswith(("pixels", "patch")):  # any value on a few pixels: PGD with step 1/4 inside the mask
        mask, delta, losses = sparse_mask(model, x, label, kind), torch.zeros_like(x), []
        for _ in range(steps):
            delta.requires_grad_(True)
            loss = seg_loss(*model(x + delta)[:2], label)
            g, = torch.autograd.grad(loss, delta)
            delta = (((delta.detach() + 0.25 * g.sign()) * mask) + x).clamp(0, 1) - x
            losses.append(loss.item())
        return x + delta, losses
    if kind == "noise":
        return (x + eps * (torch.randint_like(x, 2) * 2 - 1)).clamp(0, 1), []
    if kind == "fgsm":
        delta, steps, alpha = torch.zeros_like(x), 1, eps
    else:
        delta, alpha = torch.empty_like(x).uniform_(-eps, eps), eps / 4
    delta = (x + delta).clamp(0, 1) - x
    losses = []
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = seg_loss(*model(x + delta)[:2], label)
        g, = torch.autograd.grad(loss, delta)
        delta = ((delta.detach() + alpha * g.sign()).clamp(-eps, eps) + x).clamp(0, 1) - x
        losses.append(loss.item())
    return x + delta, losses


def new_state():
    return SimpleNamespace(conf=torch.zeros(19, 19, dtype=torch.long, device="cuda"), gt=[], dt=[], n_images=0,
                           per_image=[], changed=[])


@torch.no_grad()
def score(state, model, x, ids, clean=None):
    """JointModel.validation_step on float images, in bf16 like the reported checkpoints.

    Also keeps each image's confusion matrix (for bootstrap intervals) and, given the clean predictions, the share of
    labelled pixels whose prediction the perturbation changed. Returns the predictions.
    """
    preds = []
    with torch.autocast("cuda", torch.bfloat16):
        probs, masks, boxes = model(x)
    h, w = ids.shape[-2:]
    scale = torch.tensor([w, h, w, h], device="cuda")
    for prob, mask, box, i in zip(probs[..., :-1], masks, boxes, ids):
        mask = F.interpolate(mask[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0].sigmoid()
        pred = torch.einsum("qc,qhw->chw", prob, mask).argmax(0)
        conf = torch.zeros_like(state.conf)
        update_confusion(conf, pred, semantic(i))
        state.conf += conf
        state.per_image.append(conf.flatten().int().cpu())
        if clean is not None:
            keep = semantic(i) != IGNORE
            state.changed.append((pred != clean[len(preds)])[keep].float().mean().item())
        preds.append(pred)
        JointModel._add_boxes(state, prob[:, FIRST_THING:], xyxy(box) * scale, i, scale)
        state.n_images += 1
    return preds


def delta_stats(d, eps):
    """Per image: share of pixels at ±eps, RMS / eps, and how much of |delta|'s column profile sits on the 16-pixel
    patch grid (power at period 16 against the median power of the spectrum; ~1 means no grid)."""
    a = d.abs()
    profile = a.mean((1, 2))  # B×W
    power = torch.fft.rfft(profile - profile.mean(-1, keepdim=True)).abs() ** 2
    grid = power[:, d.shape[-1] // 16] / power[:, 1:].median(-1).values.clamp(min=1e-20)
    return {"saturated": (a > 0.999 * eps).float().mean((1, 2, 3)).tolist(),
            "rms_over_eps": (d.pow(2).mean((1, 2, 3)).sqrt() / eps).tolist(), "grid_power": grid.tolist()}


def metrics(state, open_vocab):
    m = {**miou(state.conf), **box_ap(state.gt, state.dt, state.n_images)}
    if open_vocab:
        m |= base_novel(m)
    conf = state.conf.double()
    m["pred_share"] = dict(zip(m["IoU"], (100 * conf.sum(0) / conf.sum()).tolist()))  # % of pixels per predicted class
    return m


def check(models, x, label):
    """Do fp32 and bf16 gradients point the same way? Sign agreement and cosine on one batch."""
    out = {}
    for run, model in models.items():
        grads = []
        for bf16 in (False, True):
            xg = x.clone().requires_grad_(True)
            with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                loss = seg_loss(*model(xg)[:2], label)
            grads.append(torch.autograd.grad(loss, xg)[0].flatten())
        a, b = grads
        out[run] = {"sign_agreement": (a.sign() == b.sign()).float().mean().item(),
                    "cosine": F.cosine_similarity(a, b, dim=0).item()}
        print(run, out[run], flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("runs", nargs="+")
    p.add_argument("--attacks", nargs="*", default=["noise", "fgsm", "pgd"])
    p.add_argument("--eps", nargs="+", type=float, default=[1, 2, 4], help="in units of 1/255")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument("--save-delta", type=int, default=4, help="images whose perturbations are saved to outputs/")
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)

    models = {r: load(r) for r in args.runs}
    data = JointCityscapes("val", (512, 1024), augment=False)
    data.files = data.files[::args.every][:args.limit]
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, num_workers=4, pin_memory=True)

    combos = [(src, kind, eps) for src in args.runs for kind in args.attacks for eps in args.eps]
    states = {(None, "clean", 0.0, t): new_state() for t in args.runs}
    states |= {(*c, t): new_state() for c in combos for t in args.runs}
    losses = {c: [] for c in combos}
    stats = {c: {} for c in combos}
    cosine = {}  # (kind, eps) -> per-image cosine between the perturbations of the first two runs
    saved = {}
    start = time.time()
    for n, (x, ids) in enumerate(loader):
        x, ids = x.cuda().float() / 255, ids.cuda()
        label = semantic(ids)[:, ::2, ::2]  # 1024×2048 -> 512×1024, nearest
        if args.check:
            out = {"check": check(models, x, label)}
            break
        clean = {t: score(states[(None, "clean", 0.0, t)], model, x, ids) for t, model in models.items()}
        first = n * args.batch < args.save_delta
        deltas = {}
        for src, kind, eps in combos:
            xa, l = attack(models[src], x, label, kind, eps / 255)
            losses[(src, kind, eps)].append(l)
            d = xa - x
            deltas[(src, kind, eps)] = d
            for k, v in delta_stats(d, min(eps, 255) / 255).items():
                stats[(src, kind, eps)].setdefault(k, []).extend(v)
            if first:
                saved.setdefault((src, kind, eps), []).append(d[:args.save_delta - n * args.batch].half().cpu())
            for t, model in models.items():
                score(states[(src, kind, eps, t)], model, xa, ids, clean[t])
        if len(args.runs) > 1:
            a, b = args.runs[:2]
            for kind in args.attacks:
                for eps in args.eps:
                    cosine.setdefault(f"{kind}_{eps:g}", []).extend(F.cosine_similarity(
                        deltas[(a, kind, eps)].flatten(1), deltas[(b, kind, eps)].flatten(1), dim=1).tolist())
        print(f"batch {n + 1}/{len(loader)}, {time.time() - start:.0f} s", flush=True)
    else:
        rows = []
        for (src, kind, eps, t), s in states.items():
            m = metrics(s, models[t].cfg["open_vocab"])
            l = losses.get((src, kind, eps))
            rows.append({"source": src, "attack": kind, "eps": eps, "target": t, "white_box": src == t,
                         "attack_loss": torch.tensor(l).mean(0).tolist() if l and l[0] else None,
                         "changed": sum(s.changed) / len(s.changed) if s.changed else None,
                         "changed_max": max(s.changed) if s.changed else None,
                         "delta": stats.get((src, kind, eps)), **m})
            if src in (None, t):
                print(t, kind, eps, {k: round(m[k], 1) for k in ("mIoU", "AP")}, flush=True)
        out = {"rows": rows, "delta_cosine": cosine}
    out |= {"args": vars(args), "images": len(data), "seconds": time.time() - start,
            "configs": {r: dict(m.cfg) for r, m in models.items()}, "torch": torch.__version__,
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    smoke = args.limit or args.check or args.every != 5
    path = Path("outputs" if smoke else "results") / f"{args.name}{'_check' if args.check else ''}_s0.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    if not args.check:  # per-image confusion matrices (bootstrap) and the first perturbations (figures)
        torch.save({k: torch.stack(s.per_image) for k, s in states.items()}, path.with_suffix(".conf.pt"))
        torch.save({k: torch.cat(v) for k, v in saved.items()}, Path("outputs") / f"{args.name}_deltas.pt")
    print("wrote", path)


if __name__ == "__main__":
    main()
