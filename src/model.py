"""Lightning module: frozen encoder + pyramid + Mask2Former head with boxes. Config keys: configs/base.yaml."""
import contextlib
import io

import lightning as L
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn

from src.adapters import Pyramid
from src.cityscapes import CLASSES, FIRST_THING, NOVEL, THINGS, JointCityscapes, build_targets, miou, semantic, \
    update_confusion
from src.encoders import build_encoder
from src.encoders.lora import disable_lora, inject_lora
from src.heads import Head, TextClassifier
from src.heads.criterion import Criterion, xyxy


class JointModel(L.LightningModule):
    strict_loading = False  # checkpoints do not contain the frozen encoder

    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg
        assert cfg["task"] in ("joint", "seg", "det"), cfg["task"]
        self.novel = NOVEL if cfg["open_vocab"] else []
        self.encoder = build_encoder(cfg["encoder"])
        self.finetune = cfg.get("finetune", False)  # runs before E8 do not have this key
        self.lora_rank = cfg.get("lora_rank", 0)
        self.lwf_weight = cfg.get("lwf_weight", 0.0)
        if self.finetune:
            assert not self.lora_rank, "Use either finetune or lora_rank, not both"
            self.encoder.unfreeze()
        elif self.lora_rank > 0:
            inject_lora(self.encoder, r=self.lora_rank, alpha=cfg.get("lora_alpha", 16))
        if cfg.get("grad_checkpointing", False):
            if hasattr(self.encoder, "vision") and hasattr(self.encoder.vision, "gradient_checkpointing_enable"):
                self.encoder.vision.gradient_checkpointing_enable()
            elif hasattr(self.encoder, "radio") and hasattr(self.encoder.radio.model, "set_grad_checkpointing"):
                self.encoder.radio.model.set_grad_checkpointing(True)
        self.adapter = Pyramid(self.encoder.dim)
        classifier = None
        if cfg["open_vocab"]:
            text = self.encoder.encode_text([cfg["prompt"].format(c) for c in CLASSES])
            classifier = TextClassifier(256, text, hidden=[CLASSES.index(c) for c in self.novel])
        self.encoder.text_model = None  # ~0.7B parameters, not needed any more
        self.head = Head(self.adapter.output_shape, len(CLASSES), cfg["num_queries"], classifier,
                         cfg.get("box_from_mask", False))  # runs before D20 may not have this key
        self.criterion = Criterion(len(CLASSES), boxes=cfg["task"] != "seg")
        self.adapter.to(memory_format=torch.channels_last)
        if cfg.get("init_from"):
            saved = torch.load(cfg["init_from"], map_location="cpu", weights_only=False)
            missing, unexpected = self.load_state_dict(saved["state_dict"], strict=False)
            assert not unexpected, f"Unexpected keys in init_from: {unexpected[:5]}"
        if cfg["compile"]:
            # In place, so parameter names and checkpoints do not change. The criterion stays eager: the number
            # of objects differs per image and matching runs on the CPU.
            if not self.lora_rank:
                self.encoder.compile()
            self.adapter.compile()
            for layer in self.head.compilable():
                layer.compile()

    def forward(self, images):
        """images: uint8 B×3×H×W"""
        with torch.set_grad_enabled((self.finetune or self.lora_rank > 0) and torch.is_grad_enabled()):
            features = self.encoder(images.float() / 255)["res5"]
        return self.head(self.adapter(features.contiguous(memory_format=torch.channels_last)))

    def training_step(self, batch, index):
        images, ids = batch
        targets = [build_targets(i, self.novel, things_only=self.cfg["task"] == "det") for i in ids]
        # Lightning only writes values from the last micro-batch of every 20th step, so measure there.
        if self.cfg["task"] == "joint" and (self.global_step + 1) % self.cfg["log_conflict_every"] == 0 \
                and (index + 1) % self.cfg["accumulate"] == 0:
            self.log_dict(self.conflict(images, targets))
        if self.lwf_weight > 0 and self.lora_rank > 0:
            x = images.float() / 255
            res5 = self.encoder(x)["res5"]
            out = self.head(self.adapter(res5.contiguous(memory_format=torch.channels_last)))
            aligned_tuned = self.encoder.align(res5).float()
            with torch.no_grad(), disable_lora(self.encoder):
                aligned_ref = self.encoder.text_aligned_features(x).float()
            loss_lwf = self.lwf_weight * (1.0 - F.cosine_similarity(aligned_tuned, aligned_ref, dim=1)).mean()
            self.log("train/lwf", loss_lwf)
        else:
            out = self(images)
            loss_lwf = 0.0
        groups, parts = self.criterion.total(out, targets)
        loss = sum(groups.values()) + loss_lwf
        self.log("train/loss", loss, prog_bar=True)
        self.log_dict({f"train/{k}": v for k, v in parts.items()})
        return loss

    def shared_gradients(self, images, targets):
        """Gradient of each loss group on the shared layers (adapter + pixel decoder), without side effects on training.

        Uses its own uncompiled pass: compiled backwards free or overwrite their buffers, so they can run only once.
        """
        shared = [p for m in (self.adapter, self.head.pixel_decoder) for p in m.parameters() if p.requires_grad]
        stats = [b.clone() for b in self.adapter.buffers()]
        flat = {}
        with torch.random.fork_rng(devices=[self.device]), torch.compiler.set_stance("force_eager"):
            groups, _ = self.criterion.total(self(images), targets)
            for k, v in groups.items():
                g = torch.autograd.grad(v, shared, retain_graph=True, allow_unused=True)  # does not touch .grad
                flat[k] = torch.cat([torch.zeros_like(p).flatten() if x is None else x.flatten()
                                     for x, p in zip(g, shared)]).float()
        for b, old in zip(self.adapter.buffers(), stats):
            b.copy_(old)  # BatchNorm statistics
        return flat

    def conflict(self, images, targets):
        """Cosine between the gradients of two losses, and gradient norms."""
        flat = self.shared_gradients(images, targets)
        out = {f"grad/norm_{k}": v.norm() for k, v in flat.items()}
        for a, b in (("mask", "box"), ("class", "box"), ("class", "mask")):
            out[f"grad/cos_{a}_{b}"] = F.cosine_similarity(flat[a], flat[b], dim=0)
        return out

    # --- evaluation: mIoU from semantic inference, AP from predicted boxes (D11), both at full resolution ---

    def on_validation_epoch_start(self):
        self.conf = torch.zeros(19, 19, dtype=torch.long, device=self.device)
        self.gt, self.dt, self.n_images = [], [], 0

    def validation_step(self, batch, _):
        images, ids = batch
        out = self(images)
        probs = out["pred_logits"].float().softmax(-1)[..., :-1]
        h, w = ids.shape[-2:]
        scale = torch.tensor([w, h, w, h], device=self.device)
        for prob, mask, box, i in zip(probs, out["pred_masks"], out["pred_boxes"], ids):
            mask = F.interpolate(mask[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0].sigmoid()
            scores = torch.einsum("qc,qhw->chw", prob, mask)
            update_confusion(self.conf, scores.argmax(0), semantic(i))
            self._add_boxes(prob[:, FIRST_THING:], xyxy(box) * scale, i, scale)
            self.n_images += 1

    def _add_boxes(self, prob, boxes, ids, scale):
        image = self.n_images
        xywh = lambda b: torch.cat([b[:, :2], b[:, 2:] - b[:, :2]], 1).tolist()
        score, index = prob.flatten().topk(100)
        for s, c, b in zip(score.tolist(), (index % len(THINGS)).tolist(), xywh(boxes[index // len(THINGS)])):
            self.dt.append({"image_id": image, "category_id": c, "bbox": b, "score": s})
        # Group regions count as crowd, as in detectron2's Cityscapes loader.
        # ponytail: all groups of one class in an image share one box; split by connected component if it matters
        groups = [int(g) for g in ids[(ids < 1000) & (semantic(ids) >= FIRST_THING) & (semantic(ids) < 19)].unique()]
        fake = ids.clone()
        for g in groups:
            fake[ids == g] = g * 1000 + 999
        t = build_targets(fake, things_only=True)
        crowd = [bool((ids[m][0] < 1000).item()) for m in t["masks"]]
        for c, b, a, g in zip(t["labels"].tolist(), xywh(xyxy(t["boxes"]) * scale),
                              t["masks"].sum((1, 2)).tolist(), crowd):
            self.gt.append({"id": len(self.gt) + 1, "image_id": image, "category_id": c - FIRST_THING, "bbox": b,
                            "area": a, "iscrowd": int(g)})

    def on_validation_epoch_end(self):
        # Only what the task trains: E2's boxes and E3's stuff classes are never supervised.
        self.metrics = {**(miou(self.conf) if self.cfg["task"] != "det" else {}),
                        **(box_ap(self.gt, self.dt, self.n_images) if self.cfg["task"] != "seg" else {})}
        self.log_dict({f"val/{k}": v for k, v in self.metrics.items() if not isinstance(v, dict)}, prog_bar=True)

    # --- optimization: Mask2Former's Cityscapes recipe ---

    def configure_optimizers(self):
        decay, no_decay = [], []
        for module in (self.adapter, self.head):
            for m in module.modules():
                for p in m.parameters(recurse=False):
                    is_norm = isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d, nn.Embedding)) \
                        or type(m).__name__ == "LayerNorm"  # detectron2 has its own LayerNorm
                    (no_decay if is_norm else decay).append(p)
        groups = [{"params": decay, "weight_decay": self.cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
        poly = lambda i: max(1 - i / self.cfg["steps"], 0) ** 0.9
        schedules = [poly, poly]
        if self.lora_rank > 0:
            lora_ps = [p for p in self.encoder.parameters() if p.requires_grad]
            groups.append({"params": lora_ps, "weight_decay": 0.0, "lr": self.cfg.get("lora_lr") or self.cfg["lr"]})
            schedules.append(poly)
        if self.finetune:
            layers = {}
            for n, p in self.encoder.named_parameters():
                if p.requires_grad:  # no weight decay on biases, norms and position embeddings
                    plain = p.ndim < 2 or "pos_embed" in n or "position_embedding" in n or "cls_token" in n
                    layers.setdefault((self.encoder.depth(n), plain), []).append(p)
            groups += [{"params": ps, "weight_decay": 0.0 if plain else self.cfg["weight_decay"],
                        "lr": self.cfg["lr"] * self.cfg["layer_decay"] ** (28 - d)} for (d, plain), ps in layers.items()]
            # The head starts from random weights, so its first gradients should not move the encoder much.
            schedules += [lambda i: poly(i) * min(1, (i + 1) / self.cfg["encoder_warmup"])] * len(layers)
        opt = torch.optim.AdamW(groups, lr=self.cfg["lr"])  # not fused: Lightning cannot clip its gradients
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedules)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint):
        trained = {n for n, p in self.named_parameters() if p.requires_grad}  # no frozen encoder weights
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith("encoder.") or k in trained}

    # --- data ---

    def _loader(self, split, train):
        data = JointCityscapes(split, self.cfg["image_size"], augment=train and self.cfg["augment"],
                               limit=self.cfg["overfit_images"])
        if train and self.cfg["overfit_images"]:
            data.files *= 2975 // len(data)  # same epoch length as a real run
        return torch.utils.data.DataLoader(
            data, batch_size=self.cfg["micro_batch"] if train else 4, shuffle=train, drop_last=train,
            num_workers=self.cfg["workers"], pin_memory=True, persistent_workers=True)

    def train_dataloader(self):
        return self._loader("train", True)

    def val_dataloader(self):
        # An overfit run is scored on the images it was trained on.
        return self._loader("train" if self.cfg["overfit_images"] else "val", False)


def box_ap(gt, dt, n_images):
    """COCO box AP on the 8 thing classes, in percent."""
    coco = COCO()
    coco.dataset = {"images": [{"id": i} for i in range(n_images)], "annotations": gt,
                    "categories": [{"id": i, "name": c} for i, c in enumerate(THINGS)]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        e = COCOeval(coco, coco.loadRes(dt), "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    precision = e.eval["precision"][:, :, :, 0, 2]  # IoU × recall × class, all areas, 100 detections
    per_class = [100 * p[p > -1].mean() if (p > -1).any() else float("nan") for p in precision.transpose(2, 0, 1)]
    return {"AP": float(100 * e.stats[0]), "AP50": float(100 * e.stats[1]), "AP_S": float(100 * e.stats[3]),
            "AP_class": dict(zip(THINGS, map(float, per_class)))}


if __name__ == "__main__":
    g = [{"id": 1, "image_id": 0, "category_id": 2, "bbox": [0, 0, 100, 100], "area": 1e4, "iscrowd": 0},
         {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 100, 100], "area": 1e4, "iscrowd": 0}]
    perfect = [{k: a[k] for k in ("image_id", "category_id", "bbox")} | {"score": 0.9} for a in g]
    assert abs(box_ap(g, perfect, 2)["AP"] - 100) < 1e-6
    half = box_ap(g, perfect[:1], 2)
    assert abs(half["AP"] - 50) < 1e-6 and abs(half["AP_class"]["car"] - 100) < 1e-6
    print("ok")
