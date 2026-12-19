"""E6: add FC-CLIP's mask-pooling classifier to a trained open-vocabulary run. No training.

    CUDA_VISIBLE_DEVICES=4 python scripts/e6_mask_pooling.py E5_siglip2_s0 [limit_batches]

Writes results/E6_<encoder>_s0.json for an E5 run and results/E6ft_<encoder>_s0.json for an E8 run:
    query       the run's own classifier, scored again as a check
    ensemble    query + pooling, with the weights of the FC-CLIP paper (0.4 trained, 0.8 hidden classes), not tuned
    pool        pooling alone
E8 runs pool the fine-tuned features. "*_original" pools the features of the original encoder in the same masks, which
separates a broken link to text from better or worse masks.
"""
import json
import sys
from pathlib import Path

import lightning as L
import torch

from src.cityscapes import base_novel
from src.encoders import build_encoder
from src.heads import ensemble, pool_classify
from src.model import JointModel

VARIANTS = {"query": (0, 0), "ensemble": (0.4, 0.8), "pool": (1, 1)}


class PooledModel(JointModel):
    weights = (0, 0)

    def forward(self, images):
        x = images.float() / 255
        res5 = self.encoder(x)["res5"]
        out = self.head(self.adapter(res5.contiguous(memory_format=torch.channels_last)))
        classifier = self.head.decoder.class_embed
        aligned = self.encoder.align(res5) if self.original is None else self.original.text_aligned_features(x)
        pooled = pool_classify(aligned, out["pred_masks"], classifier.text)
        p = ensemble(out["pred_logits"].float().softmax(-1), pooled, classifier.hidden, *self.weights)
        return {**out, "pred_logits": p.clamp(min=1e-12).log()}  # validation_step applies a softmax, which undoes the log


if __name__ == "__main__":
    run, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
    saved = torch.load(f"checkpoints/{run}/last.ckpt", map_location="cpu", weights_only=False)
    cfg = saved["hyper_parameters"]
    assert cfg["open_vocab"], run
    model = PooledModel({**cfg, "compile": False})
    model.original = None  # on the instance: a class attribute would hide the encoder that is set below
    missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not unexpected and not trained & set(missing), (unexpected, missing[:5])
    trainer = L.Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", logger=False, limit_val_batches=limit,
                        enable_progress_bar=False, enable_checkpointing=False)
    torch.set_float32_matmul_precision("high")
    out = {"config": cfg, "checkpoint": run}
    passes = [(name, w, False) for name, w in VARIANTS.items()]
    if cfg.get("finetune") or cfg.get("lora_rank", 0) > 0:
        passes += [(f"{name}_original", VARIANTS[name], True) for name in ("ensemble", "pool")]
    for name, weights, original in passes:
        if original and model.original is None:
            model.original = build_encoder(cfg["encoder"])
        model.weights = weights
        trainer.validate(model, verbose=False)
        out[name] = {**model.metrics, **base_novel(model.metrics)}
        print(run, name, {k: round(v, 1) for k, v in out[name].items() if not isinstance(v, dict)}, flush=True)
        print("   ", {c: round(out[name]["IoU"][c], 1) for c in ("motorcycle", "train", "traffic light", "terrain")},
              {c: round(out[name]["AP_class"][c], 1) for c in ("motorcycle", "train")}, flush=True)
    if limit is None:
        if cfg.get("init_from"):  # LoRA runs and their frozen control continue E5: results/E6_E8lora_..., E6_E8frozen_...
            out_path = Path(f"results/E6_{run}.json")
        else:
            prefix = "E6ft" if cfg.get("finetune") else "E6"
            out_path = Path(f"results/{prefix}_{cfg['encoder']}_s{cfg['seed']}.json")
        out_path.write_text(json.dumps(out, indent=1))
