"""Train one run. Writes results/<run>.json, checkpoints/<run>/last.ckpt and outputs/<run>/metrics.csv.

    source scripts/env.sh
    CUDA_VISIBLE_DEVICES=2 python scripts/train.py configs/E4_cradiov4_s0.yaml

Running the same command again continues from last.ckpt. To repeat a run under another seed, copy its config
(scripts/new_seed.sh does this); the seed, git commit and package versions are stored in the results JSON.
"""
import json
import subprocess
import sys
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.model import JointModel

if __name__ == "__main__":
    path = Path(sys.argv[1])
    base, run = (yaml.safe_load(p.read_text()) for p in (path.parent / "base.yaml", path))
    assert run.keys() <= base.keys() | {"encoder"}, f"unknown keys: {run.keys() - base.keys()}"
    cfg = {**base, **run}
    assert path.stem.endswith(f"_{cfg['encoder']}_s{cfg['seed']}"), f"file name does not match encoder/seed: {path}"
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout
    origin = {"commit": git("rev-parse", "HEAD").strip(), "uncommitted_changes": bool(git("status", "--porcelain", "src", "scripts", "configs")),
              "torch": torch.__version__, "lightning": L.__version__, "gpu": torch.cuda.get_device_name(0)}
    code = Path(f"outputs/{path.stem}/code.tgz")  # exactly what ran, committed or not
    code.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "czf", code.absolute(), "--exclude=__pycache__", "src", "scripts", "configs"], cwd=Path(__file__).parent.parent, check=True)
    L.seed_everything(cfg["seed"], workers=True)  # python, numpy, torch, and every data worker
    torch.set_float32_matmul_precision("high")

    model = JointModel(cfg)
    # Only full accumulation groups: Lightning would otherwise step on a half batch at the end of each epoch.
    full_batches = len(model.train_dataloader()) // cfg["accumulate"] * cfg["accumulate"]
    trainer = L.Trainer(
        accelerator="gpu", devices=1, precision="bf16-mixed", benchmark=True, max_steps=cfg["steps"], max_epochs=-1,
        accumulate_grad_batches=cfg["accumulate"], gradient_clip_val=cfg["grad_clip"],
        check_val_every_n_epoch=None, val_check_interval=cfg["eval_every"] * cfg["accumulate"],
        limit_train_batches=full_batches, num_sanity_val_steps=0, log_every_n_steps=20, enable_progress_bar=sys.stdout.isatty(),
        logger=CSVLogger("outputs", name="", version=path.stem),
        callbacks=[LearningRateMonitor("step"),
                   ModelCheckpoint(f"checkpoints/{path.stem}", "last", save_top_k=1, enable_version_counter=False)])
    last = Path(f"checkpoints/{path.stem}/last.ckpt")
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)["hyper_parameters"]
        assert saved == cfg, f"{last} was trained with another config; delete it to start over"
        print(f"resuming from {last}", flush=True)
        log = Path(f"outputs/{path.stem}/metrics.csv")
        if log.exists():  # the logger would overwrite it
            log.rename(log.with_name(f"metrics_{int(log.stat().st_mtime)}.csv"))
    trainer.fit(model, ckpt_path=last if last.exists() else None, weights_only=False)
    # The last checkpoint is the result: picking the best one on val would be tuning on val.
    trainer.validate(model, verbose=False)
    out = Path("results") / f"{path.stem}.json"
    out.write_text(json.dumps({"config": cfg, "origin": origin, **model.metrics}, indent=1))
    print(out, {k: round(v, 2) for k, v in model.metrics.items() if not isinstance(v, dict)})
