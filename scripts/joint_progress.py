"""How far joint training is ahead of or behind single-task training during the 20,000-step runs, for both box heads.

    python scripts/joint_progress.py

mIoU: E14 (boxes from scratch) and E4 (boxes from mask) minus E2. AP: the same minus E3, which starts boxes from the mask.
-> paper/data/joint-progress-<encoder>.dat for the figure, results/joint_progress.json for the numbers in the text.
"""
import json
from pathlib import Path

from scripts.run_figures import read
from src.analysis.export import ENCODERS, table

if __name__ == "__main__":
    steps, out = range(2500, 20001, 2500), {}
    for e in ENCODERS:
        runs = {r: read(f"outputs/{r}_{e}_s0") for r in ("E2", "E3", "E4", "E14")}
        gap = lambda joint, single, score: {s: runs[joint][f"val/{score}", s] - runs[single][f"val/{score}", s] for s in steps}
        out[e] = {"mIoU_scratch": gap("E14", "E2", "mIoU"), "mIoU_mask": gap("E4", "E2", "mIoU"),
                  "AP_scratch": gap("E14", "E3", "AP"), "AP_mask": gap("E4", "E3", "AP")}
        final = {r: json.loads(Path(f"results/{r}_{e}_s0.json").read_text()) for r in runs}
        assert abs(out[e]["mIoU_scratch"][20000] - (final["E14"]["mIoU"] - final["E2"]["mIoU"])) < 0.1
        table(f"joint-progress-{e}", step=steps, **{k.replace("_", ""): v.values() for k, v in out[e].items()})
        print(e, {k: [round(x, 1) for x in v.values()] for k, v in out[e].items()})
    Path("results/joint_progress.json").write_text(json.dumps(out, indent=1))
