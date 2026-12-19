"""results/*.json -> paper/numbers.tex, so that no number in the paper is typed by hand.

    python scripts/paper_numbers.py

In the paper, \\num{E4/siglip2/mIoU} prints the score (mean ± std once there are several seeds), \\num{E4/gain/mIoU}
prints C-RADIOv4 minus SigLIP2, \\num{change/siglip2/mIoU} joint minus single-task, and \\num{delta/siglip2} Δ_MT.
Missing results print as "--.-".

Until all six main runs E2-E4 exist, the short runs P2, P3box and P4box stand in for them, as a set (D18). This also sets
the schedule in the text (\\num{schedule/steps}) and which figures are shown (\\jointrun). \\num{old/joint/...} and \\num{new/joint/...} compare the two box heads after 2,400 steps, \\num{scratch/change/...} is the old head after 20,000 (E14 minus E2).
"""
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def flatten(x, prefix=""):
    if isinstance(x, (dict, list)):
        for k, v in x.items() if isinstance(x, dict) else enumerate(x):
            yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and x == x:
        yield prefix, x


def sources(folder):
    """{prefix in the paper: run}. The main runs E2-E4 count once all six exist, until then the short runs do. Never a
    mix: their schedules differ. "old" and "new" compare the two box heads, always on the short runs (D20)."""
    short = {"E2": "P2", "E3": "P3box", "E4": "P4box"}
    done = all((Path(folder) / f"{i}_{e}_s0.json").exists() for i in short for e in ("siglip2", "cradiov4"))
    return {**({i: i for i in short} if done else short), "old/seg": "P2", "old/det": "P3", "old/joint": "P4",
            "new/seg": "P2", "new/det": "P3box", "new/joint": "P4box"}


def collect(folder):
    values, schedules, runs = defaultdict(list), set(), sources(folder)
    for f in sorted(Path(folder).glob("[EP]*_s*.json")):
        m = re.fullmatch(r"([EP]\d+[a-z]*)_(\w+)_s(\d+)", f.stem)
        if not m or m[1].startswith(("E15", "E16")):  # attack and occlusion runs: summarized in trustworthy.json
            continue
        run, who, _ = m.groups()
        if run == "E6" and who.startswith("E8"):  # mask pooling on runs that continue E5: E6lora/..., E6loralwf/..., E6frozen/...
            run, who = "E6" + who.split("_")[0][2:], who.split("_", 1)[1]
        data = json.loads(f.read_text())
        config = data.pop("config", None)
        data.pop("origin", None)
        for prefix in [k for k, v in runs.items() if v == run] + [run] * (run not in ("E2", "E3", "E4") and run[0] == "E"):
            if prefix in ("E2", "E3", "E4") and config:
                steps = config["steps"]
                schedules.add((steps, round(steps * config["micro_batch"] * config["accumulate"] / 2975)))
            for k, v in flatten(data):
                values[f"{prefix}/{who}{k}"].append(v)
    for file, prefix in (("dataset", "data"), ("parameters", "params"), ("box_groups", "groups"), ("flops", "flops"), ("joint_progress", "progress"), ("trustworthy", "trust")):
        for k, v in flatten(json.loads((Path(folder) / f"{file}.json").read_text())):
            values[f"{prefix}{k}"].append(v)
    for f in sorted(Path("paper/data").glob("e4-boxes-*.tex")):  # boxes drawn in the joint-training figure
        _, _, who, image = f.stem.split("-")
        values[f"fig/boxes/{who}/{image}"].append(f.read_text().count(r"\bx{"))
    for f in sorted(Path(folder).glob("novel_masks_*_s0.json")):
        run, who = f.stem.removeprefix("novel_masks_").split("_")[:2]
        for k, v in flatten(json.loads(f.read_text())):
            values[f"masks/{run}/{who}{k}"].append(v)
    (steps, epochs), = schedules  # fails if the runs do not share one schedule
    values["schedule/steps"], values["schedule/epochs"] = [steps], [epochs]
    return values


def show(v):
    """Counts in full with separators, everything else with one decimal, plus the spread over seeds."""
    if all(isinstance(x, int) for x in v):
        return f"{v[0]:,}".replace(",", "{,}")
    return f"{mean(v):.1f}".replace("-", "$-$") + (rf"$\pm${stdev(v):.1f}" if len(v) > 1 else "")


def derive(values):
    out = {k: show(v) for k, v in values.items()}
    avg = {k: mean(v) for k, v in values.items()}
    for k, v in avg.items():
        other = k.replace("/siglip2/", "/cradiov4/", 1)
        if "/siglip2/" in k and other in avg:
            out[k.replace("/siglip2/", "/gain/", 1)] = f"{avg[other] - v:+.1f}".replace("-", "$-$")
    signed = lambda x: "0.0" if abs(x) < .05 else f"{x:+.1f}".replace("-", "$-$")
    out |= {k: signed(v) for k, v in avg.items() if k.startswith("progress/")}
    for seg, det, joint, name in (("E2", "E3", "E4", ""), ("old/seg", "old/det", "old/joint", "old/"), ("new/seg", "new/det", "new/joint", "new/"),
                                   ("E2", "-", "E14", "scratch/")):  # no detection-only run with the old box head at 20,000 steps
        for k, v in avg.items():
            for single, score in ((seg, "IoU"), (det, "AP")):
                other = k.replace(single, joint, 1)
                if k.startswith(single + "/") and score in k and other in avg:
                    out[name + k.replace(single, "change", 1)] = signed(avg[other] - v)
        for e in ("siglip2", "cradiov4"):
            pairs = [(f"{joint}/{e}/mIoU", f"{seg}/{e}/mIoU"), (f"{joint}/{e}/AP", f"{det}/{e}/AP")]
            if all(k in avg for p in pairs for k in p):
                out[f"{name}delta/{e}"] = signed(100 * mean((avg[m] - avg[s]) / avg[s] for m, s in pairs))
    return out


if __name__ == "__main__":
    demo = derive({"E2/siglip2/mIoU": [50.0], "E3/siglip2/AP": [20.0], "E4/siglip2/mIoU": [54.0, 56.0], "E4/siglip2/AP": [18.0]})
    assert demo["change/siglip2/AP"] == "$-$2.0" and demo["delta/siglip2"] == "0.0" and demo["E4/siglip2/mIoU"] == r"55.0$\pm$1.4", demo  # (+10% - 10%) / 2
    out = derive(collect("results"))
    Path("paper/numbers.tex").write_text(rf"\def\jointrun{{{sources('results')['E4'].lower()}}}" + "%\n" + "".join(
        rf"\expandafter\def\csname n:{k}\endcsname{{{v}}}" + "%\n" for k, v in sorted(out.items())))
    print(f"paper/numbers.tex: {len(out)} numbers")
