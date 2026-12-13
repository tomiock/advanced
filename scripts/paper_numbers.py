"""results/*.json -> paper/numbers.tex, so that no number in the paper is typed by hand.

    python scripts/paper_numbers.py

In the paper, \\num{E4/siglip2/mIoU} prints the score (mean ± std once there are several seeds), \\num{E4/gain/mIoU}
prints C-RADIOv4 minus SigLIP2, \\num{joint/siglip2/mIoU} joint minus single-task, and \\num{delta/siglip2} Δ_MT.
Missing results print as "--.-".

Until all six main runs E2-E4 exist, the short runs P2-P4 stand in for them, as a complete set (D18). This also sets
the schedule in the text (\\num{schedule/steps}) and which figures are shown (\\jointrun).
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


def closed_vocab_runs(folder):
    """"E" when the main runs are complete, else "P". Never a mix: their schedules differ."""
    return "E" if all((Path(folder) / f"E{i}_{e}_s0.json").exists() for i in (2, 3, 4) for e in ("siglip2", "cradiov4")) else "P"


def collect(folder):
    values, kind, schedules = defaultdict(list), closed_vocab_runs(folder), set()
    for f in sorted(Path(folder).glob("[EP]*_s*.json")):
        m = re.fullmatch(r"([EP])(\d+)_(\w+)_s(\d+)", f.stem)
        if not m or m[1] != (kind if m[2] in "234" else "E"):
            continue  # the other set of runs, or a test such as P3box
        exp, who = f"E{m[2]}", m[3]
        data = json.loads(f.read_text())
        if m[2] in "234" and "config" in data:
            c = data["config"]
            schedules.add((c["steps"], round(c["steps"] * c["micro_batch"] * c["accumulate"] / 2975)))
        for k in ("config", "origin"):
            data.pop(k, None)
        for k, v in flatten(data):
            values[f"{exp}/{who}{k}"].append(v)
    for file, prefix in (("dataset", "data"), ("parameters", "params")):
        for k, v in flatten(json.loads((Path(folder) / f"{file}.json").read_text())):
            values[f"{prefix}{k}"].append(v)
    (steps, epochs), = schedules  # fails if the runs do not share one schedule
    values["schedule/steps"], values["schedule/epochs"] = [steps], [epochs]
    return values


def show(v):
    """Counts in full with separators, everything else with one decimal, plus the spread over seeds."""
    if all(isinstance(x, int) for x in v):
        return f"{v[0]:,}".replace(",", "{,}")
    return f"{mean(v):.1f}" + (rf"$\pm${stdev(v):.1f}" if len(v) > 1 else "")


def derive(values):
    out = {k: show(v) for k, v in values.items()}
    avg = {k: mean(v) for k, v in values.items()}
    for k, v in avg.items():
        other = k.replace("/siglip2/", "/cradiov4/", 1)
        if "/siglip2/" in k and other in avg:
            out[k.replace("/siglip2/", "/gain/", 1)] = f"{avg[other] - v:+.1f}".replace("-", "$-$")
    signed = lambda x: f"{x:+.1f}".replace("-", "$-$")
    for k, v in avg.items():
        single, joint = k.split("/", 1)[0], "E4/" + k.split("/", 1)[-1]
        if joint in avg and (single == "E2" and "IoU" in k or single == "E3" and "AP" in k):
            out[k.replace(single, "joint", 1)] = signed(avg[joint] - v)
    loss = [abs(avg[f"E4/{e}/mIoU"] - avg[f"E2/{e}/mIoU"]) for e in ("siglip2", "cradiov4") if f"E2/{e}/mIoU" in avg]
    if loss:
        out["joint/loss"] = f"{mean(loss):.1f}"
    for e in ("siglip2", "cradiov4"):
        pairs = [(f"E4/{e}/mIoU", f"E2/{e}/mIoU"), (f"E4/{e}/AP", f"E3/{e}/AP")]
        if all(k in avg for p in pairs for k in p):
            out[f"delta/{e}"] = f"{100 * mean((avg[m] - avg[s]) / avg[s] for m, s in pairs):+.1f}".replace("-", "$-$")
    return out


if __name__ == "__main__":
    demo = derive({"E2/siglip2/mIoU": [50.0], "E3/siglip2/AP": [20.0], "E4/siglip2/mIoU": [54.0, 56.0], "E4/siglip2/AP": [18.0]})
    assert demo["joint/siglip2/AP"] == "$-$2.0" and demo["delta/siglip2"] == "+0.0" and demo["E4/siglip2/mIoU"] == r"55.0$\pm$1.4", demo  # (+10% - 10%) / 2
    out = derive(collect("results"))
    Path("paper/numbers.tex").write_text(rf"\def\jointrun{{{closed_vocab_runs('results').lower()}4}}" + "%\n" + "".join(
        rf"\expandafter\def\csname n:{k}\endcsname{{{v}}}" + "%\n" for k, v in sorted(out.items())))
    print(f"paper/numbers.tex: {len(out)} numbers")
