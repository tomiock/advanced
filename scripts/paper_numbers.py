"""results/*.json -> paper/numbers.tex, so that no number in the paper is typed by hand.

    python scripts/paper_numbers.py

In the paper, \\num{E4/siglip2/mIoU} prints the score (mean ± std once there are several seeds), \\num{E4/gain/mIoU}
prints C-RADIOv4 minus SigLIP2, and \\num{delta/siglip2} prints Δ_MT. Missing results print as "--.-".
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


def collect(folder):
    values = defaultdict(list)
    for f in sorted(Path(folder).glob("E*.json")):
        exp, who, _ = re.fullmatch(r"(E\d+)_(\w+)_s(\d+)", f.stem).groups()
        data = json.loads(f.read_text())
        for k in ("config", "origin"):
            data.pop(k, None)
        for k, v in flatten(data):
            values[f"{exp}/{who}{k}"].append(v)
    for k, v in flatten(json.loads((Path(folder) / "dataset.json").read_text())):
        values[f"data{k}"].append(v)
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
    for e in ("siglip2", "cradiov4"):
        pairs = [(f"E4/{e}/mIoU", f"E2/{e}/mIoU"), (f"E4/{e}/AP", f"E3/{e}/AP")]
        if all(k in avg for p in pairs for k in p):
            out[f"delta/{e}"] = f"{100 * mean((avg[m] - avg[s]) / avg[s] for m, s in pairs):+.1f}".replace("-", "$-$")
    return out


if __name__ == "__main__":
    demo = derive({"E2/siglip2/mIoU": [50.0], "E3/siglip2/AP": [20.0], "E4/siglip2/mIoU": [54.0, 56.0], "E4/siglip2/AP": [18.0]})
    assert demo["delta/siglip2"] == "+0.0" and demo["E4/siglip2/mIoU"] == r"55.0$\pm$1.4", demo  # (+10% - 10%) / 2
    out = derive(collect("results"))
    Path("paper/numbers.tex").write_text("".join(
        rf"\expandafter\def\csname n:{k}\endcsname{{{v}}}" + "%\n" for k, v in sorted(out.items())))
    print(f"paper/numbers.tex: {len(out)} numbers")
