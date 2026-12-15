"""E15/E16 and LoRA results -> results/trustworthy.json, which paper_numbers.py reads as \\num{trust/...}. No GPU.

    python scripts/trust_numbers.py

robust/<target>/<attack>/<eps>/{mIoU,AP,changed}   white-box: perturbation made on the same model (E15a, E15c, E15d)
transfer/<target>/<attack>/<eps>/{mIoU,AP,changed} perturbation made on the other encoder's model
diff/<attack>/<eps>/{white,transfer}/{mean,low,high} bootstrap differences in % of clean mIoU kept (E15_analysis):
    white: SigLIP2 minus C-RADIOv4 under its own attack; transfer: SigLIP2 hit by C-RADIOv4 minus the reverse
noise/...                                          perturbation statistics (grid power, cosine between the encoders)
occlusion/<run>/<test>/recall                      motorcycle recall in %, pixel-weighted (E16), and the change
                                                   against the full image with a 95% bootstrap interval
lora/<encoder>/params                              trainable LoRA parameters, in millions
"""
import json
import random
import statistics as st
from pathlib import Path

R = Path("results")
ENC = {"E4_siglip2_s0": "siglip2", "E4_cradiov4_s0": "cradiov4"}


def load(name):
    return json.loads((R / name).read_text())


def attacks(out):
    for name in ("E15a", "E15c", "E15d"):
        for r in load(f"{name}_s0.json")["rows"]:
            t = ENC[r["target"]]
            kind = "transfer" if r["source"] and r["source"] != r["target"] else "robust"
            eps = f"{r['eps']:g}"
            m = {"mIoU": r["mIoU"], "AP": r["AP"]}
            if r.get("changed") is not None:
                m |= {"changed": 100 * r["changed"], "changed_max": 100 * r["changed_max"]} \
                    if r.get("changed_max") is not None else {"changed": 100 * r["changed"]}
            out.setdefault(kind, {}).setdefault(t, {}).setdefault(r["attack"], {})[eps] = m
    for name in ("E15a", "E15c"):
        for c in load("E15_analysis_s0.json")[name]["comparisons"]:
            if c["group"] == "all":
                out.setdefault("diff", {}).setdefault(c["attack"], {})[f"{c['eps']:g}"] = {
                    "white": c["white_box_siglip2_minus_cradiov4"],
                    "transfer": c["transfer_siglip2_hit_by_cradiov4_minus_reverse"]}
    a = load("E15a_s0.json")
    for r in a["rows"]:
        if r["attack"] == "pgd" and r["source"] == r["target"] and r["delta"]:
            out.setdefault("noise", {})[ENC[r["source"]]] = {
                "grid_power": st.median(r["delta"]["grid_power"]), "saturated": 100 * st.mean(r["delta"]["saturated"])}
    out["noise"]["cosine_pgd"] = max(st.mean(v) for k, v in a["delta_cosine"].items() if k.startswith("pgd"))


def occlusion(out, draws=4000):
    d = load("E16_occlusion_s0.json")
    for run in (k for k in d if k.startswith("E")):
        rows = d[run]["per_image"]
        res = {}
        for test in ("full", "object_only", "no_object"):
            w = sum(r["motorcycle_pixels"] for r in rows)
            res[test] = {"recall": 100 * sum(r[test]["recall"] * r["motorcycle_pixels"] for r in rows) / w}
        gain = lambda rs: 100 * sum((r["object_only"]["recall"] - r["full"]["recall"]) * r["motorcycle_pixels"]
                                    for r in rs) / sum(r["motorcycle_pixels"] for r in rs)
        random.seed(0)
        b = sorted(gain(random.choices(rows, k=len(rows))) for _ in range(draws))
        res["object_only"] |= {"change": gain(rows), "low": b[int(.025 * draws)], "high": b[int(.975 * draws)]}
        res["images"] = len(rows)
        out.setdefault("occlusion", {})[run.removesuffix("_s0")] = res


def lora(out, r=8):
    """r × (in + out) per wrapped projection, 27 blocks, width 1,152 (src/encoders/lora.py)."""
    w, blocks = 1152, 27
    out["lora"] = {"siglip2": {"params": blocks * 4 * r * 2 * w / 1e6},  # q, k, v, out
                   "cradiov4": {"params": blocks * r * ((w + 3 * w) + 2 * w) / 1e6}}  # qkv, proj


if __name__ == "__main__":
    out = {}
    attacks(out)
    occlusion(out)
    lora(out)
    (R / "trustworthy.json").write_text(json.dumps(out, indent=1))
    print("results/trustworthy.json")
