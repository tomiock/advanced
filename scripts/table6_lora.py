"""Aggregate Frozen (E5), Full FT (E8), LoRA, and LoRA+LwF results into Markdown & LaTeX Table 6."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"


def load_json(path):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def fmt(val, dec=1):
    return "--" if val is None else f"{val:.{dec}f}"


def extract_row(e6, nm, variant="ensemble"):
    if not e6 or variant not in e6:
        return [None] * 8
    d = e6[variant]
    found = nm["motorcycle"]["found"] if nm and "motorcycle" in nm else None
    return [
        d.get("mIoU_base"),
        d.get("mIoU_novel"),
        d.get("IoU", {}).get("motorcycle"),
        d.get("mIoU_H"),
        d.get("AP_base"),
        d.get("AP_novel"),
        d.get("AP_H"),
        found,
    ]


def main():
    regimes = [
        ("Frozen", "E6_{enc}_s0.json", "novel_masks_E5_{enc}_s0.json", False),
        ("Full FT", "E6ft_{enc}_s0.json", "novel_masks_E8_{enc}_s0.json", True),
        ("LoRA (r=8)", "E6_E8lora_{enc}_s0.json", "novel_masks_E8lora_{enc}_s0.json", True),
        ("LoRA + LwF", "E6_E8loralwf_{enc}_s0.json", "novel_masks_E8loralwf_{enc}_s0.json", True),
    ]

    print("=== MARKDOWN SUMMARY ===")
    hdr = "| Encoder | Regime | mIoU_base | mIoU_novel | motorc. IoU | H_mIoU | AP_base | AP_novel | H_AP | motorc. found% |"
    print(hdr)
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    latex_rows = []
    for enc_key, enc_label in (("siglip2", "SigLIP2"), ("cradiov4", "C-RADIOv4")):
        for label, e6_tpl, nm_tpl, has_orig in regimes:
            e6 = load_json(e6_tpl.format(enc=enc_key))
            nm = load_json(nm_tpl.format(enc=enc_key))
            vals = extract_row(e6, nm, "ensemble")
            print(f"| {enc_label} | {label} | " + " | ".join(fmt(v) for v in vals) + " |")
            latex_rows.append((enc_label, label, vals))
            if has_orig:
                ovals = extract_row(e6, nm, "ensemble_original")
                olabel = f"{label}, orig $F$"
                print(f"| {enc_label} | {olabel} | " + " | ".join(fmt(v) for v in ovals) + " |")
                latex_rows.append((enc_label, olabel, ovals))

    print("\n=== LATEX TABLE (tab:ft) ===")
    print(r"\begin{tabular}{@{}llccccccc@{}}")
    print(r"\toprule")
    print(r" & & \multicolumn{4}{c}{mIoU} & \multicolumn{2}{c}{AP} & Motorc. \\")
    print(r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}")
    print(r"Encoder & Regime & base & novel & motorc. & $H$ & base & novel & found\% \\")
    print(r"\midrule")
    prev_enc = None
    for enc_label, label, vals in latex_rows:
        if prev_enc and enc_label != prev_enc:
            print(r"\midrule")
        prev_enc = enc_label
        # cols: base, novel, motorc, H_mIoU, AP_base, AP_novel, found%
        sel = [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[7]]
        print(f"{enc_label} & {label} & " + " & ".join(fmt(v) for v in sel) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
