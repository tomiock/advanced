"""Mark the best value of each comparison in the paper's result tables with \\best{...}, from paper/numbers.tex.

    python scripts/bold_best.py   (after scripts/paper_numbers.py; removes old marks first, so it can be rerun)

Higher is better everywhere (mIoU, AP, IoU, Delta_MT, mIoU kept under attack). Ties are all marked.
"""
import re
from pathlib import Path

NUMBERS = dict(re.findall(r"\\csname n:(.*?)\\endcsname\{(.*?)\}%", Path("paper/numbers.tex").read_text()))
# label: (file, scope, column groups or None, rows to skip, columns that are not scores). scope "table": best per column over the whole table,
# "block": per column between \midrule lines, "row": best within each group of columns of one row.
TABLES = {
    "tab:probe": ("sec/4_2_frozen.tex", "block", None, "Difference", ()),
    "tab:probe_classes": ("sec/4_2_frozen.tex", "row", [(2, 3)], None, ()),
    "tab:closed": ("sec/4_3_joint.tex", "table", None, None, ()),
    "tab:ov": ("sec/4_4_hidden.tex", "table", None, None, ()),
    "tab:ft": ("sec/4_4_hidden.tex", "table", None, None, ()),
    "tab:adapt": ("sec/4_5_adapt.tex", "table", None, None, (1,)),  # column 1: trainable parameters
    "tab:attack": ("sec/4_6_trust.tex", "row", [(2, 3), (4, 5)], None, ()),
    "tab:boxhead": ("sec/X_appendix.tex", "block", None, None, ()),
}
CELL = re.compile(r"\\(num|lp|zs)\{([^}]*)\}(?:\{([^}]*)\})?")


def value(cell):
    """Numeric value of a cell holding one \\num, \\lp or \\zs, else None."""
    m = CELL.search(cell)
    if not m:
        return None
    kind, a, b = m.groups()
    key = a if kind == "num" else f"E1/{a}/{'linear_probe' if kind == 'lp' else 'zero_shot'}/{b}"
    text = NUMBERS[key].split(r"$\pm$")[0].replace("$-$", "-").replace("{,}", "")
    return float(text)


def mark(cell):
    return re.sub(r"(\s*)(.*?)(\s*)$", lambda m: m[1] + r"\best{" + m[2] + "}" + m[3], cell, count=1, flags=re.S)


def best_of(cells):
    """Indices (row, column) of the maximum among [(row, column, value)]."""
    top = max((v for *_, v in cells), default=None)
    return {(r, c) for r, c, v in cells if v == top}


def apply(body, scope, groups, skip, ignore):
    lines = body.split("\n")
    rows = [(i, l.split("&")) for i, l in enumerate(lines) if "&" in l and l.rstrip().endswith("\\\\")
            and not (skip and skip in l)]
    block = {i: sum("\\midrule" in l for l in lines[:i]) for i, _ in rows}
    chosen = set()
    if scope == "row":
        for i, cells in rows:
            for g in groups:
                chosen |= best_of([(i, c, v) for c in g if c < len(cells) and (v := value(cells[c])) is not None])
    else:
        for c in set(range(max(len(cells) for _, cells in rows))) - set(ignore):
            for b in set(block.values()) if scope == "block" else [None]:
                chosen |= best_of([(i, c, v) for i, cells in rows if (scope == "table" or block[i] == b)
                                   and c < len(cells) and (v := value(cells[c])) is not None])
    for i, cells in rows:
        tail = cells[-1].rstrip()[:-2]  # without the closing \\
        cells = cells[:-1] + [tail]
        cells = [mark(x) if (i, c) in chosen else x for c, x in enumerate(cells)]
        lines[i] = "&".join(cells) + "\\\\"
    return "\n".join(lines)


if __name__ == "__main__":
    for label, (file, scope, groups, skip, ignore) in TABLES.items():
        path = Path("paper") / file
        text = path.read_text()
        start = text.index(f"\\label{{{label}}}")
        a, b = text.index("\\begin{tabular}", start), text.index("\\end{tabular}", start)
        body = re.sub(r"\\best\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", text[a:b])  # remove old marks
        body = apply(body, scope, groups, skip, ignore)
        path.write_text(text[:a] + body + text[b:])
        print(label, body.count("\\best{"), "marked")
