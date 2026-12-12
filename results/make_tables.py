"""Manuscript Tables 3-6 built only from results_summary.csv (re-run after any data change).
Writes tables/Table3..6.md and tables/table_values.csv."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
S = pd.read_csv(HERE / "results_summary.csv")
R = pd.read_csv(HERE / "results_runs.csv")
OUT = HERE / "tables"; OUT.mkdir(exist_ok=True)
ROWS = [("Classical", "S2 + RF", "Random Forest (S2)"), ("Classical", "S2 + XGBoost", "XGBoost (S2)"),
        ("Conventional", "U-Net", "U-Net (ResNet34)"), ("Conventional", "SegFormer-B0", "SegFormer-B0"),
        ("Foundation", "Prithvi (frozen)", "Prithvi-EO-2.0, frozen"), ("Foundation", "Prithvi (fine-tuned)", "Prithvi-EO-2.0, fine-tuned"),
        ("Foundation", "TerraMind (frozen)", "TerraMind-v1-B, frozen"), ("Foundation", "AlphaEarth + RF", "AlphaEarth + RF"),
        ("Foundation", "AlphaEarth + XGBoost", "AlphaEarth + XGBoost"), ("Foundation", "AlphaEarth + U-Net head", "AlphaEarth + U-Net head"),
        ("Control", "U-Net control (4 steps)", "U-Net, 24 channelsᵃ"), ("Control", "U-Net control (1 step)", "U-Net, 1 dateᵇ")]
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
def v(m, c, col):
    r = S[(S["Model short"] == m) & (S["Condition short"] == c)]
    return float(r[col].iloc[0]) if len(r) else float("nan")
def table(cols, metric, nd=3, extra=None):
    """cols: list of (header, condition). Bold = best per column."""
    vals = {h: [v(m, c, metric + " mean") for _, m, _ in ROWS] for h, c in cols}
    best = {h: max(x) for h, x in vals.items()}
    hdr = ["Tier", "Model"] + [h for h, _ in cols] + ([extra[0]] if extra else [])
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, (t, m, name) in enumerate(ROWS):
        cells = []
        for h, c in cols:
            mu, sd = vals[h][i], v(m, c, metric + " std")
            s = f"{mu:.{nd}f} ± {sd:.{nd}f}"
            cells.append(f"**{s}**" if round(mu, nd) == round(best[h], nd) else s)
        if extra: cells.append(extra[1](m))
        lines.append("| " + " | ".join([t, name] + cells) + " |")
    return "\n".join(lines)
def n_of(c):
    return int(R[R["Condition short"] == c]["N"].iloc[0])
mf = "Macro F1 (present)"
t3 = table([("PEI test", "PEI test"), ("NB windows", "NB"), ("ON windows", "ON")], mf,
           extra=("Drop, PEI to ON", lambda m: f"{v(m,'PEI test',mf+' mean')-v(m,'ON',mf+' mean'):.3f}"))
t5 = table([(f"PEI points, held-out east (n = {n_of('PEI points (held-out east)'):,})", "PEI points (held-out east)"),
            (f"PEI points, all in-region (n = {n_of('PEI points (all)'):,})", "PEI points (all)"),
            (f"NB points (n = {n_of('NB points'):,})", "NB points"), (f"ON points (n = {n_of('ON points'):,})", "ON points")], mf)
t6 = table([("PEI test", "PEI test"), ("NB windows", "NB"), ("ON windows", "ON"),
            ("PEI points", "PEI points (all)"), ("NB points", "NB points"), ("ON points", "ON points")], "Overall accuracy", nd=2)
# Table 4: per-class F1 (recall) in ON windows
l4 = ["| Model | " + " | ".join(CLASSES) + " |", "|" + "---|" * (len(CLASSES) + 1)]
for _, m, name in ROWS:
    l4.append("| " + name + " | " + " | ".join(f"{v(m,'ON','F1 '+k+' mean'):.2f} ({v(m,'ON','Recall '+k+' mean'):.2f})" for k in CLASSES) + " |")
t4 = "\n".join(l4)
for k, t in {"Table3": t3, "Table4": t4, "Table5": t5, "Table6": t6}.items():
    (OUT / f"{k}.md").write_text(t + "\n"); print(f"### {k}\n{t}\n")
# what the field-point F1 is counted over
fp = R[R.Reference == "Field points"].groupby("Condition short")["F1 counted over"].first()
print(fp.to_string())
