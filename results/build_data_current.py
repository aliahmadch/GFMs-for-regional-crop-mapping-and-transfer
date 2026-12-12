"""Build the single source of truth for every table and figure in Paper #03.

Figures and tables must read ONLY:
    results/results_runs.csv      (one row per model x condition x seed)
    results/results_summary.csv   (mean / std / n over seeds)
Switch protocol by editing ACTIVE below (v4 now; v5 when the Kaggle v5 outputs arrive),
then re-run:  python3 build_data_current.py
"""
from pathlib import Path
import json, pandas as pd

ACTIVE = "v5"          # v5 = Kaggle run 4 Dec 2026 (notebook8d006d4079 V1); "v4" still rebuilds the old numbers
HERE = Path(__file__).resolve().parent
RAW = HERE / ACTIVE / "raw"

FAMILY = {"classical_runs.csv": "Classical (S2)", "conventional_runs.csv": "Deep learning (S2)",
          "foundation_runs.csv": "Foundation / embedding"}
SHORT = {
    "Sentinel-2 (24 bands + NDVI/NDWI) + RandomForest": "S2 + RF",
    "Sentinel-2 (24 bands + NDVI/NDWI) + XGBoost": "S2 + XGBoost",
    "U-Net (ResNet34, 6 bands x 4 steps)": "U-Net",
    "SegFormer-B0 (6 bands x 4 steps)": "SegFormer-B0",
    "UNet control (6 bands x 4 steps)": "U-Net control (4 steps)",
    "UNet control (6 bands x 1 mid-season step)": "U-Net control (1 step)",
    "Prithvi-EO-2.0-300M (frozen encoder)": "Prithvi (frozen)",
    "Prithvi-EO-2.0-300M (full fine-tune)": "Prithvi (fine-tuned)",
    "TerraMind-v1-base (frozen, 1 mid-season step)": "TerraMind (frozen)",
    "AlphaEarth 2020 + RandomForest": "AlphaEarth + RF",
    "AlphaEarth 2020 + XGBoost": "AlphaEarth + XGBoost",
    "AlphaEarth 2020 + UNet head": "AlphaEarth + U-Net head",
}
COND = {  # condition -> (short label, region, reference)
    "PEI in-domain test": ("PEI test", "PEI", "ACI window"),
    "PEI -> New Brunswick": ("NB", "NB", "ACI window"),
    "PEI -> Ontario": ("ON", "ON", "ACI window"),
    "PEI vs AAFC ground truth (all points, in-region)": ("PEI points (all)", "PEI", "Field points"),
    "PEI vs AAFC ground truth (held-out east test area)": ("PEI points (held-out east)", "PEI", "Field points"),
    "PEI -> NB vs AAFC ground truth": ("NB points", "NB", "Field points"),
    "PEI -> Ontario vs AAFC ground truth": ("ON points", "ON", "Field points"),
}

def family_of(model):
    if model.startswith("Sentinel-2"): return "Classical (S2)"
    if model.startswith(("U-Net", "SegFormer", "UNet control")): return "Deep learning (S2)"
    return "Foundation / embedding"

if ACTIVE == "v4":
    frames = []
    for f, fam in FAMILY.items():
        d = pd.read_csv(RAW / f)
        d.insert(0, "Family", fam)
        frames.append(d)
    runs = pd.concat(frames, ignore_index=True)
else:  # v5: one file with all 12 models; label-scarcity runs in a second file
    runs = pd.read_csv(RAW / "results_main_runs.csv")
    runs.insert(0, "Family", runs.Model.map(family_of))
    sc = pd.read_csv(RAW / "results_scarcity_runs.csv")
    sc.insert(0, "Family", sc.Model.map(family_of))
    sc.insert(1, "Model short", sc.Model.map(SHORT))
    sc.insert(2, "Labels", sc.Condition.str.split(" | ").str[0])
    sc.insert(3, "Condition short", sc.Condition.str.split(" [|] ", regex=True).str[1].map(lambda c: COND[c][0]))
    sc.insert(0, "Protocol", ACTIVE)
    sc.to_csv(HERE / "results_scarcity_runs.csv", index=False)
    kk = ["Protocol", "Family", "Model short", "Model", "Labels", "Condition short"]
    numc = [c for c in sc.select_dtypes("number").columns if c != "Seed"]
    gg = sc.groupby(kk, sort=False)[numc]
    ss = gg.mean().add_suffix(" mean").join(gg.std().add_suffix(" std"))
    ss["n seeds"] = sc.groupby(kk, sort=False).Seed.nunique()
    ss.reset_index().to_csv(HERE / "results_scarcity_summary.csv", index=False)
unknown = set(runs.Model) - set(SHORT) | set(runs.Condition) - set(COND)
assert not unknown, f"new names, add them to SHORT/COND: {unknown}"
runs.insert(1, "Model short", runs.Model.map(SHORT))
runs.insert(3, "Condition short", runs.Condition.map(lambda c: COND[c][0]))
runs.insert(4, "Region", runs.Condition.map(lambda c: COND[c][1]))
runs.insert(5, "Reference", runs.Condition.map(lambda c: COND[c][2]))
runs.insert(0, "Protocol", ACTIVE)
runs.to_csv(HERE / "results_runs.csv", index=False)

keys = ["Protocol", "Family", "Model short", "Model", "Condition short", "Condition", "Region", "Reference"]
num = [c for c in runs.select_dtypes("number").columns if c not in ("Seed",)]
g = runs.groupby(keys, sort=False)[num]
summ = g.mean().add_suffix(" mean").join(g.std().add_suffix(" std"))
summ["n seeds"] = runs.groupby(keys, sort=False).Seed.nunique()
summ = summ.reset_index()
summ.to_csv(HERE / "results_summary.csv", index=False)

info = {"active_protocol": ACTIVE, "models": runs.Model.nunique(), "conditions": runs.Condition.nunique(),
        "seeds": sorted(runs.Seed.unique().tolist()), "rows": len(runs)}
(HERE / "data_current_info.json").write_text(json.dumps(info, indent=2))
print(info)
