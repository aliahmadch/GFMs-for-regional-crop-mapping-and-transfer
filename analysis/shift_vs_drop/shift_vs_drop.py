"""Item 3 (chat 3): do the crops that shift most between regions also lose the most accuracy? (, 5 Dec 2026)
Inputs (existing data only):
  results/results_summary.csv        per model x condition: per-class F1 and recall (mean over seeds 42-44, v5)
  figures/Fig11_domain_shift/data/fig5_shift.csv        per input space x target x class (fig5_prepare_shift.py):
      rel_shift     = class-centroid offset (target vs PEI) / mean distance between PEI class centroids
      nc_recall     = share of target pixels that the nearest PEI class centroid assigns to their own class
      nc_recall_pei = same for PEI pixels
Pairing: models on Sentinel-2 input (9) use the Sentinel-2 space; the 3 AlphaEarth models use the AlphaEarth space.
Unit of analysis: space x target region x class (2 x 2 x 5 = 20). Model metrics are averaged over the models of each space;
per-model results are reported as a robustness check.
Accuracy drop = PEI in-domain test minus target (ACI windows). Recall is the main metric because NB potatoes, barley and
wheat are rare in the NB windows (639-1,263 pixels), which pushes F1 towards 0 through false positives alone.
Statistics: Spearman rho; 95% CI from 10,000 bootstrap resamples of the 20 units (seed 0); exact permutation p (10,000).
Outputs (out_dir): shift_drop_units.csv, shift_drop_models.csv, shift_drop_stats.csv, shift_drop_stats.md
Needs numpy + pandas only.
Usage: python3 shift_vs_drop.py <paper_dir> <out_dir>
"""
import sys, pathlib, numpy as np, pandas as pd

def spearmanr(x, y):   # Spearman rho via average ranks (no scipy needed, so it runs on the Mac VM)
    rx, ry = pd.Series(np.asarray(x, float)).rank().values, pd.Series(np.asarray(y, float)).rank().values
    if rx.std() == 0 or ry.std() == 0: return (np.nan,)
    return (np.corrcoef(rx, ry)[0, 1],)
B, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
C = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
AE = ["AlphaEarth + RF", "AlphaEarth + XGBoost", "AlphaEarth + U-Net head"]
d = pd.read_csv(B / "results/results_summary.csv"); sh = pd.read_csv(B / "figures/Fig11_domain_shift/data/fig5_shift.csv")
assert set(d.Protocol) == {"v5"}, "results must be v5"

rows = []
for m, g in d[d["Condition short"].isin(["PEI test", "ON", "NB"])].groupby("Model short"):
    g = g.set_index("Condition short"); sp = "AlphaEarth" if m in AE else "Sentinel-2"
    for t in ("ON", "NB"):
        for c in C:
            s = sh[(sh.space == sp) & (sh.target == t) & (sh["class"] == c)].iloc[0]
            rows.append(dict(model=m, space=sp, target=t, cls=c,
                             recall_pei=g.loc["PEI test", f"Recall {c} mean"], recall_target=g.loc[t, f"Recall {c} mean"],
                             f1_pei=g.loc["PEI test", f"F1 {c} mean"], f1_target=g.loc[t, f"F1 {c} mean"],
                             support_target=g.loc[t, f"Support {c} mean"],
                             offset=s.rel_shift, nc_recall=s.nc_recall, nc_recall_pei=s.nc_recall_pei))
M = pd.DataFrame(rows)
M["recall_drop"] = M.recall_pei - M.recall_target; M["f1_drop"] = M.f1_pei - M.f1_target
M["structure_loss"] = M.nc_recall_pei - M.nc_recall
M.to_csv(OUT / "shift_drop_models.csv", index=False)
U = M.groupby(["space", "target", "cls"]).mean(numeric_only=True).reset_index()
U["n_models"] = M.groupby(["space", "target", "cls"]).size().values
U.to_csv(OUT / "shift_drop_units.csv", index=False)

rng = np.random.default_rng(0)
def stat(x, y, n_boot=10000, n_perm=10000):
    x, y = np.asarray(x), np.asarray(y); rho = spearmanr(x, y)[0]; n = len(x)
    bi = rng.integers(0, n, (n_boot, n)); bs = np.array([spearmanr(x[i], y[i])[0] for i in bi]); bs = bs[np.isfinite(bs)]
    perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)])
    return rho, *np.percentile(bs, [2.5, 97.5]), (np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perm + 1), n

res = []
for scope, g in (("ON + NB", U), ("ON", U[U.target == "ON"]), ("NB", U[U.target == "NB"])):
    for y in ("recall_drop", "f1_drop"):
        for x in ("structure_loss", "offset"):
            r, lo, hi, p, n = stat(g[x], g[y]); res.append(dict(scope=scope, outcome=y, predictor=x, rho=r, lo95=lo, hi95=hi, p_perm=p, n=n))
S = pd.DataFrame(res)
# robustness: same test for each model on its own 10 class-region pairs
per = []
for m, g in M.groupby("model"):
    per.append(dict(model=m, space=g.space.iloc[0],
                    rho_recall_drop_structure=spearmanr(g.structure_loss, g.recall_drop)[0],
                    rho_recall_drop_offset=spearmanr(g.offset, g.recall_drop)[0],
                    rho_f1_drop_structure=spearmanr(g.structure_loss, g.f1_drop)[0],
                    rho_f1_drop_offset=spearmanr(g.offset, g.f1_drop)[0]))
P = pd.DataFrame(per); S.to_csv(OUT / "shift_drop_stats.csv", index=False); P.to_csv(OUT / "shift_drop_per_model.csv", index=False)

with open(OUT / "shift_drop_stats.md", "w") as fh:
    fh.write("| Scope | Accuracy drop | Shift measure | Spearman rho (95% CI) | Permutation p | n |\n|---|---|---|---|---|---|\n")
    for _, r in S.iterrows():
        fh.write(f"| {r.scope} | {r.outcome.replace('_', ' ')} | {'class-structure loss' if r.predictor == 'structure_loss' else 'centroid offset'} | "
                 f"{r.rho:.2f} ({r.lo95:.2f} to {r.hi95:.2f}) | {r.p_perm:.3f} | {r.n} |\n")
    fh.write("\nPer model (10 class-region pairs each), Spearman rho of recall drop with: class-structure loss / centroid offset\n\n")
    for _, r in P.iterrows():
        fh.write(f"- {r.model} ({r.space}): {r.rho_recall_drop_structure:.2f} / {r.rho_recall_drop_offset:.2f}\n")
    cols = ["space", "target", "cls", "offset", "nc_recall_pei", "nc_recall", "structure_loss",
            "recall_pei", "recall_target", "recall_drop", "f1_drop", "support_target", "n_models"]
    fh.write("\nUnits (space-mean over models)\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    for _, r in U[cols].iterrows():
        fh.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |\n")
print(open(OUT / "shift_drop_stats.md").read())
