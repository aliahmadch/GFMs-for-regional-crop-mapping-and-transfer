"""Fix 5 - AlphaEarth leakage check: statistics (, 5 Dec 2026).
Reads leak_points.csv from leakage_prepare.py / leakage_v2.py and writes leak_stats.csv + leak_stats.md.
Per region (and pooled):
  - disagreement points = ACI label is one of the 5 crops but differs from the AAFC field label
  - copy rate  = share of those points where the classifier predicts the ACI class (Wilson 95% CI)
  - field rate = share where it predicts the field class
  - paired exact McNemar test, AlphaEarth vs Sentinel-2, on "copies ACI" (prediction = majority over seeds 42-44)
  - copy excess = copy rate at disagreement points minus the rate expected if errors were spread over the 4 wrong classes
Usage: python3 leakage_stats.py <out_dir>
"""
import sys, pathlib, numpy as np, pandas as pd
from scipy.stats import binomtest
OUT = pathlib.Path(sys.argv[1]); L = pd.read_csv(OUT / "leak_points.csv")

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def majority(d):   # one prediction per point and space: majority over seeds (ties -> seed 42)
    def mv(x):
        v = x.pred.values; u, c = np.unique(v, return_counts=True)
        return u[c.argmax()] if c.max() > 1 else x[x.seed == x.seed.min()].pred.iloc[0]
    return d.groupby(["space", "region", "pid", "field", "aci"]).apply(mv).rename("pred").reset_index()

M = majority(L)
groups = {r: M[M.region == r] for r in M.region.unique()}
groups["ON+NB (transfer)"] = M[M.region.isin(["ON", "NB"])]
if "PEI-east" in M.region.values: groups["All three"] = M
rows = []
for name, d in groups.items():
    W = d.pivot_table(index=["region", "pid", "field", "aci"], columns="space", values="pred").reset_index()
    dis = W[(W.aci >= 0) & (W.aci != W.field)]; oth = W[W.aci < 0]; agr = W[W.aci == W.field]
    r = dict(group=name, n_points=len(W), n_aci_agrees=len(agr), n_aci_other_class=len(oth), n_disagree=len(dis))
    for sp in ("Sentinel-2", "AlphaEarth"):
        k = int((dis[sp] == dis.aci).sum()); f = int((dis[sp] == dis.field).sum()); lo, hi = wilson(k, len(dis))
        r[f"{sp}_acc_all"] = (W[sp] == W.field).mean(); r[f"{sp}_acc_aci_agrees"] = (agr[sp] == agr.field).mean()
        r[f"{sp}_copies_aci_k"] = k; r[f"{sp}_copy_rate"] = k / len(dis) if len(dis) else np.nan
        r[f"{sp}_copy_lo95"], r[f"{sp}_copy_hi95"] = lo, hi
        r[f"{sp}_follows_field_k"] = f
        r[f"{sp}_acc_aci_other"] = (oth[sp] == oth.field).mean() if len(oth) else np.nan
    a = (dis["AlphaEarth"] == dis.aci); s = (dis["Sentinel-2"] == dis.aci)
    b, c = int((a & ~s).sum()), int((~a & s).sum())     # discordant pairs: only AE copies / only S2 copies
    r["only_AE_copies"], r["only_S2_copies"] = b, c
    r["mcnemar_exact_p"] = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    # paired difference in copy rate (AE - S2) with a 95% bootstrap CI over disagreement points (10,000 draws, seed 0)
    dd = (a.astype(int) - s.astype(int)).values
    if len(dd):
        bs = np.random.default_rng(0).choice(dd, (10000, len(dd))).mean(1)
        r["copy_diff_AE_minus_S2"], r["diff_lo95"], r["diff_hi95"] = dd.mean(), *np.percentile(bs, [2.5, 97.5])
    else:
        r["copy_diff_AE_minus_S2"] = r["diff_lo95"] = r["diff_hi95"] = np.nan
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(OUT / "leak_stats.csv", index=False)

# per-seed spread (copy rate at disagreement points)
L["dis"] = (L.aci >= 0) & (L.aci != L.field)
ps = L[L.dis].assign(copy=lambda x: x.pred == x.aci).groupby(["region", "space", "seed"]).copy.agg(["sum", "count"]).reset_index()
ps.to_csv(OUT / "leak_copy_per_seed.csv", index=False)

with open(OUT / "leak_stats.md", "w") as fh:
    fh.write("| Group | Points | ACI = field | ACI other class | ACI wrong crop | S2 copies ACI | AE copies ACI | Only AE / only S2 | AE - S2 copy rate (95% CI) | McNemar p | S2 acc. | AE acc. |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for _, r in S.iterrows():
        def cr(sp): return f"{r[sp+'_copies_aci_k']}/{r.n_disagree} ({r[sp+'_copy_rate']:.2f}; {r[sp+'_copy_lo95']:.2f}-{r[sp+'_copy_hi95']:.2f})" if r.n_disagree else "-"
        fh.write(f"| {r.group} | {r.n_points} | {r.n_aci_agrees} | {r.n_aci_other_class} | {r.n_disagree} | {cr('Sentinel-2')} | {cr('AlphaEarth')} | "
                 f"{r.only_AE_copies} / {r.only_S2_copies} | {r.copy_diff_AE_minus_S2:+.2f} ({r.diff_lo95:+.2f} to {r.diff_hi95:+.2f}) | {r.mcnemar_exact_p:.2f} | {r['Sentinel-2_acc_all']:.3f} | {r['AlphaEarth_acc_all']:.3f} |\n")
print(open(OUT / "leak_stats.md").read()); print(ps.to_string())
