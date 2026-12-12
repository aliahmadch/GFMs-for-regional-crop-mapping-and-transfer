"""Fig 7 v2 - data step. Reads results only (v5/raw/patch_confusion_main.npz, results_summary.csv).
Computes, for the PEI -> Ontario windows, exact per-class recall/precision/F1 and row-normalised confusion matrices
(per seed, then mean of the 3 seeds, as in Tables 3-4), plus 95% bootstrap CIs by resampling the 133 test patches
(same resample for every model and seed, so model differences are paired).
Writes data/fig7_v2_stats.npz and data/fig7_v2_stats.csv.  Run: python3 fig7_prepare_v2.py  (numpy + pandas only)
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_style"))
import paper_style as ps
import numpy as np, pandas as pd

COND, B, SEED = "PEI -> Ontario", 2000, 2026
REF_A, REF_B = "AlphaEarth + XGBoost", "S2 + XGBoost"          # pair for the difference matrix

S = ps.summary()
NAME = dict(zip(S["Model"], S["Model short"]))
Z = np.load(ps.DATA / "v5" / "raw" / "patch_confusion_main.npz")
K = len(ps.CLASSES)
P = {}                                                            # short -> (seeds, patches, 25)
for key in sorted(Z.files):
    long, cond, seed = key.split(" || ")
    if cond != COND: continue
    P.setdefault(NAME[long], []).append(Z[key].reshape(Z[key].shape[0], K * K).astype(float))
P = {m: np.stack(v) for m, v in P.items()}
assert all(v.shape[0] == 3 for v in P.values())
npatch = {v.shape[1] for v in P.values()}; assert len(npatch) == 1; NP = npatch.pop()

rng = np.random.default_rng(SEED)
W = np.vstack([np.ones(NP), np.stack([np.bincount(rng.integers(0, NP, NP), minlength=NP) for _ in range(B)])])  # row 0 = full sample

def metrics(Pm):
    """Pm (seeds, patches, 25) -> dict of arrays with leading dim (B+1), mean over seeds."""
    cm = np.einsum("bp,spk->bsk", W, Pm).reshape(W.shape[0], Pm.shape[0], K, K)
    tp = np.diagonal(cm, axis1=2, axis2=3)
    rs, cs = cm.sum(3), cm.sum(2)
    rec = np.divide(tp, rs, out=np.zeros_like(tp), where=rs > 0)
    pre = np.divide(tp, cs, out=np.zeros_like(tp), where=cs > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros_like(tp), where=(pre + rec) > 0)
    share = cm / np.where(rs[..., None] > 0, rs[..., None], 1)
    return dict(rec=rec.mean(1), pre=pre.mean(1), f1=f1.mean(1), macro=f1.mean(2).mean(1), share=share.mean(1))

order = [m for m, _, _ in ps.MODELS]
M = {m: metrics(P[m]) for m in order}
ci = lambda a: np.percentile(a[1:], [2.5, 97.5], axis=0)

# checks against results_summary (exact recall; macro F1 point value)
for m in order:
    for k, c in enumerate(ps.CLASSES):
        assert abs(M[m]["rec"][0, k] - ps.value(S, m, "ON", f"Recall {c}")[0]) < 2e-3, (m, c)
    mf, lo, hi, _ = ps.value(S, m, "ON")
    assert abs(M[m]["macro"][0] - mf) < 2e-3, (m, M[m]["macro"][0], mf)
print("checks vs results_summary: OK")

best_cls = [max(order, key=lambda m: M[m]["f1"][0, k]) for k in range(K)]
best_mac = max(order, key=lambda m: M[m]["macro"][0])
rows, tie = [], np.zeros((len(order), K + 1), bool)
for i, m in enumerate(order):
    lo, hi = ci(M[m]["f1"]); mlo, mhi = ci(M[m]["macro"])
    for k, c in enumerate(ps.CLASSES):
        d = M[best_cls[k]]["f1"][:, k] - M[m]["f1"][:, k]
        tie[i, k] = np.percentile(d[1:], 2.5) <= 0
        rows.append([m, c, M[m]["rec"][0, k], M[m]["pre"][0, k], M[m]["f1"][0, k], lo[k], hi[k], tie[i, k]])
    d = M[best_mac]["macro"] - M[m]["macro"]; tie[i, K] = np.percentile(d[1:], 2.5) <= 0
    rows.append([m, "Macro F1", np.nan, np.nan, M[m]["macro"][0], mlo, mhi, tie[i, K]])

dA, dB = M[REF_A]["share"], M[REF_B]["share"]
diff = (dA - dB) * 100
dlo, dhi = np.percentile(diff[1:], [2.5, 97.5], axis=0)
sig = (dlo > 0) | (dhi < 0)

support = P[order[0]][0].reshape(NP, K, K).sum((0, 2))           # pixels per reference class (same for all models)
out = HERE / "data"; out.mkdir(exist_ok=True)
np.savez(out / "fig7_v2_stats.npz", models=np.array(order), classes=np.array(ps.CLASSES),
         share=np.stack([M[m]["share"][0] for m in order]), f1=np.stack([M[m]["f1"][0] for m in order]),
         f1_lo=np.stack([ci(M[m]["f1"])[0] for m in order]), f1_hi=np.stack([ci(M[m]["f1"])[1] for m in order]),
         macro=np.array([M[m]["macro"][0] for m in order]), tie=tie, diff=diff[0], diff_sig=sig,
         diff_lo=dlo, diff_hi=dhi, support=support, n_patches=NP, n_boot=B, pair=np.array([REF_A, REF_B]))
pd.DataFrame(rows, columns=["model", "class", "recall", "precision", "f1", "f1_ci_low", "f1_ci_high",
                            "not_different_from_best"]).to_csv(out / "fig7_v2_stats.csv", index=False)
print("patches", NP, "boot", B, "| support", support.astype(int), "| best", best_cls, best_mac)
for m in order:
    mf, lo, hi, _ = ps.value(S, m, "ON")
    print(f"{m:26s} macro {M[m]['macro'][0]:.3f} boot CI {ci(M[m]['macro'])[0]:.3f}-{ci(M[m]['macro'])[1]:.3f} | table CI {lo:.3f}-{hi:.3f}")
print("diff (pp) AE-S2 XGB:\n", np.round(diff[0], 1), "\nsig:\n", sig.astype(int))
