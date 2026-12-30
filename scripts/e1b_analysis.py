"""E1b: secondary analyses of the E1 records (no recourse regeneration).

  1. policy share    - share of experienced invalidation (V_reg) that is not
                       explained by model movement alone (V_fix), per generator
  2. cluster CIs     - 90% bootstrap CIs on I@k, resampling issuance quarters
  3. margin signal   - AUC(margin -> valid at k), survival at k=8 by margin
                       decile, Spearman(margin, valid at k=1) on the
                       calibration quarters, median margin per generator
  4. per generator   - out-of-time coverage of the pooled thresholds, for
                       per-k split conformal and the risk-controlled rule

Run e1_lc.py first. Output: results/e1b_analysis.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata

from common import RESULTS
from expiry.metrics import conformal_quantile

KS = list(range(1, 9))
CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
ALPHA = 0.1
B = 2000
SEED = 0

rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
rec = rec[rec["ok"]].copy()
for k in KS:
    rec[f"Sthru_{k}"] = rec[[f"Vreg_{i}" for i in range(1, k + 1)]].min(
        axis=1, skipna=False)
cal = rec[rec["j"].isin(CAL_JS)]
test = rec[rec["j"].isin(TEST_JS)]


def auc(score, y):
    r, n1 = rankdata(score), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def rcps_q(c, col):
    """Smallest margin threshold whose Clopper-Pearson bound is <= alpha."""
    mu, inv = c["margin"].to_numpy(), (c[col] == 0).to_numpy()
    for q in np.quantile(mu, np.linspace(0, 0.99, 200)):
        sel = mu >= q
        n, x = int(sel.sum()), int(inv[sel].sum())
        if n < 30:
            break
        if x < n and beta_dist.ppf(0.95, x + 1, n - x) <= ALPHA:
            return float(q)
    return float("inf")


def cluster_ci(g, col):
    """90% percentile CI on 1 - mean(col), resampling issuance quarters."""
    a = g.groupby("j")[col].agg(["sum", "count"]).to_numpy(float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), (B, len(a)))
    inv = 1 - a[idx, 0].sum(axis=1) / a[idx, 1].sum(axis=1)
    return [round(float(v), 4) for v in np.quantile(inv, [0.05, 0.95])]


out = {"experiment": "E1b", "policy_share": {}, "invalidation_ci90": {},
       "margin": {}, "per_generator_coverage": {}}

for gen, g in rec.groupby("generator"):
    out["policy_share"][gen] = {
        k: round(float((g[f"Vfix_{k}"].mean() - g[f"Vreg_{k}"].mean())
                       / (1 - g[f"Vreg_{k}"].mean())), 4) for k in KS}
    out["invalidation_ci90"][gen] = {
        k: {"I": round(float(1 - g[f"Vreg_{k}"].mean()), 4),
            "ci90": cluster_ci(g, f"Vreg_{k}")} for k in KS}

decile = pd.qcut(rec["margin"], 10, labels=False)
out["margin"] = {
    "median_by_generator":
        rec.groupby("generator")["margin"].median().round(4).to_dict(),
    "auc_valid_at_k": {k: round(float(auc(
        rec["margin"].to_numpy(), rec[f"Vreg_{k}"].to_numpy())), 4)
        for k in KS},
    "survival_at_8_by_decile":
        rec.groupby(decile)["Vreg_8"].mean().round(4).tolist(),
    "spearman_margin_valid1_cal":
        round(float(cal["margin"].corr(cal["Vreg_1"], method="spearman")), 4)}

for name, col in (("per_k_conformal", "Vreg"), ("risk_controlled", "Sthru")):
    out["per_generator_coverage"][name] = {}
    for k in (1, 4, 8):
        c = f"{col}_{k}"
        q = (conformal_quantile(cal["margin"], cal[c] == 0, ALPHA)
             if name == "per_k_conformal" else rcps_q(cal, c))
        cert = test[test["margin"] >= q]
        cell = {"q": round(q, 4),
                "pooled": round(float(cert[c].mean()), 4)}
        for gen, g in test.groupby("generator"):
            s = g[g["margin"] >= q]
            cell[gen] = {"coverage": round(float(s[c].mean()), 4)
                         if len(s) else None, "n_cert": len(s),
                         "cert_rate": round(len(s) / len(g), 4)}
        out["per_generator_coverage"][name][k] = cell

(RESULTS / "e1b_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
