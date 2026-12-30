"""E3d: transition-level cluster bootstrap CIs for Table 3 (tab:coverage).

Recomputes every Table 3 cell (through-k survival coverage, alpha=0.1, cal 2014Q1-2015Q2, test
2015Q3-2016Q4, generator-pooled) from the cached e1_lc_records.parquet -- no
retraining, no recourse regeneration -- and attaches:

  * cluster bootstrap 95% percentile CI, B=2000, resampling ISSUANCE QUARTERS
    (= realized transition clusters) with replacement and re-pooling the
    certified instances of the sampled clusters (size-weighted, unlike the
    quarter-mean bootstrap in e3b which weights quarters equally);
  * number of clusters (test issuance quarters with >=1 certified point);
  * ICC (one-way ANOVA / ANOVA-moments estimator on the binary coverage
    indicator over certified instances), design effect
    DEFF = 1 + (m0 - 1) * ICC with m0 the ANOVA-effective mean cluster size,
    and n_eff = n_cert / DEFF.

Rows: survival_vanilla (per-k split conformal under through-k semantics; which
collapses at k=8) and survival_rcps (risk-controlled, the proposed rule).
Table 3 shows k=1,4,8; we compute k=1..8 because the text cites the
full range. Extra (not in Table 3, cited in the text): vanilla coverage under
its own per-k semantics.

Read-only on caches; writes only results/e3d_cluster_ci.json.
Run: cd scripts && python e3d_cluster_ci.py
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS

CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
KS = list(range(1, 9))
TABLE3_KS = (1, 4, 8)
ALPHA = 0.1
TARGET = 1 - ALPHA
B = 2000
SEED = 3407

rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
rec = rec[rec["ok"]].copy()

# survival validity: valid through k (all horizons <= k); skipna=False, so rows
# with any missing horizon do not count as survived.
for k in KS:
    cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
    rec[f"Sthru_{k}"] = rec[cols].min(axis=1, skipna=False)

cal = rec[rec["j"].isin(CAL_JS)]
test = rec[rec["j"].isin(TEST_JS)]


# ---- thresholds: identical to e3b_lc.py ------------------------------------
def vanilla_q(c: pd.DataFrame, col: str, alpha: float) -> float:
    mu = c.loc[c[col] == 0, "margin"].to_numpy()
    n = len(mu)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((1 - alpha) * (n + 1)) / n)
    return float(np.quantile(mu, level, method="higher"))


def rcps_q(c: pd.DataFrame, col: str, alpha: float) -> float:
    mu = c["margin"].to_numpy()
    inv = (c[col] == 0).to_numpy()
    for q in np.quantile(mu, np.linspace(0, 0.99, 200)):
        sel = mu >= q
        n = int(sel.sum())
        if n < 30:
            break
        x = int(inv[sel].sum())
        ub = beta_dist.ppf(0.95, x + 1, n - x) if x < n else 1.0
        if ub <= alpha:
            return float(q)
    return float("inf")


# ---- cluster machinery ------------------------------------------------------
def icc_anova(groups: list[np.ndarray]) -> dict:
    """One-way ANOVA ICC on binary indicators; m0 = ANOVA-effective cluster
    size; DEFF = 1 + (m0-1)*ICC (clamped at ICC>=0); n_eff = n/DEFF."""
    groups = [g for g in groups if len(g) > 0]
    J = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    n = ns.sum()
    if J < 2 or n <= J:
        return {"icc": None, "m0": None, "deff": 1.0, "n_eff": float(n)}
    grand = np.concatenate(groups).mean()
    ssb = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
    ssw = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    msb = ssb / (J - 1)
    msw = ssw / (n - J)
    m0 = (n - (ns ** 2).sum() / n) / (J - 1)
    denom = msb + (m0 - 1) * msw
    icc = 0.0 if denom <= 0 else max(0.0, (msb - msw) / denom)
    deff = 1.0 + (m0 - 1) * icc
    return {"icc": round(icc, 4), "m0": round(float(m0), 1),
            "deff": round(deff, 3), "n_eff": round(float(n) / deff, 1)}


def cluster_cell(t: pd.DataFrame, col: str, q: float, seed: int) -> dict:
    """Point coverage + cluster bootstrap 95% CI over issuance quarters."""
    groups = []  # per-quarter arrays of coverage indicators (certified only)
    for _, g in t.groupby("j", sort=True):
        ind = g.loc[g["margin"] >= q, col].to_numpy(dtype=float)
        if len(ind):
            groups.append(ind)
    n_cert = int(sum(len(g) for g in groups))
    if n_cert == 0:
        return {"coverage": None}
    pooled = np.concatenate(groups)
    per_q_cov = [float(g.mean()) for g in groups]
    J = len(groups)
    rng = np.random.default_rng(seed)
    sizes = np.array([len(g) for g in groups])
    sums = np.array([g.sum() for g in groups])
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, J, J)  # resample quarters with replacement
        boots[b] = sums[idx].sum() / sizes[idx].sum()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    out = {"coverage": round(float(pooled.mean()), 4),
           "cert_n": n_cert,
           "cert_rate": round(n_cert / len(t), 4),
           "n_clusters": J,
           "per_quarter_cov": [round(c, 4) for c in per_q_cov],
           "per_quarter_min": round(min(per_q_cov), 4),
           "ci95_cluster": [round(float(lo), 4), round(float(hi), 4)],
           "excludes_target_below": bool(hi < TARGET),   # significantly < 90%
           "excludes_target_above": bool(lo > TARGET)}   # significantly >= 90%
    out.update(icc_anova(groups))
    return out


out = {"experiment": "E3d",
       "purpose": "cluster bootstrap 95% CIs for Table 3 (tab:coverage)",
       "alpha": ALPHA, "target_coverage": TARGET, "B": B, "seed": SEED,
       "cluster_unit": "issuance quarter j (realized transition cluster)",
       "n_eff_note": ("n_eff = n_cert / DEFF, DEFF = 1 + (m0-1)*ICC; ICC via "
                      "one-way ANOVA moments on the binary coverage indicator "
                      "over certified test instances; m0 = ANOVA-effective "
                      "mean cluster size"),
       "cal_window": "2014Q1-2015Q2", "test_window": "2015Q3-2016Q4",
       "cal_n": len(cal), "test_n": len(test),
       "table3_cells": {}, "all_k": {}, "extra_perk_vanilla": {}}

for row, qfun in (("survival_vanilla", vanilla_q), ("survival_rcps", rcps_q)):
    for k in KS:
        col = f"Sthru_{k}"
        c = cal.dropna(subset=[col])
        t = test.dropna(subset=[col])
        q = qfun(c, col, ALPHA)
        cell = cluster_cell(t, col, q, seed=SEED + 100 * k
                            + (0 if row == "survival_vanilla" else 1))
        cell["q"] = round(q, 4)
        out["all_k"].setdefault(row, {})[k] = cell
        if k in TABLE3_KS:
            out["table3_cells"][f"{row}_k{k}"] = cell

# prose-cited extra: vanilla under its own per-k semantics
for k in TABLE3_KS:
    col = f"Vreg_{k}"
    c = cal.dropna(subset=[col])
    t = test.dropna(subset=[col])
    q = vanilla_q(c, col, ALPHA)
    cell = cluster_cell(t, col, q, seed=SEED + 100 * k + 2)
    cell["q"] = round(q, 4)
    out["extra_perk_vanilla"][k] = cell

# ---- headline answers (the two sentences that matter) -----------------------
v8 = out["all_k"]["survival_vanilla"][8]
r8 = out["all_k"]["survival_rcps"][8]
rcps_range = [out["all_k"]["survival_rcps"][k] for k in KS]
out["headlines"] = {
    "vanilla_k8_failure_significant": {
        "coverage": v8["coverage"], "ci95": v8["ci95_cluster"],
        "upper_bound_below_90": v8["excludes_target_below"],
        "sentence": (f"Vanilla through-k coverage at k=8 is "
                     f"{v8['coverage']:.1%} with cluster 95% CI "
                     f"[{v8['ci95_cluster'][0]:.1%}, {v8['ci95_cluster'][1]:.1%}]"
                     + ("; the upper bound is below the 90% target, so the "
                        "failure is significant at the transition level."
                        if v8["excludes_target_below"] else
                        "; the CI reaches the 90% target -- the failure is "
                        "NOT significant at the transition level."))},
    "rcps_k8_target_attained": {
        "coverage": r8["coverage"], "ci95": r8["ci95_cluster"],
        "lower_bound_above_90": r8["excludes_target_above"],
        "sentence": (f"RCPS through-k coverage at k=8 is {r8['coverage']:.1%} "
                     f"with cluster 95% CI [{r8['ci95_cluster'][0]:.1%}, "
                     f"{r8['ci95_cluster'][1]:.1%}]"
                     + ("; the lower bound exceeds 90%, so attainment of the "
                        "target is significant."
                        if r8["excludes_target_above"] else
                        "; the CI includes 90%, so the point estimate alone "
                        "does not certify attainment (consistent with the "
                        "guarantee, which is on calibration risk)."))},
    "rcps_min_ci_lower_all_k": round(
        min(c["ci95_cluster"][0] for c in rcps_range), 4),
}

(RESULTS / "e3d_cluster_ci.json").write_text(json.dumps(out, indent=2))

print(f"E3d cluster bootstrap (B={B}, 95% percentile, clusters = issuance "
      f"quarters)\ncal n={len(cal)}  test n={len(test)}\n")
hdr = (f"{'row':<18}{'k':>2} {'cov':>7} {'95% CI':>18} {'q':>7} "
       f"{'nCert':>6} {'J':>2} {'ICC':>6} {'DEFF':>6} {'n_eff':>7} {'minQ':>7}")
print(hdr)
for row in ("survival_vanilla", "survival_rcps"):
    for k in KS:
        c = out["all_k"][row][k]
        print(f"{row:<18}{k:>2} {c['coverage']:>7.4f} "
              f"[{c['ci95_cluster'][0]:.4f}, {c['ci95_cluster'][1]:.4f}] "
              f"{c['q']:>7.4f} {c['cert_n']:>6} {c['n_clusters']:>2} "
              f"{str(c['icc']):>6} {c['deff']:>6} {c['n_eff']:>7} "
              f"{c['per_quarter_min']:>7.4f}")
print("\nextra: vanilla per-k semantics (prose)")
for k in TABLE3_KS:
    c = out["extra_perk_vanilla"][k]
    print(f"{'perk_vanilla':<18}{k:>2} {c['coverage']:>7.4f} "
          f"[{c['ci95_cluster'][0]:.4f}, {c['ci95_cluster'][1]:.4f}] "
          f"{c['q']:>7.4f} {c['cert_n']:>6} {c['n_clusters']:>2} "
          f"{str(c['icc']):>6} {c['deff']:>6} {c['n_eff']:>7}")
print("\nHEADLINES")
print("1.", out["headlines"]["vanilla_k8_failure_significant"]["sentence"])
print("2.", out["headlines"]["rcps_k8_target_attained"]["sentence"])
print("min RCPS CI lower bound over k=1..8:",
      out["headlines"]["rcps_min_ci_lower_all_k"])
