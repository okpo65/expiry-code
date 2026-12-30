"""E3b: drift-aware certification.

Recomputed purely from e1_lc_records.parquet (no recourse regeneration):
  1. vanilla   — per-k split conformal (E3 rule) -> demoted to ablation
  2. weighted  — recency-weighted conformal (Barber et al. 2023 style):
                 calibration invalid-margins weighted by gamma^(age in quarters)
                 per test issuance quarter, conservative weighted quantile
  3. rcps      — risk-controlling threshold: smallest q whose calibration
                 Clopper-Pearson upper bound on P(invalid | margin >= q) <= alpha
  4. expiry_dates — monotonized q(k) -> certificate T_hat = max{k: mu >= q(k)};
                 evaluated on *survival* validity (valid through k, not just at k)
Reported with transition-level effective sample size + per-quarter cluster bootstrap
CIs on coverage (instances sharing a transition are not independent).
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS

CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
KS = list(range(1, 9))
ALPHA = 0.1
GAMMA = 0.8  # recency decay per quarter (weighted conformal)

rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
rec = rec[rec["ok"]].copy()

# survival validity: valid through k (all horizons <= k)
for k in KS:
    cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
    rec[f"Sthru_{k}"] = rec[cols].min(axis=1)

cal = rec[rec["j"].isin(CAL_JS)]
test = rec[rec["j"].isin(TEST_JS)]


def vanilla_q(c: pd.DataFrame, col: str, alpha: float) -> float:
    mu = c.loc[c[col] == 0, "margin"].to_numpy()
    n = len(mu)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((1 - alpha) * (n + 1)) / n)
    return float(np.quantile(mu, level, method="higher"))


def weighted_q(c: pd.DataFrame, col: str, alpha: float, j_test: int) -> float:
    """Conservative weighted quantile of invalid margins, recency weights
    gamma^(j_test - j_cal); +1-style mass at +inf (Barber et al. 2023)."""
    d = c[c[col] == 0]
    if len(d) == 0:
        return 0.0
    mu = d["margin"].to_numpy()
    w = GAMMA ** (j_test - d["j"].to_numpy())
    order = np.argsort(mu)
    mu, w = mu[order], w[order]
    wsum = w.sum() + w.max()          # extra mass at +inf (conservative)
    cum = np.cumsum(w) / wsum
    idx = np.searchsorted(cum, 1 - alpha, side="left")
    return float(mu[min(idx, len(mu) - 1)]) if idx < len(mu) else float(mu[-1])


def rcps_q(c: pd.DataFrame, col: str, alpha: float) -> float:
    """Smallest q on a grid s.t. Clopper-Pearson UB(P(invalid | mu>=q)) <= alpha."""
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


def eval_cov(t: pd.DataFrame, col: str, qmap) -> dict:
    """qmap: scalar or {j: q}. Returns pooled + per-quarter cluster stats."""
    per_q, sels = {}, []
    for j, g in t.groupby("j"):
        q = qmap[j] if isinstance(qmap, dict) else qmap
        sel = g["margin"] >= q
        if sel.sum() == 0:
            continue
        per_q[int(j)] = float(g.loc[sel, col].mean())
        sels.append(g[sel])
    if not sels:
        return {"coverage": float("nan"), "cert_rate": 0.0}
    pooled = pd.concat(sels)
    covs = np.array(list(per_q.values()))
    rng = np.random.default_rng(0)
    boots = [np.mean(rng.choice(covs, len(covs))) for _ in range(2000)]
    return {"coverage": round(float(pooled[col].mean()), 4),
            "cert_rate": round(len(pooled) / len(t), 4),
            "n_transitions": len(per_q),
            "per_quarter_min": round(float(covs.min()), 4),
            "cluster_ci90": [round(float(np.quantile(boots, q)), 4)
                             for q in (0.05, 0.95)]}


out = {"experiment": "E3b", "alpha": ALPHA, "gamma": GAMMA,
       "cal_n": len(cal), "test_n": len(test),
       "n_cal_transitions": int(cal.groupby(["j"]).ngroups) * len(KS),
       "methods": {}}

for name in ("vanilla", "weighted", "rcps"):
    per_k = {}
    for k in KS:
        col = f"Vreg_{k}"
        c = cal.dropna(subset=[col])
        t = test.dropna(subset=[col])
        if name == "vanilla":
            qmap = vanilla_q(c, col, ALPHA)
        elif name == "weighted":
            qmap = {j: weighted_q(c, col, ALPHA, j) for j in TEST_JS}
        else:
            qmap = rcps_q(c, col, ALPHA)
        r = eval_cov(t, col, qmap)
        r["q"] = (round(float(np.mean(list(qmap.values()))), 4)
                  if isinstance(qmap, dict) else round(qmap, 4))
        per_k[k] = r
    out["methods"][name] = per_k

# marginal coverage under SURVIVAL semantics (valid through k, mu >= q(k))
for name in ("vanilla", "rcps"):
    per_k = {}
    for k in KS:
        col = f"Sthru_{k}"
        c = cal.dropna(subset=[col])
        t = test.dropna(subset=[col])
        qmap = vanilla_q(c, col, ALPHA) if name == "vanilla" else rcps_q(c, col, ALPHA)
        r = eval_cov(t, col, qmap)
        r["q"] = round(qmap, 4)
        per_k[k] = r
    out["methods"][f"survival_{name}"] = per_k

# ---- conformal expiry dates (survival semantics, monotone q) ----------------
for name in ("vanilla", "weighted"):
    qs = {}
    for k in KS:
        col = f"Sthru_{k}"
        c = cal.dropna(subset=[col])
        if name == "vanilla":
            qs[k] = vanilla_q(c, col, ALPHA)
        else:
            qs[k] = float(np.mean([weighted_q(c, col, ALPHA, j)
                                   for j in TEST_JS]))
    # enforce q nondecreasing in k (longer promise needs no smaller margin)
    mono, cur = {}, 0.0
    for k in KS:
        cur = max(cur, qs[k])
        mono[k] = cur
    t = test.dropna(subset=[f"Sthru_{k}" for k in KS])
    mu = t["margin"].to_numpy()
    That = np.zeros(len(t), dtype=int)
    for k in KS:
        That[mu >= mono[k]] = k
    viol, ncert = [], int((That > 0).sum())
    for k in KS:
        m = That == k
        if m.sum() == 0:
            continue
        viol.append(float((t.loc[m, f"Sthru_{k}"] == 0).mean()) * m.sum())
    out["methods"][f"expiry_dates_{name}"] = {
        "q_monotone": {k: round(v, 4) for k, v in mono.items()},
        "cert_rate": round(ncert / len(t), 4),
        "mean_expiry_q": round(float(That[That > 0].mean()), 2),
        "violation_rate": round(sum(viol) / max(ncert, 1), 4),
        "target": ALPHA}

(RESULTS / "e3b_lc.json").write_text(json.dumps(out, indent=2))
for name, per_k in out["methods"].items():
    print(f"== {name} ==")
    if name.startswith("expiry_dates"):
        print("  ", per_k)
        continue
    for k, v in per_k.items():
        print(f"  k={k}: q={v['q']} cov={v['coverage']} "
              f"cert={v['cert_rate']} ci90={v.get('cluster_ci90')} "
              f"minQ={v.get('per_quarter_min')}")
