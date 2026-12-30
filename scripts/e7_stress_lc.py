"""E7: LC post-shock stress split.

Lending Club's May-2016 governance scandal halved originations and tightened
underwriting — a real regime shock inside the anchor stream. This script
(1) extends E1 generation to issuance 2017Q1-2017Q4 (models cached to 2018Q4;
    horizons shrink to k<=4 at 2017Q4), reusing the e1_parts caching scheme,
(2) evaluates the paper's risk-controlled survival certificates, calibrated on
    2014Q1-2015Q2 exactly as in E3b, on the post-shock window 2016Q1-2017Q4,
    with per-quarter coverage and cluster bootstrap CIs.
Label-maturity caveat: with a 12q maturity lag the vintage
deterioration reaches TRAINING data only later; the shock enters through the
applicant pool and the approval-rate cutoff.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime

N = 300
SEED = 42
NEW_JS = list(range(2017 * 4 + 0, 2017 * 4 + 3 + 1))   # 2017Q1..2017Q4
OLD_JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))   # existing e1 parts
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
KINDS = ["dice", "tweak", "nice", "roar"]
ALPHA = 0.1
CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))    # 2014Q1..2015Q2
STRESS_JS = list(range(2016 * 4 + 0, 2017 * 4 + 3 + 1)) # 2016Q1..2017Q4

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)
PARTS = RESULTS / "e1_parts"

# ---- (1) extend generation to 2017 issuance ---------------------------------
for j in NEW_JS:
    part = PARTS / f"e1_j{j}.parquet"
    if part.exists():
        print(f"[{qlabel(j)}] cached, skipping", flush=True)
        continue
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
    pd.DataFrame(flatten_records(res, j, ks_j)).to_parquet(part)
    print(f"[{qlabel(j)}] generated ({time.time()-t0:.0f}s)", flush=True)

rec = pd.concat([pd.read_parquet(PARTS / f"e1_j{j}.parquet")
                 for j in OLD_JS + NEW_JS], ignore_index=True)
rec.to_parquet(RESULTS / "e1ext_lc_records.parquet")
rec = rec[rec["ok"]].copy()
for k in KS:
    cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
    rec[f"Sthru_{k}"] = rec[cols].min(axis=1, skipna=False)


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


def eval_cov(t: pd.DataFrame, col: str, q: float) -> dict:
    per_q, sels = {}, []
    for j, g in t.groupby("j"):
        sel = g["margin"] >= q
        if sel.sum() == 0:
            continue
        per_q[int(j)] = float(g.loc[sel, col].mean())
        sels.append(g[sel])
    if not sels:
        return {"coverage": None, "cert_rate": 0.0}
    pooled = pd.concat(sels)
    covs = np.array(list(per_q.values()))
    rng = np.random.default_rng(0)
    boots = [np.mean(rng.choice(covs, len(covs))) for _ in range(2000)]
    return {"coverage": round(float(pooled[col].mean()), 4),
            "cert_rate": round(len(pooled) / len(t), 4),
            "n_certified": len(pooled),
            "per_quarter": {qlabel(j): round(v, 4) for j, v in per_q.items()},
            "per_quarter_min": round(float(covs.min()), 4),
            "cluster_ci90": [round(float(np.quantile(boots, p)), 4)
                             for p in (0.05, 0.95)]}


# ---- (2) certificates calibrated 2014Q1-2015Q2, evaluated post-shock --------
cal = rec[rec["j"].isin(CAL_JS)]
out = {"experiment": "E7-stress", "alpha": ALPHA, "cal": "2014Q1-2015Q2",
       "windows": {}}
for wname, wjs in {"paper_test_2015Q3_2016Q4":
                       list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1)),
                   "stress_2016Q1_2017Q4": STRESS_JS,
                   "post_scandal_2016Q3_2017Q4":
                       list(range(2016 * 4 + 2, 2017 * 4 + 3 + 1))}.items():
    per_k = {}
    for k in KS:
        col = f"Sthru_{k}"
        c = cal.dropna(subset=[col])
        t = rec[rec["j"].isin(wjs)].dropna(subset=[col])
        if len(t) == 0:
            continue
        q = rcps_q(c, col, ALPHA)
        r = eval_cov(t, col, q)
        r["q"] = round(q, 4)
        per_k[k] = r
    out["windows"][wname] = per_k
    print(f"== {wname} ==", flush=True)
    for k, v in per_k.items():
        print(f"  k={k}: q={v['q']} cov={v['coverage']} "
              f"cert={v['cert_rate']} minQ={v.get('per_quarter_min')} "
              f"ci90={v.get('cluster_ci90')}", flush=True)

# context: how hard did the applicant pool / cutoff move?
taus = {qlabel(j): round(models[j].tau, 4) for j in OLD_JS + NEW_JS}
out["deployed_tau_by_quarter"] = taus
out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "e7_stress_lc.json").write_text(json.dumps(out, indent=2))
print(f"E7 done in {time.time()-t0:.0f}s", flush=True)
