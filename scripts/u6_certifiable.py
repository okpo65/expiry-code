"""U6: certifiable-recourse coverage — for what fraction of denied applicants
does a k*-certified recourse EXIST, and at what cost?

The certificate is not a
filter over existing recourse but a price schedule for generation. Arms: greedy
tweak constrained to margin >= q_rcps_survival(k*) for k* in {2,4,8}, where q is
the risk-controlled survival threshold of E3b (the paper's proposed rule).
Metrics per arm: attainability (ok & margin clears q), median cost, cost ratio
vs unconstrained tweak, and measured survival THROUGH k* of the generated
points (at-threshold generation concentrates margin at q, so
this is not guaranteed to equal 1-alpha; see E9).
"""
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime

N = 300
SEED = 42
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
ALPHA = 0.1

t0 = time.time()
e3b = json.loads((RESULTS / "e3b_lc.json").read_text())
q_rcps = {int(k): v["q"] for k, v in e3b["methods"]["survival_rcps"].items()}
print("rcps survival q(k):", q_rcps, flush=True)

spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

ARMS = [("tweak_std", 0.0)] + [(f"rcps_k{k}", q_rcps[k]) for k in (2, 4, 8)]

records = []
for j in TEST_JS:
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    for name, tm in ARMS:
        res = run_portfolio(["tweak"], models, j, X0, ctx, ks_j,
                            target_margins={"tweak": tm})
        for r in flatten_records(res, j, ks_j):
            r["arm"] = name
            records.append(r)
    print(f"[{qlabel(j)}] done ({time.time()-t0:.0f}s)", flush=True)

rec = pd.DataFrame(records)
rec.to_parquet(RESULTS / "u6_certifiable_records.parquet")

n_total = int((rec["arm"] == "tweak_std").sum())
base_cost = rec[(rec.arm == "tweak_std") & rec.ok]["cost"].median()
out = {"experiment": "U6", "alpha": ALPHA, "q_rcps": q_rcps,
       "n_applicants": n_total, "base_median_cost": round(float(base_cost), 3),
       "arms": {}}
for name, tm in ARMS:
    g = rec[rec.arm == name]
    ok = g[g.ok].copy()
    certified = ok[ok["margin"] >= tm - 1e-9]
    kstar = int(name.split("_k")[1]) if name.startswith("rcps") else None
    row = {"target_q": tm,
           "gen_ok_rate": round(float(g.ok.mean()), 4),
           "attainability": round(len(certified) / len(g), 4),
           "median_cost": round(float(ok["cost"].median()), 3),
           "cost_ratio_vs_std": round(float(ok["cost"].median() / base_cost), 2)}
    if kstar:
        cols = [f"Vreg_{kk}" for kk in range(1, kstar + 1)]
        sthru = certified[cols].min(axis=1, skipna=False)
        row[f"survival_through_{kstar}"] = round(float(sthru.mean()), 4)
        # per-quarter cluster spread
        pq = certified.assign(s=sthru).groupby("j")["s"].mean()
        row["per_quarter_min"] = round(float(pq.min()), 4)
    out["arms"][name] = row
    print(name, row, flush=True)

out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "u6_certifiable.json").write_text(json.dumps(out, indent=2))
print(f"U6 done in {time.time()-t0:.0f}s", flush=True)
