"""E4 EXPIRY-aware generation: margin >= q_alpha(k*) constrained greedy vs
ROAR-proxy rho sweep -> cost-longevity frontier on held-out issuance quarters."""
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
e3 = json.loads((RESULTS / "e3_lc.json").read_text())
q_of_k = {int(k): v["q"] for k, v in e3["alphas"][str(ALPHA)].items()}
print("conformal q_0.1(k):", q_of_k, flush=True)

spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

# arms: standard tweak, EXPIRY tweak certified for k*=2/4/8, ROAR rho sweep
ARMS = [("tweak_std", "tweak", 0.0, {}),
        ("expiry_k2", "tweak", q_of_k.get(2, 0.0), {}),
        ("expiry_k4", "tweak", q_of_k.get(4, 0.0), {}),
        ("expiry_k8", "tweak", q_of_k.get(8, 0.0), {}),
        ("roar_r05", "roar", 0.0, {"rho": 0.05}),
        ("roar_r10", "roar", 0.0, {"rho": 0.10}),
        ("roar_r20", "roar", 0.0, {"rho": 0.20})]

records = []
for j in TEST_JS:
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    for name, kind, tm, kw in ARMS:
        res = run_portfolio([kind], models, j, X0, ctx, ks_j,
                            target_margins={kind: tm}, gen_kw={kind: kw})
        for r in flatten_records(res, j, ks_j):
            r["arm"] = name
            records.append(r)
    print(f"[{qlabel(j)}] done ({time.time()-t0:.0f}s)", flush=True)

rec = pd.DataFrame(records)
rec.to_parquet(RESULTS / "e4_lc_records.parquet")

okr = rec[rec["ok"]]
base_cost = okr[okr["arm"] == "tweak_std"]["cost"].median()
tab = []
for arm, g in okr.groupby("arm"):
    row = {"arm": arm, "n_ok": len(g),
           "fail_rate": round(1 - rec[rec.arm == arm]["ok"].mean(), 4),
           "median_cost": round(g["cost"].median(), 3),
           "cost_increase_pct": round(100 * (g["cost"].median() / base_cost - 1), 1)}
    for k in (2, 4, 8):
        col = f"Vreg_{k}"
        if col in g:
            row[f"valid@{k}"] = round(g[col].mean(), 4)
    tab.append(row)
tab = pd.DataFrame(tab).sort_values("median_cost")
tab.to_csv(RESULTS / "e4_lc_frontier.csv", index=False)
print(tab.to_string(index=False), flush=True)
(RESULTS / "e4_lc.json").write_text(json.dumps(
    {"experiment": "E4", "alpha": ALPHA, "q_of_k": q_of_k,
     "table": tab.to_dict(orient="records"),
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E4 done in {time.time()-t0:.0f}s", flush=True)
