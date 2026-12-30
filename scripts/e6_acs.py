"""E6 generality + E3-stress on ACS (yearly transitions, CA + TX):
(a) survival curves under the baseline yearly regime (tweak+nice portfolio),
(b) conformal coverage: calibrate on calm pre-COVID transitions
    (issuance 2015-2017), test on calm 2018 vs COVID-crossing pairs
    (issuance 2019, k crossing 2020->2021) - the regime-break stress."""
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence, flatten_records
from expiry.acs import acs_spec, load_stream
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.metrics import conformal_quantile, coverage
from expiry.retrain import Regime

N = 300
SEED = 42
KS = [1, 2, 3, 4]
KINDS = ["tweak", "nice"]
ALPHA = 0.1

t0 = time.time()
spec = acs_spec()
out_all = {}
for state in ["CA", "TX"]:
    print(f"=== {state} ===", flush=True)
    stream = load_stream(state=state, max_rows=40000, seed=SEED)
    deploy = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
    regime = Regime(cadence=1, window="sliding4", cutoff="rate",
                    maturity_lag=0)
    models = cached_sequence(f"acs_{state}", stream, spec, regime, deploy,
                             SEED)
    records = []
    for j in [2015, 2016, 2017, 2018, 2019]:
        ks_j = [k for k in KS if j + k <= 2023 and j + k != 2020]
        X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
        records += flatten_records(res, j, ks_j)
        print(f"[{state} {j}] done ({time.time()-t0:.0f}s)", flush=True)
    rec = pd.DataFrame(records)
    rec.to_parquet(RESULTS / f"e6_acs_{state}_records.parquet")
    okr = rec[rec["ok"]]

    surv = {}
    for g, gg in okr.groupby("generator"):
        surv[g] = {f"I@{k}": round(1 - gg[f"Vreg_{k}"].mean(), 4)
                   for k in KS if f"Vreg_{k}" in gg
                   and gg[f"Vreg_{k}"].notna().sum() > 50}

    # conformal: calibrate on calm transitions (issuance 2015-2017,
    # j+k <= 2019), test calm (issuance 2018, j+k=2019) vs COVID-crossing
    # (issuance 2019, j+k in 2021+)
    cal = okr[(okr["j"] <= 2017)]
    stress = {}
    for k in KS:
        col = f"Vreg_{k}"
        c = cal.dropna(subset=[col])
        c = c[c["j"] + k <= 2019]
        if len(c) < 50:
            continue
        q = conformal_quantile(c["margin"].to_numpy(),
                               (c[col] == 0).to_numpy(), ALPHA)
        calm = okr[(okr["j"] == 2018) & (okr["j"] + k <= 2019)].dropna(subset=[col])
        cross = okr[(okr["j"] == 2019)].dropna(subset=[col])
        entry = {"q": round(q, 4)}
        if len(calm) > 50:
            entry["calm_coverage"] = round(
                coverage(calm["margin"].to_numpy(), calm[col].to_numpy(),
                         q)["coverage"], 4)
        if len(cross) > 50:
            entry["covid_coverage"] = round(
                coverage(cross["margin"].to_numpy(), cross[col].to_numpy(),
                         q)["coverage"], 4)
        stress[k] = entry
    out_all[state] = {"invalidation": surv, "conformal_stress": stress,
                      "n_records": len(rec)}
    print(json.dumps(out_all[state], indent=2), flush=True)

(RESULTS / "e6_acs.json").write_text(json.dumps(
    {"experiment": "E6", "alpha": ALPHA, "states": out_all,
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E6 done in {time.time()-t0:.0f}s", flush=True)
