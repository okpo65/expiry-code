"""E3 certification: split-conformal q_alpha(k) calibrated on 2014Q1-2015Q2
issuance transitions, held-out coverage on 2015Q3-2016Q4 (time-ordered,
generator-agnostic: pooled over the 4-generator portfolio)."""
import json

import numpy as np
import pandas as pd

from common import RESULTS
from expiry.metrics import conformal_quantile, coverage

CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
KS = list(range(1, 9))
ALPHAS = [0.05, 0.1, 0.2]

rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
rec = rec[rec["ok"]]
cal = rec[rec["j"].isin(CAL_JS)]
test = rec[rec["j"].isin(TEST_JS)]

out = {"experiment": "E3", "cal_n": len(cal), "test_n": len(test),
       "alphas": {}}
for alpha in ALPHAS:
    per_k = {}
    for k in KS:
        col = f"Vreg_{k}"
        c = cal.dropna(subset=[col])
        t = test.dropna(subset=[col])
        if len(c) < 50 or len(t) < 50:
            continue
        q = conformal_quantile(c["margin"].to_numpy(),
                               (c[col] == 0).to_numpy(), alpha)
        cov = coverage(t["margin"].to_numpy(), t[col].to_numpy(), q)
        # per-generator coverage (generator-agnostic check)
        cov["per_generator"] = {
            g: coverage(gg["margin"].to_numpy(), gg[col].to_numpy(), q)["coverage"]
            for g, gg in t.groupby("generator")}
        per_k[k] = {kk: (round(v, 4) if isinstance(v, float) else v)
                    for kk, v in cov.items()}
    out["alphas"][alpha] = per_k

(RESULTS / "e3_lc.json").write_text(json.dumps(out, indent=2))
for alpha in ALPHAS:
    print(f"alpha={alpha} (target coverage {1-alpha:.0%})")
    for k, v in out["alphas"][alpha].items():
        print(f"  k={k}: q={v['q']:.4f} coverage={v['coverage']} "
              f"cert_rate={v['cert_rate']} base={v['base_validity']}")
