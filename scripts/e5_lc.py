"""E5 reason-code expiry: SHAP top-3 churn (Jaccard@k) on rejected applicants
+ temporal responsiveness decay TR_f(k) per actionable feature."""
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence
from expiry.harness import make_ctx, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.metrics import jaccard_topk, reason_topk, temporal_responsiveness
from expiry.retrain import Regime

N = 300
SEED = 42
JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

jac = {k: [] for k in KS}
for j in JS:
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    codes_j = reason_topk(models[j].model, X0, spec, k=3)
    for k in KS:
        if j + k > DEPLOY[-1]:
            continue
        codes_k = reason_topk(models[j + k].model, X0, spec, k=3)
        jac[k].append(jaccard_topk(codes_j, codes_k))
jac_curve = {k: round(float(np.mean(v)), 4) for k, v in jac.items() if v}
print("Jaccard@3 churn curve:", jac_curve, flush=True)

tr = {}
TR_JS = [2014 * 4 + 0, 2015 * 4 + 0, 2016 * 4 + 0]
for f in ["dti_n", "fico_n", "revenue", "loan_amnt"]:
    per_k = {k: [] for k in KS}
    n_flips = 0
    for j in TR_JS:
        X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        r = temporal_responsiveness(models, j, [k for k in KS
                                                if j + k <= DEPLOY[-1]],
                                    X0, ctx, f)
        n_flips += r.pop("n_flip", 0)
        for k, v in r.items():
            per_k[k].append(v)
    tr[f] = {"n_flip": n_flips,
             **{f"TR@{k}": round(float(np.mean(v)), 4)
                for k, v in per_k.items() if v}}
    print(f"TR[{f}]: {tr[f]}", flush=True)

(RESULTS / "e5_lc.json").write_text(json.dumps(
    {"experiment": "E5", "n_per_q": N, "jaccard_top3": jac_curve,
     "temporal_responsiveness": tr,
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E5 done in {time.time()-t0:.0f}s", flush=True)
