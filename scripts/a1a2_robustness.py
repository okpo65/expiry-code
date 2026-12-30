"""A1 seed robustness (seeds 43/44, DiCE-free lite portfolio) +
A2 rejection-threshold sensitivity (10%/30%) for the baseline regime.
Reports headline metrics only (I@1/I@4/I@8 per generator, V_reg pooled)."""
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime

KINDS = ["tweak", "nice", "roar"]
JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
N = 300

t0 = time.time()
spec = lc_spec()


def run_variant(tag: str, seed: int, reject_rate: float) -> dict:
    stream = load_stream(max_rows_per_q=20000, seed=42)  # data fixed
    regime = Regime(cadence=1, window="sliding8", cutoff="rate",
                    reject_rate=reject_rate, maturity_lag=12)
    cache_tag = "lc" if (reject_rate == 0.20) else f"lc_r{int(reject_rate*100)}"
    models = cached_sequence(cache_tag, stream, spec, regime, DEPLOY, 42)
    recs = []
    for j in JS:
        ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
        X0 = sample_rejected(stream, models, j, n=N, seed=seed)
        ctx = make_ctx(stream, models, j, spec, seed=seed)
        res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
        recs += flatten_records(res, j, ks_j)
        print(f"  [{tag} {qlabel(j)}] ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    ok = df[df["ok"]]
    out = {}
    for g, gg in ok.groupby("generator"):
        out[g] = {f"I@{k}": round(1 - float(gg[f"Vreg_{k}"].mean()), 4)
                  for k in (1, 4, 8) if f"Vreg_{k}" in gg}
        out[g]["median_cost"] = round(float(gg["cost"].median()), 3)
    return out


results = {"A1_seeds": {}, "A2_reject_rate": {}}
for seed in (42, 43, 44):
    results["A1_seeds"][seed] = run_variant(f"seed{seed}", seed, 0.20)
    print(json.dumps({seed: results["A1_seeds"][seed]}), flush=True)
for rr in (0.10, 0.30):
    results["A2_reject_rate"][rr] = run_variant(f"rr{rr}", 42, rr)
    print(json.dumps({rr: results["A2_reject_rate"][rr]}), flush=True)

(RESULTS / "a1a2_robustness.json").write_text(json.dumps(results, indent=2))
print(f"A1+A2 done in {time.time()-t0:.0f}s", flush=True)
