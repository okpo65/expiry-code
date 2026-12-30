"""E2 regime factors: 12 regimes (cadence x window x cutoff) -> lifetime map.
Fixed generator (tweak) isolates the regime effect. Lifetime uses V_reg."""
import itertools
import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, cached_sequence
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.metrics import median_lifetime, survival_curve
from expiry.retrain import Regime

N = 200
SEED = 42
JS = [2014 * 4 + 0, 2014 * 4 + 2, 2015 * 4 + 0, 2015 * 4 + 2,
      2016 * 4 + 0, 2016 * 4 + 2]
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)

rows = []
for cad, win, cut in itertools.product([1, 2, 4], ["sliding8", "expanding"],
                                       ["rate", "fixed"]):
    regime = Regime(cadence=cad, window=win, cutoff=cut, maturity_lag=12)
    models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)
    Vs = []
    for j in JS:
        ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
        X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(["tweak"], models, j, X0, ctx, ks_j)
        Vs.append(res["tweak"]["V_reg"])
    V = pd.concat(Vs, ignore_index=True)
    surv = survival_curve(V)
    row = {"cadence": cad, "window": win, "cutoff": cut,
           "median_lifetime_q": median_lifetime(V),
           "n": int(V.notna().any(axis=1).sum()),
           **{f"S@{k}": round(float(surv[k]), 4) for k in surv.index}}
    rows.append(row)
    print(f"[{regime.key}] {row}  ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "e2_lc_regimes.csv", index=False)
(RESULTS / "e2_lc.json").write_text(json.dumps(
    {"experiment": "E2", "generator": "tweak", "n_per_q": N,
     "js": [qlabel(j) for j in JS], "table": rows,
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E2 done in {time.time()-t0:.0f}s", flush=True)
