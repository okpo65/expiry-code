"""E1 headline measurement: baseline regime, 4-generator paired portfolio,
issuance 2014Q1-2016Q4, horizons k=1..8 quarters. Persists per-instance
records (margins, costs, validity) for reuse by E3/E4."""
import json
import time

import pandas as pd

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected, summarize
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime

N = 300
SEED = 42
JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))       # 2014Q1..2016Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))   # 2014Q1..2018Q4
KS = list(range(1, 9))
KINDS = ["dice", "tweak", "nice", "roar"]

t0 = time.time()
spec = lc_spec()
print("loading stream...", flush=True)
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
print("building/caching model sequence...", flush=True)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

PARTS = RESULTS / "e1_parts"
PARTS.mkdir(exist_ok=True)

summaries = []
for j in JS:
    part = PARTS / f"e1_j{j}.parquet"
    if part.exists():
        print(f"[{qlabel(j)}] cached part, skipping", flush=True)
        continue
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
    pd.DataFrame(flatten_records(res, j, ks_j)).to_parquet(part)
    s = summarize(res, ks_j)
    s.insert(0, "j", qlabel(j))
    summaries.append(s)
    print(f"[{qlabel(j)}] done ({time.time()-t0:.0f}s)\n"
          + s.to_string(index=False), flush=True)

rec = pd.concat([pd.read_parquet(PARTS / f"e1_j{j}.parquet") for j in JS],
                ignore_index=True)
rec.to_parquet(RESULTS / "e1_lc_records.parquet")
if summaries:
    summ = pd.concat(summaries, ignore_index=True)
    summ.to_csv(RESULTS / "e1_lc_summary.csv", index=False)

# headline table T1: I@k per generator pooled over issuance quarters
okrec = rec[rec["ok"]]
t1 = {}
for kind, g in okrec.groupby("generator"):
    t1[kind] = {f"I@{k}": round(1 - g[f"Vreg_{k}"].mean(), 4)
                for k in KS if f"Vreg_{k}" in g}
    t1[kind]["fail_rate"] = round(1 - rec[rec.generator == kind]["ok"].mean(), 4)
    t1[kind]["median_cost"] = round(g["cost"].median(), 3)
print(json.dumps(t1, indent=2), flush=True)
(RESULTS / "e1_lc_t1.json").write_text(json.dumps(
    {"experiment": "E1", "regime": regime.key, "n_per_q": N, "js": [qlabel(j) for j in JS],
     "t1_pooled_reg": t1, "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E1 done in {time.time()-t0:.0f}s", flush=True)
