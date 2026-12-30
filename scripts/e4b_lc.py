"""E4b: add BetaRCE-style baseline (bootstrap admissible-change space,
Beta-posterior guarantee) to the E4 frontier. Merges with e4_lc_records."""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import FIXED_HP, Regime, score
from lightgbm import LGBMClassifier

N = 300
SEED = 42
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
B = 16          # bootstrap models (admissible change space)
DELTA = 0.85    # required validity prob across admissible changes
CONF = 0.90     # credible level

# smallest s with P(theta >= DELTA | Beta(s+1, B-s+1)) >= CONF
S_MIN = next(s for s in range(B + 1)
             if beta_dist.sf(DELTA, s + 1, B - s + 1) >= CONF)
print(f"BetaRCE: B={B} delta={DELTA} conf={CONF} -> s_min={S_MIN}", flush=True)

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

PARTS = RESULTS / "e4b_parts"
PARTS.mkdir(exist_ok=True)

records = []
for j in TEST_JS:
    part = PARTS / f"e4b_j{j}.parquet"
    if part.exists():
        records.append(pd.read_parquet(part))
        print(f"[{qlabel(j)}] cached", flush=True)
        continue
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)

    # bootstrap admissible-change ensemble (same window + maturity as regime)
    train = pd.concat([stream[p] for p in models[j].train_periods],
                      ignore_index=True)
    pool = stream[j][spec.features]
    boot = []
    rng = np.random.default_rng(SEED + 1000 + j)
    for b in range(B):
        idx = rng.integers(0, len(train), size=len(train))
        tb = train.iloc[idx]
        bm = LGBMClassifier(random_state=SEED + b, **FIXED_HP)
        bm.fit(tb[spec.features], tb["Y"], categorical_feature=spec.cat)
        btau = float(np.quantile(score(bm, pool), regime.reject_rate))
        boot.append((bm, btau))
    print(f"[{qlabel(j)}] {B} bootstrap models fit ({time.time()-t0:.0f}s)",
          flush=True)

    res = run_portfolio(["betarce"], models, j, X0, ctx, ks_j,
                        gen_kw={"betarce": {"boot": boot, "s_min": S_MIN}})
    rows = flatten_records(res, j, ks_j)
    for r in rows:
        r["arm"] = f"betarce_d{int(DELTA*100)}"
    dfp = pd.DataFrame(rows)
    dfp.to_parquet(part)
    records.append(dfp)
    print(f"[{qlabel(j)}] done ({time.time()-t0:.0f}s)", flush=True)

new = pd.concat(records, ignore_index=True)
old = pd.read_parquet(RESULTS / "e4_lc_records.parquet")
rec = pd.concat([old, new], ignore_index=True)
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
(RESULTS / "e4b_lc.json").write_text(json.dumps(
    {"experiment": "E4b", "B": B, "delta": DELTA, "conf": CONF, "s_min": S_MIN,
     "table": tab.to_dict(orient="records"),
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"E4b done in {time.time()-t0:.0f}s", flush=True)
