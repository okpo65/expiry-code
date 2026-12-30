"""E4c ablation: TunedBuffer — margin >= theta(k*) with theta picked by PLAIN
empirical held-out tuning on historical transitions (no conformal / RCPS
machinery). Question: "does a trivially tuned margin
buffer reproduce the EXPIRY frontier, and if so what does conformal add?"

Design (documented choices):
  * Tuning data = the SAME calibration issuance quarters E3/E3b use
    (2014Q1..2015Q2, pooled 4-generator records from e1_lc_records.parquet).
  * Split-half by issuance quarter: TUNE = 2014Q1-Q3, VAL = 2014Q4-2015Q2
    (time-ordered halves, matching the "first half tune / second half
    validate" recipe). theta(k*) = smallest grid value whose empirical
    survival-THROUGH-k* among tune points with margin >= theta is >= 1-alpha;
    then the practitioner loop: if the held-out VAL half shows < 1-alpha at
    that theta, raise theta along the grid until VAL also clears 1-alpha.
    Grid = 500 pooled-calibration margin quantiles; selection-set guard
    n >= 30 (same guard as E3b's rcps_q).
  * Sensitivities recorded (not deployed): theta tuned on ALL 6 calibration
    quarters pooled, and leave-one-quarter-out max/spread.
  * Target = survival through k* (the certificate's semantics, same target
    the U6 RCPS arms price); marginal valid@k also reported for the E4 table.
  * Generation mirrors E4/U6 exactly: same greedy tweak generator with
    target_margin = theta, same issuance quarters 2015Q3-2016Q4, N=300,
    seed 42, same cached model sequence, same MAD-L1 cost.
  * tweak_std is NOT regenerated; its base cost is read from
    u6_certifiable.json (identical arm, quarters, N, seed).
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
CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TUNE_JS = CAL_JS[:3]                                    # 2014Q1..2014Q3
VAL_JS = CAL_JS[3:]                                     # 2014Q4..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
KSTARS = (2, 4, 8)
ALPHA = 0.1
MIN_N = 30       # selection-set guard, same as e3b rcps_q
GRID_PTS = 500

t0 = time.time()

# ---------------------------------------------------------------- theta tuning
rec = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
rec = rec[rec["ok"]].copy()
for k in KS:
    cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
    rec[f"Sthru_{k}"] = rec[cols].min(axis=1, skipna=False)
cal = rec[rec["j"].isin(CAL_JS)]
grid = np.unique(np.quantile(cal["margin"].to_numpy(),
                             np.linspace(0.0, 0.999, GRID_PTS)))


def emp_theta(d: pd.DataFrame, col: str, start: float = -np.inf) -> float:
    """Smallest grid theta >= start with empirical mean(col | margin>=theta)
    >= 1-ALPHA. Plain frequency — no CP upper bound, no +1 correction."""
    mu = d["margin"].to_numpy()
    s = d[col].to_numpy()
    for th in grid:
        if th < start:
            continue
        sel = mu >= th
        if sel.sum() < MIN_N:
            break
        if s[sel].mean() >= 1 - ALPHA:
            return float(th)
    return float("inf")


def surv_at(d: pd.DataFrame, col: str, th: float) -> tuple[float, int]:
    sel = d["margin"] >= th
    n = int(sel.sum())
    return (float(d.loc[sel, col].mean()) if n else float("nan")), n


tune = cal[cal["j"].isin(TUNE_JS)]
val = cal[cal["j"].isin(VAL_JS)]
e3 = json.loads((RESULTS / "e3_lc.json").read_text())
q_vanilla = {int(k): v["q"] for k, v in e3["alphas"][str(ALPHA)].items()}
e3b = json.loads((RESULTS / "e3b_lc.json").read_text())
q_rcps = {int(k): v["q"] for k, v in e3b["methods"]["survival_rcps"].items()}

tuning = {}
for k in KSTARS:
    col = f"Sthru_{k}"
    th_tune = emp_theta(tune, col)
    v_surv, v_n = surv_at(val, col, th_tune)
    th = th_tune
    bumped = False
    if v_surv < 1 - ALPHA:      # practitioner loop: raise until held-out half
        th_val = emp_theta(val, col, start=th_tune)   # also clears 1-alpha
        if np.isfinite(th_val):
            th, bumped = th_val, True
            v_surv, v_n = surv_at(val, col, th)
    # sensitivities (recorded, not deployed)
    th_all = emp_theta(cal, col)
    loto = [emp_theta(cal[cal["j"] != j], col) for j in CAL_JS]
    tuning[k] = {
        "theta": round(th, 4), "theta_tune_half": round(th_tune, 4),
        "val_bumped": bumped,
        "val_survival_at_theta": round(v_surv, 4), "val_n_selected": v_n,
        "theta_all_cal": round(th_all, 4),
        "theta_loto_max": round(max(loto), 4),
        "theta_loto_spread": round(max(loto) - min(loto), 4),
        "q_vanilla_perk_e3": q_vanilla[k], "q_rcps_survival_e3b": q_rcps[k],
    }
    print(f"k*={k}: {tuning[k]}", flush=True)

# ---------------------------------------------------------------- generation
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

ARMS = [(f"tuned_k{k}", tuning[k]["theta"]) for k in KSTARS]
PARTS = RESULTS / "e4c_parts"
PARTS.mkdir(exist_ok=True)

frames = []
for j in TEST_JS:
    part = PARTS / f"e4c_j{j}.parquet"
    if part.exists():
        frames.append(pd.read_parquet(part))
        print(f"[{qlabel(j)}] cached", flush=True)
        continue
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    rows = []
    for name, tm in ARMS:
        res = run_portfolio(["tweak"], models, j, X0, ctx, ks_j,
                            target_margins={"tweak": tm})
        for r in flatten_records(res, j, ks_j):
            r["arm"] = name
            rows.append(r)
    dfp = pd.DataFrame(rows)
    dfp.to_parquet(part)
    frames.append(dfp)
    print(f"[{qlabel(j)}] done ({time.time()-t0:.0f}s)", flush=True)

gen = pd.concat(frames, ignore_index=True)
gen.to_parquet(RESULTS / "e4c_margin_ablation_records.parquet")

u6 = json.loads((RESULTS / "u6_certifiable.json").read_text())
base_cost = u6["base_median_cost"]           # tweak_std, same quarters/seed

out = {"experiment": "E4c", "alpha": ALPHA, "cal_js": CAL_JS,
       "tune_js": TUNE_JS, "val_js": VAL_JS, "min_n": MIN_N,
       "grid_points": GRID_PTS, "base_median_cost": base_cost,
       "tuning": tuning, "arms": {}}
for name, tm in ARMS:
    g = gen[gen.arm == name]
    ok = g[g.ok].copy()
    certified = ok[ok["margin"] >= tm - 1e-9]
    kstar = int(name.split("_k")[1])
    row = {"theta": tm,
           "gen_ok_rate": round(float(g.ok.mean()), 4),
           "attainability": round(len(certified) / len(g), 4),
           "median_cost": round(float(ok["cost"].median()), 3),
           "cost_ratio_vs_std": round(float(ok["cost"].median() / base_cost), 2)}
    for k in (1, 2, 4, 8):
        row[f"valid@{k}"] = round(float(ok[f"Vreg_{k}"].mean()), 4)
    cols = [f"Vreg_{kk}" for kk in range(1, kstar + 1)]
    sthru = certified[cols].min(axis=1, skipna=False)
    row[f"survival_through_{kstar}"] = round(float(sthru.mean()), 4)
    pq = certified.assign(s=sthru).groupby("j")["s"].mean()
    row["per_quarter_min"] = round(float(pq.min()), 4)
    out["arms"][name] = row
    print(name, row, flush=True)

out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "e4c_margin_ablation.json").write_text(json.dumps(out, indent=2))
print(f"E4c done in {time.time()-t0:.0f}s", flush=True)
