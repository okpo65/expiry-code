"""E9: at-threshold deployment-population calibration.

The E3b RCPS threshold q_alpha(k*) is
calibrated on minimum-cost recourse from standard generators, but
certificate-CONSTRAINED generation concentrates margins right at q — a
population the calibration never saw. U6 coverage is therefore measured, not guaranteed.

E9 recalibrates the RCPS rule ON the at-threshold generated population itself:

Phase A (calibration quarters 2014Q1..2015Q2):
  For each k* in {2,4,8}, run certificate-constrained generation (greedy tweak
  with target margin q_rcps(k*), exactly as U6) and compute realized
  through-k* survival of the generated points. Then find the smallest
  q' >= q such that the Clopper-Pearson 95% upper bound on
  P(invalid-through-k* | margin >= q') <= alpha on this generated population.
  Because raising the target changes the generated population (margins
  re-concentrate at the new target), the search is a raise-until-verified
  fixed-point loop (same practitioner recipe as E4c): regenerate at the new
  target and re-check, up to MAX_ITERS times. If the original q already
  passes, q' = q and no regeneration happens.

Phase B (evaluation quarters 2015Q3..2016Q4, out of time):
  Generate recourse constrained to margin >= q'(k*) and measure through-k*
  survival coverage (marginal + per-quarter min + cluster bootstrap CI),
  attainability, median cost, and the cost premium vs the original-q U6 arm.

Pipeline notes: N=300 per issuance quarter, regime c1_sliding8_rate, LightGBM
base, seed 42 — identical to U6/E4c. Parts cache uses its own tag (e9_parts). Part
files are keyed by (phase, k*, target margin) so fixed-point iterations
never collide.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime

N = 300
SEED = 42
CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))   # 2014Q1..2015Q2
TEST_JS = list(range(2015 * 4 + 2, 2016 * 4 + 3 + 1))  # 2015Q3..2016Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
KSTARS = (8, 4, 2)
ALPHA = 0.1
MIN_N = 30                  # selection-set guard, same as e3b rcps_q
MAX_ITERS = 6               # fixed-point raise-until-verified iterations
GRID_PTS = 400

PARTS = RESULTS / "e9_parts"
PARTS.mkdir(exist_ok=True)

t0 = time.time()
e3b = json.loads((RESULTS / "e3b_lc.json").read_text())
q_rcps = {int(k): v["q"] for k, v in e3b["methods"]["survival_rcps"].items()}
u6 = json.loads((RESULTS / "u6_certifiable.json").read_text())
base_cost = u6["base_median_cost"]
print("rcps survival q(k):", q_rcps, flush=True)

spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

_X0, _ctx = {}, {}


def quarter_inputs(j):
    if j not in _X0:
        _X0[j] = sample_rejected(stream, models, j, n=N, seed=SEED)
        _ctx[j] = make_ctx(stream, models, j, spec, seed=SEED)
    return _X0[j], _ctx[j]


def gen_arm(phase: str, kstar: int, tm: float, js: list[int]) -> pd.DataFrame:
    """Constrained generation for one arm over issuance quarters, cached."""
    frames = []
    for j in js:
        part = PARTS / f"e9{phase}_k{kstar}_t{tm:.6f}_j{j}.parquet"
        if part.exists():
            frames.append(pd.read_parquet(part))
            continue
        ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
        X0, ctx = quarter_inputs(j)
        res = run_portfolio(["tweak"], models, j, X0, ctx, ks_j,
                            target_margins={"tweak": tm})
        rows = flatten_records(res, j, ks_j)
        dfp = pd.DataFrame(rows)
        dfp["arm"] = f"{phase}_k{kstar}"
        dfp["target_q"] = tm
        dfp.to_parquet(part)
        frames.append(dfp)
        print(f"  [{phase} k*={kstar} q={tm:.4f} {qlabel(j)}] "
              f"({time.time()-t0:.0f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def sthru(df: pd.DataFrame, kstar: int) -> pd.Series:
    cols = [f"Vreg_{kk}" for kk in range(1, kstar + 1)]
    return df[cols].min(axis=1, skipna=False)


def cp_ub(x: int, n: int) -> float:
    """Clopper-Pearson 95% upper bound on a binomial proportion."""
    return float(beta_dist.ppf(0.95, x + 1, n - x)) if x < n else 1.0


def rcps_check(mu: np.ndarray, inv: np.ndarray, th: float) -> dict:
    sel = mu >= th - 1e-9
    n = int(sel.sum())
    x = int(inv[sel].sum())
    return {"th": float(th), "n": n, "x": x,
            "ub": cp_ub(x, n) if n else 1.0,
            "surv": 1 - x / n if n else float("nan")}


def rcps_smallest(mu: np.ndarray, inv: np.ndarray, q0: float) -> float:
    """Smallest th >= q0 on the population's margin grid with CP UB <= ALPHA."""
    grid = np.unique(np.concatenate(
        [[q0], np.quantile(mu, np.linspace(0.0, 0.995, GRID_PTS))]))
    for th in grid[grid >= q0 - 1e-12]:
        r = rcps_check(mu, inv, th)
        if r["n"] < MIN_N:
            break
        if r["ub"] <= ALPHA:
            return float(th)
    return float("inf")


out = {"experiment": "E9", "alpha": ALPHA, "n_per_quarter": N, "seed": SEED,
       "cal_js": CAL_JS, "test_js": TEST_JS, "min_n": MIN_N,
       "max_iters": MAX_ITERS, "q_rcps_e3b": q_rcps,
       "base_median_cost": base_cost,
       "u6_reference": {k: u6["arms"][f"rcps_k{k}"] for k in (2, 4, 8)},
       "arms": {}}

for kstar in KSTARS:
    q0 = q_rcps[kstar]
    print(f"== k*={kstar}: Phase A (calibrate at threshold, q0={q0}) ==",
          flush=True)

    # ---- Phase A: fixed-point raise-until-verified loop ---------------------
    target, iters, cal_at_q0 = q0, [], None
    verified = False
    for it in range(MAX_ITERS):
        cal = gen_arm("cal", kstar, target, CAL_JS)
        ok = cal[cal.ok].copy()
        ok["S"] = sthru(ok, kstar)
        ok = ok.dropna(subset=["S"])
        mu = ok["margin"].to_numpy()
        inv = (ok["S"] == 0).to_numpy()
        at_t = rcps_check(mu, inv, target)
        if it == 0:
            cal_at_q0 = at_t
        rec = {"iter": it, "target": round(target, 6),
               "gen_ok_rate": round(float(cal.ok.mean()), 4),
               "n_cert": at_t["n"], "n_invalid": at_t["x"],
               "cal_survival": round(at_t["surv"], 4),
               "cp_ub": round(at_t["ub"], 4),
               "passes": at_t["ub"] <= ALPHA}
        iters.append(rec)
        print(f"  iter {it}: {rec}", flush=True)
        if rec["passes"]:
            verified = True
            break
        nxt = rcps_smallest(mu, inv, target)
        if not np.isfinite(nxt) or abs(nxt - target) < 1e-9:
            target = nxt
            break
        target = nxt
    # deploy only a threshold whose OWN generated population passed RCPS;
    # an exhausted loop means no verified q' -> abstain
    q_prime = target if verified else float("inf")
    inflated = bool(np.isfinite(q_prime) and q_prime > q0 + 1e-9)

    arm = {"q_original": q0, "q_prime": (round(q_prime, 6)
                                         if np.isfinite(q_prime) else "inf"),
           "inflated": inflated,
           "calibration": {
               "iterations": iters,
               "surv_at_q_original": round(cal_at_q0["surv"], 4),
               "cp_ub_at_q_original": round(cal_at_q0["ub"], 4),
               "n_cert_at_q_original": cal_at_q0["n"]}}

    # ---- Phase B: out-of-time evaluation at q' -------------------------------
    if not np.isfinite(q_prime):
        arm["evaluation"] = {"abstain": True,
                             "note": "no finite q' passes RCPS on the "
                                     "at-threshold calibration population"}
        out["arms"][f"k{kstar}"] = arm
        print(f"k*={kstar}: ABSTAIN (no finite q')", flush=True)
        continue

    print(f"== k*={kstar}: Phase B (evaluate out of time, q'={q_prime:.4f},"
          f" inflated={inflated}) ==", flush=True)
    test = gen_arm("test", kstar, q_prime, TEST_JS)
    ok = test[test.ok].copy()
    certified = ok[ok["margin"] >= q_prime - 1e-9].copy()
    certified["S"] = sthru(certified, kstar)
    certified = certified.dropna(subset=["S"])
    pq = certified.groupby("j")["S"].mean()
    covs = pq.to_numpy()
    rng = np.random.default_rng(0)
    boots = [float(np.mean(rng.choice(covs, len(covs)))) for _ in range(2000)]
    med_cost = float(ok["cost"].median())
    ref_cost = u6["arms"][f"rcps_k{kstar}"]["median_cost"]
    cov = float(certified["S"].mean())
    ev = {"target_q": round(q_prime, 6),
          "n_applicants": int(len(test)),
          "gen_ok_rate": round(float(test.ok.mean()), 4),
          "attainability": round(len(certified) / len(test), 4),
          "median_cost": round(med_cost, 3),
          "cost_ratio_vs_std": round(med_cost / base_cost, 2),
          "cost_premium_vs_original_arm": round(med_cost / ref_cost, 3),
          f"coverage_through_{kstar}": round(cov, 4),
          "per_quarter": {qlabel(int(j)): round(float(v), 4)
                          for j, v in pq.items()},
          "per_quarter_min": round(float(covs.min()), 4),
          "cluster_ci90": [round(float(np.quantile(boots, a)), 4)
                           for a in (0.05, 0.95)],
          "holds_marginal": bool(cov >= 1 - ALPHA),
          "holds_per_quarter": bool(covs.min() >= 1 - ALPHA)}
    arm["evaluation"] = ev
    out["arms"][f"k{kstar}"] = arm
    print(f"k*={kstar}: {ev}", flush=True)
    # interim save so partial progress is never lost
    out["wall_s"] = round(time.time() - t0, 1)
    (RESULTS / "e9_at_threshold.json").write_text(json.dumps(out, indent=2))

# combined records for reproducibility
frames = [pd.read_parquet(p) for p in sorted(PARTS.glob("e9*.parquet"))]
pd.concat(frames, ignore_index=True).to_parquet(
    RESULTS / "e9_at_threshold_records.parquet")

out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "e9_at_threshold.json").write_text(json.dumps(out, indent=2))
print(f"E9 done in {time.time()-t0:.0f}s", flush=True)
