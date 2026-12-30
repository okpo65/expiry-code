"""U1: breaking-point search + violation detector.

Constructs two exchangeability breaks at SWITCH=2016Q3 and asks (i) where do
pre-break-calibrated risk-controlled certificates actually break, and (ii) how
fast does per-quarter coverage monitoring detect the violation?

Breaks (unannounced at issuance time):
  A. model-class swap  — deployments from SWITCH on are a logistic-regression
     pipeline (B1 factory) instead of LightGBM; taus re-set at its own rate.
  B. cutoff tightening — models unchanged, but from SWITCH on the deployed
     cutoff moves to the 35% quantile (reject rate 20% -> 35%).

Design: recourse is issued in the pre-break world (base LGBM m_j, same seeds as
E1 -> identical points). Calibration for horizon k uses ONLY transitions fully
matured before SWITCH (j' + k < SWITCH) from e1 records. Evaluation re-scores
the same points under base / swapped sequences. Detector: for each horizon k
and issuance quarter j, exact one-sided binomial test of certified through-k
failures against alpha; alarm when p < 0.05; delay = (first alarmed j + k) -
SWITCH in calendar quarters.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binomtest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import RESULTS, cached_sequence
from expiry.generators import generate
from expiry.harness import make_ctx, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Deployed, Regime, score

N = 300
SEED = 42
JS = list(range(2015 * 4 + 2, 2017 * 4 + 3 + 1))       # issuance 2015Q3..2017Q4
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
KINDS = ["dice", "tweak", "nice", "roar"]
ALPHA = 0.1
SWITCH = 2016 * 4 + 2                                   # 2016Q3
TIGHT_RATE = 0.35

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
base = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)


def make_logreg(train: pd.DataFrame):
    pre = ColumnTransformer([
        ("num", StandardScaler(), spec.cont),
        ("cat", OneHotEncoder(handle_unknown="ignore"), spec.cat)])
    m = Pipeline([("pre", pre),
                  ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    m.fit(train[spec.features], train["Y"])
    return m


# swapped sequence A: logistic from SWITCH on (same windows, maturity, rate cutoff)
all_periods = sorted(stream)
swapA = {}
current = None
for j in DEPLOY:
    if j < SWITCH:
        swapA[j] = base[j]
        continue
    due = current is None or (j - SWITCH) % regime.cadence == 0
    if due:
        avail = [p for p in all_periods if p <= j - regime.maturity_lag][-8:]
        train = pd.concat([stream[p] for p in avail], ignore_index=True)
        model = make_logreg(train)
        pool = stream[j][spec.features]
        tau = float(np.quantile(score(model, pool), regime.reject_rate))
        current = Deployed(model=model, tau=tau, trained_at=j,
                           train_periods=list(avail))
    swapA[j] = current
print(f"swap-A logistic sequence built ({time.time()-t0:.0f}s)", flush=True)

# swapped taus B: same models, tightened cutoff from SWITCH on
tauB = {}
for j in DEPLOY:
    if j < SWITCH:
        tauB[j] = base[j].tau
    else:
        pool = stream[j][spec.features]
        tauB[j] = float(np.quantile(score(base[j].model, pool), TIGHT_RATE))

# ---- generate recourse in the pre-break world, score under all sequences ----
PARTS = RESULTS / "u1_parts"
PARTS.mkdir(exist_ok=True)
for j in JS:
    part = PARTS / f"u1_j{j}.parquet"
    if part.exists():
        print(f"[{qlabel(j)}] cached, skipping", flush=True)
        continue
    rows = []
    X0 = sample_rejected(stream, base, j, n=N, seed=SEED)
    ctx = make_ctx(stream, base, j, spec, seed=SEED)
    for kind in KINDS:
        xp = generate(kind, base[j].model, base[j].tau, X0, ctx,
                      target_margin=0.0)
        okrow = xp.notna().all(axis=1)
        Xv = xp[okrow]
        if not len(Xv):
            continue
        margin = score(base[j].model, Xv) - base[j].tau
        rec = pd.DataFrame({"j": j, "kind": kind, "margin": margin},
                           index=Xv.index)
        for k in KS:
            if j + k > DEPLOY[-1]:
                continue
            sb = score(base[j + k].model, Xv)
            sa = score(swapA[j + k].model, Xv)
            rec[f"Vbase_{k}"] = (sb >= base[j + k].tau).astype(float)
            rec[f"VswapA_{k}"] = (sa >= swapA[j + k].tau).astype(float)
            rec[f"VswapB_{k}"] = (sb >= tauB[j + k]).astype(float)
        rows.append(rec)
    pd.concat(rows, ignore_index=True).to_parquet(part)
    print(f"[{qlabel(j)}] generated+scored ({time.time()-t0:.0f}s)", flush=True)

df = pd.concat([pd.read_parquet(PARTS / f"u1_j{j}.parquet") for j in JS],
               ignore_index=True)
for v in ("Vbase", "VswapA", "VswapB"):
    for k in KS:
        cols = [f"{v}_{kk}" for kk in range(1, k + 1)]
        if all(c in df for c in cols):
            df[f"S{v}_{k}"] = df[cols].min(axis=1, skipna=False)
df.to_parquet(RESULTS / "u1_break_records.parquet")

# ---- pre-break calibration (from e1 records, j' + k < SWITCH) ----------------
e1 = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
e1 = e1[e1["ok"]].copy()
for k in KS:
    cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
    e1[f"Sthru_{k}"] = e1[cols].min(axis=1)


def rcps_q(c, col, alpha):
    mu = c["margin"].to_numpy()
    inv = (c[col] == 0).to_numpy()
    for q in np.quantile(mu, np.linspace(0, 0.99, 200)):
        sel = mu >= q
        n = int(sel.sum())
        if n < 30:
            break
        x = int(inv[sel].sum())
        ub = beta_dist.ppf(0.95, x + 1, n - x) if x < n else 1.0
        if ub <= alpha:
            return float(q)
    return float("inf")


qk = {}
for k in KS:
    c = e1[(e1["j"] + k < SWITCH)].dropna(subset=[f"Sthru_{k}"])
    qk[k] = rcps_q(c, f"Sthru_{k}", ALPHA) if len(c) else float("inf")
print("pre-break q(k):", {k: round(v, 4) for k, v in qk.items()}, flush=True)

# ---- coverage + detector ------------------------------------------------------
out = {"experiment": "U1-break", "alpha": ALPHA, "switch": qlabel(SWITCH),
       "tight_rate": TIGHT_RATE, "q_prebreak": {k: round(v, 4) for k, v in qk.items()},
       "scenarios": {}}
for v in ("Vbase", "VswapA", "VswapB"):
    per_k = {}
    for k in KS:
        col = f"S{v}_{k}"
        if col not in df or not np.isfinite(qk[k]):
            continue
        cert = df[(df["margin"] >= qk[k]) & df[col].notna()]
        if not len(cert):
            continue
        cross = cert[cert["j"] + k >= SWITCH]
        pre = cert[cert["j"] + k < SWITCH]
        e = {"cov_all": round(float(cert[col].mean()), 4),
             "cov_precross": round(float(pre[col].mean()), 4) if len(pre) else None,
             "cov_crossing": round(float(cross[col].mean()), 4) if len(cross) else None,
             "n_crossing": len(cross)}
        # detector on issuance-quarter cohorts
        alarm_j = None
        for j in sorted(cert["j"].unique()):
            g = cert[cert["j"] == j]
            fails = int((g[col] == 0).sum())
            if len(g) >= 5:
                p = binomtest(fails, len(g), ALPHA, alternative="greater").pvalue
                if p < 0.05 and alarm_j is None:
                    alarm_j = int(j)
        if alarm_j is not None:
            e["alarm_issuance"] = qlabel(alarm_j)
            e["alarm_calendar"] = qlabel(alarm_j + k)
            e["detect_delay_q"] = alarm_j + k - SWITCH
        per_k[k] = e
    out["scenarios"][v] = per_k
    print(f"== {v} ==", flush=True)
    for k, e in per_k.items():
        print(f"  k={k}: all={e['cov_all']} pre={e['cov_precross']} "
              f"cross={e['cov_crossing']} (n={e['n_crossing']}) "
              f"alarm={e.get('alarm_calendar')} delay={e.get('detect_delay_q')}",
              flush=True)

out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "u1_break_lc.json").write_text(json.dumps(out, indent=2))
print(f"U1 done in {time.time()-t0:.0f}s", flush=True)
