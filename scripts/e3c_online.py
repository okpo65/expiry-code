"""E3c: online (walk-forward) recalibration with label-delay.

Two questions:
  A. On the real stream (incl. the post-2016 stress window from E7), does
     walk-forward recalibration -- for horizon k, at test quarter j the
     calibration set is every issuance cohort j' whose through-k outcome has
     matured (j' + k <= j) -- match or beat the static 2014Q1-2015Q2 block?
  B. In the U1 swap world (unannounced model-class break at 2016Q3), the
     static certificate breaks; how fast does walk-forward recalibration
     recover once post-break transitions mature, and does an ACI-style
     level adjustment (alpha_t += gamma*(alpha - err_recent), delayed
     feedback) accelerate the recovery?

Note: walk-forward/ACI guarantees are longitudinal (lender-side error
control over time), not per-issuance-cohort; report as the monitoring layer.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS
from expiry.lc import qlabel

KS = [1, 2, 4, 8]
ALPHA = 0.1
GAMMA = 0.10
SWITCH = 2016 * 4 + 2
CAL_JS = list(range(2014 * 4 + 0, 2015 * 4 + 1 + 1))

t0 = time.time()


def add_sthru(df, prefix="Vreg"):
    for k in range(1, 9):
        cols = [f"{prefix}_{kk}" for kk in range(1, k + 1)]
        if all(c in df.columns for c in cols):
            df[f"S{prefix}_{k}"] = df[cols].min(axis=1, skipna=False)
    return df


def rcps_q(mu, inv, alpha):
    order = np.quantile(mu, np.linspace(0, 0.99, 200))
    for q in order:
        sel = mu >= q
        n = int(sel.sum())
        if n < 30:
            break
        x = int(inv[sel].sum())
        ub = beta_dist.ppf(0.95, x + 1, n - x) if x < n else 1.0
        if ub <= alpha:
            return float(q)
    return float("inf")


def run_series(cal_pool, test_pool, col, ks, mode, alpha0=ALPHA,
               alarm_cal=None):
    """cal_pool/test_pool: DataFrames with j, margin, col. mode in
    {'static','walk','aci','reset'}. 'reset': after the detector alarm at
    calendar quarter alarm_cal, drop pre-alarm history and recalibrate on
    transitions ending at/after the alarm; decline to certify while post-alarm
    data are insufficient. Returns per-quarter coverage dict per k."""
    out = {}
    for k in ks:
        cp = cal_pool.dropna(subset=[col(k)])
        tp = test_pool.dropna(subset=[col(k)])
        series, alpha_t = {}, alpha0
        static_q = None
        if mode == "static":
            c = cp[cp["j"].isin(CAL_JS)]
            static_q = rcps_q(c["margin"].to_numpy(),
                              (c[col(k)] == 0).to_numpy(), alpha0)
        for j in sorted(tp["j"].unique()):
            declined = False
            if mode == "static":
                q = static_q
            else:
                c = cp[cp["j"] + k <= j]
                if mode == "reset" and alarm_cal is not None and j >= alarm_cal:
                    c = c[c["j"] + k >= alarm_cal]
                    if len(c) < 30:
                        declined = True
                if mode == "aci" and len(c):
                    recent = c[c["j"] + k == j]
                    if len(recent) >= 5 and np.isfinite(qprev := series.get(
                            "qprev", np.nan)):
                        certr = recent[recent["margin"] >= qprev]
                        if len(certr) >= 5:
                            err = float((certr[col(k)] == 0).mean())
                            alpha_t = float(np.clip(
                                alpha_t + GAMMA * (alpha0 - err), 0.01, 0.5))
                if not len(c) or declined:
                    series[qlabel(j)] = {"cov": None, "n": 0, "q": None,
                                         "declined": True}
                    continue
                q = rcps_q(c["margin"].to_numpy(),
                           (c[col(k)] == 0).to_numpy(),
                           alpha_t if mode == "aci" else alpha0)
                series["qprev"] = q
            g = tp[tp["j"] == j]
            cert = g[g["margin"] >= q]
            if len(cert) >= 5:
                series[qlabel(j)] = {"cov": round(float(cert[col(k)].mean()), 4),
                                     "n": len(cert), "q": round(q, 4)}
        series.pop("qprev", None)
        out[k] = series
    return out


def summarize(series, post_js=None):
    s = {}
    for k, per_q in series.items():
        covs = [(j, v) for j, v in per_q.items() if v.get("cov") is not None]
        ndecl = sum(1 for v in per_q.values() if v.get("declined"))
        if not covs:
            continue
        allc = [v["cov"] for _, v in covs]
        e = {"pooled_mean": round(float(np.mean(allc)), 4),
             "min": round(float(np.min(allc)), 4),
             "quarters_declined": ndecl}
        if post_js:
            post = [v["cov"] for j, v in covs if j in post_js]
            if post:
                e["post_break_mean"] = round(float(np.mean(post)), 4)
                e["post_break_min"] = round(float(np.min(post)), 4)
        s[k] = e
    return s


results = {"experiment": "E3c-online", "alpha": ALPHA, "gamma": GAMMA}

# ---- Part A: real stream incl. stress window ---------------------------------
recfile = ("e1ext_lc_records.parquet"
           if (RESULTS / "e1ext_lc_records.parquet").exists()
           else "e1_lc_records.parquet")
rec = pd.read_parquet(RESULTS / recfile)
rec = add_sthru(rec[rec["ok"]].copy())
col = lambda k: f"SVreg_{k}"
test = rec[rec["j"] >= 2015 * 4 + 2]
partA = {}
for mode in ("static", "walk"):
    ser = run_series(rec, test, col, KS, mode)
    partA[mode] = {"series": ser, "summary": summarize(ser)}
    print(f"A/{mode}: ", json.dumps(partA[mode]["summary"]), flush=True)
results["A_real_stream"] = {"records": recfile, **partA}

# ---- Part B: swap world recovery ---------------------------------------------
u1p = sorted((RESULTS / "u1_parts").glob("u1_j*.parquet"))
if u1p:
    u1 = pd.concat([pd.read_parquet(p) for p in u1p], ignore_index=True)
    u1 = add_sthru(u1, prefix="VswapA")
    u1 = u1.rename(columns={f"SVswapA_{k}": f"SW_{k}" for k in range(1, 9)})
    # pre-switch history from e1 (identical world while j+k < SWITCH)
    e1 = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
    e1 = add_sthru(e1[e1["ok"]].copy())
    hist = []
    for k in range(1, 9):
        h = e1[(e1["j"] + k < SWITCH) & (e1["j"] < 2015 * 4 + 2)].copy()
        h[f"SW_{k}"] = h[f"SVreg_{k}"]
        hist.append(h[["j", "margin", f"SW_{k}"]])
    histdf = pd.concat(hist, ignore_index=True)
    calB = pd.concat([histdf, u1[["j", "margin"]
                                 + [f"SW_{k}" for k in range(1, 9)
                                    if f"SW_{k}" in u1]]], ignore_index=True)
    colB = lambda k: f"SW_{k}"
    ALARM = SWITCH + 1   # k=1 detector alarm calendar quarter (U1: 2016Q4)
    partB = {}
    for mode in ("static", "walk", "aci", "reset"):
        ser = run_series(calB, u1, colB, [2, 4], mode,
                         alarm_cal=ALARM if mode == "reset" else None)
        pj = [qlabel(j) for j in sorted(u1["j"].unique())
              if j + 2 >= SWITCH]
        partB[mode] = {"series": ser, "summary": summarize(ser, set(pj))}
        print(f"B/{mode}: ", json.dumps(partB[mode]["summary"]), flush=True)
    results["B_swap_recovery"] = partB
else:
    print("u1 parts not found; run u1_break_lc.py first", flush=True)

results["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "e3c_online.json").write_text(json.dumps(results, indent=2))
print(f"E3c done in {time.time()-t0:.0f}s", flush=True)
