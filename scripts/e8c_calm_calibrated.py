"""E8c: calm-calibrated, crisis-deployed certificates (Freddie Mac).

E8 calibrates on the first issuance quarters of each window. E8c separates
calm calibration from crisis deployment, on vintages 2004Q1-2013Q4 and
2018Q1-2022Q4:

  1. GFC arc: rolling quarterly LGBM regime (c1_sliding8_rate, maturity_lag=8)
     over vintages 2004Q1-2013Q4. Deployment starts 2006Q1 (first quarter with
     any matured vintage). RCPS certificates are calibrated on the FIRST FOUR
     issuance quarters (2006Q1-2006Q4; models trained on calm 2004 vintages,
     realized transitions land in calm 2006-2007) and then deployed into
     issuance 2007Q1 onward as the GFC arrives.
  2. COVID arc: same design over vintages 2018Q1-2022Q4. maturity_lag=8 makes
     2020Q1 the earliest possible issuance quarter, so calibration uses
     2020Q1-2020Q4 (models trained on pre-COVID 2018 vintages) and evaluation
     runs 2021Q1-2022Q3. N=1000/quarter (as in E8b).

Per horizon k in {1,2,4,8}: RCPS threshold q(k) from the calm calibration,
per-issuance-quarter through-k coverage among certified points (Sthru uses
skipna=False; censored horizons are dropped, never counted as survived), the U1-style per-quarter violation monitor (exact one-sided
binomial test of certified failures vs alpha, alarm at p<0.05), and the
certification-rate trajectory. Plus the calibration-era margin-durability
signal: pooled Spearman(margin, Vreg_1) comparable to the E8 diagnostics
(0.107 crisis-calibrated GFC / 0.30 LC).

Caveat carried into the writeup: with maturity_lag=8, post-crisis defaults
reach the training window only ~8 quarters after the vintages sour, so the
deployed model sequence absorbs the crisis with a lag (the rate cutoff,
re-set quarterly on the live applicant pool, reacts immediately).

Parts cache: results/e8c_parts (own tag, not shared with e8/e8b/selftest). Parsed 20k-loan vintage
samples are cached under data/freddie/vintage_cache/ (a few MB each) so
reruns skip the 200-800MB zip parses; sampling is seed-deterministic
(seed+q), so cached frames are identical to what fr.load_stream(seed=42)
would produce.

Usage:
  python e8c_calm_calibrated.py            # both arcs
  python e8c_calm_calibrated.py --window gfc|covid
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binomtest, spearmanr

from common import RESULTS, cached_sequence, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.retrain import Regime
import expiry.freddie as fr

KINDS = ["tweak", "nice", "roar"]
KS = list(range(1, 9))
REPORT_KS = (1, 2, 4, 8)
ALPHA = 0.1
GAMMA = 0.8
SEED = 42
TAG = "e8c_calm_calibrated"
PARTS = RESULTS / "e8c_parts"          # fresh tag -- never share with e8/e8b
VCACHE = fr.RAW.parent / "vintage_cache"
N_CAL = 4                               # calibration issuance quarters

WINDOWS = {
    "gfc": dict(lo=2004 * 4, hi=2013 * 4 + 3, n_per_q=300,
                onset=2008 * 4, onset_label="2008Q1"),
    "covid": dict(lo=2018 * 4, hi=2022 * 4 + 3, n_per_q=1000,
                  onset=2020 * 4 + 1, onset_label="2020Q2"),
}


# ------------------------------------------------------------ data loading --
def load_stream_cached(qs: list[int], max_loans=20000, seed=SEED):
    """fr.load_stream with a per-vintage parquet cache of the sampled frame."""
    spec = fr.freddie_spec()
    avail = fr.available_quarters()
    VCACHE.mkdir(parents=True, exist_ok=True)
    frames = {}
    for q in qs:
        if q not in avail:
            continue
        f = VCACHE / f"v{q}_n{max_loans}_s{seed}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
        else:
            t = time.time()
            df = fr._load_vintage(avail[q], q, max_loans, seed)
            for c in spec.cat:                  # stable string dtype on disk
                df[c] = df[c].astype(str)
            df.to_parquet(f)
            print(f"  parsed {fr.qlabel(q)}: {len(df)} loans, "
                  f"bad={1 - df['Y'].mean():.3f} ({time.time()-t:.0f}s)",
                  flush=True)
        frames[q] = df
    # harmonize categorical levels across the stream (as fr.load_stream does)
    levels = {c: sorted(set().union(*[set(f_[c].astype(str).unique())
                                      for f_ in frames.values()]))
              for c in spec.cat}
    for f_ in frames.values():
        for c in spec.cat:
            f_[c] = pd.Categorical(f_[c].astype(str), categories=levels[c])
    return frames


# ----------------------------------------------------------- certification --
def rcps_q(mu, inv, alpha):
    """Risk-controlled threshold: smallest margin quantile whose selected set
    has a 95% CP upper bound on invalidation <= alpha (as in E3b/E8)."""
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


def weighted_q(d, alpha, j_test):
    """Conservative recency-weighted quantile of invalid margins (E8)."""
    if not len(d):
        return 0.0
    mu = d["margin"].to_numpy()
    w = GAMMA ** (j_test - d["j"].to_numpy())
    order = np.argsort(mu)
    mu, w = mu[order], w[order]
    cum = np.cumsum(w) / (w.sum() + w.max())
    idx = np.searchsorted(cum, 1 - alpha, side="left")
    return float(mu[min(idx, len(mu) - 1)]) if idx < len(mu) else float(mu[-1])


# ------------------------------------------------------------- window run --
def run_window(win: str, cfg: dict, out: dict) -> None:
    t0 = time.time()
    spec = fr.freddie_spec()
    avail = sorted(fr.available_quarters())
    qs = [q for q in avail if cfg["lo"] <= q <= cfg["hi"]]
    if len(qs) < 12:
        print(f"[{win}] only {len(qs)} vintages in range, skipping", flush=True)
        return
    print(f"[{win}] vintages {fr.qlabel(qs[0])}..{fr.qlabel(qs[-1])} "
          f"({len(qs)}), N={cfg['n_per_q']}/quarter", flush=True)
    stream = load_stream_cached(qs)
    have = sorted(stream)
    regime = Regime(cadence=1, window="sliding8", cutoff="rate",
                    maturity_lag=8)
    deploy = [q for q in have if q >= have[0] + 8]
    models = cached_sequence(f"e8c_{win}", stream, spec, regime, deploy, SEED)
    print(f"[{win}] {len(deploy)} deployments "
          f"{fr.qlabel(deploy[0])}..{fr.qlabel(deploy[-1])} "
          f"({time.time()-t0:.0f}s)", flush=True)
    issu = [j for j in deploy if j < deploy[-1]]
    PARTS.mkdir(exist_ok=True)
    for j in issu:
        part = PARTS / f"e8c_{win}_j{j}.parquet"
        if part.exists():
            continue
        ks_j = [k for k in KS if j + k <= deploy[-1]]
        X0 = sample_rejected(stream, models, j, n=cfg["n_per_q"], seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
        pd.DataFrame(flatten_records(res, j, ks_j)).to_parquet(part)
        print(f"[{win} {fr.qlabel(j)}] done ({time.time()-t0:.0f}s)",
              flush=True)
    rec = pd.concat([pd.read_parquet(PARTS / f"e8c_{win}_j{j}.parquet")
                     for j in issu], ignore_index=True)
    rec = rec[rec["ok"]].copy()
    # through-k survival; skipna=False so censored horizons stay NaN
    for k in KS:
        cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
        cols = [c for c in cols if c in rec]
        if len(cols) == k:
            rec[f"Sthru_{k}"] = rec[cols].min(axis=1, skipna=False)

    cal_js = issu[:N_CAL]
    eval_js = issu[N_CAL:]
    cal = rec[rec["j"].isin(cal_js)]
    w = {"n_per_q": cfg["n_per_q"], "crisis_onset": cfg["onset_label"],
         "vintages": [fr.qlabel(q) for q in qs],
         "deploy": [fr.qlabel(j) for j in deploy],
         "calibration_issuance": [fr.qlabel(j) for j in cal_js],
         "eval_issuance": [fr.qlabel(j) for j in eval_js],
         "I_at_k": {}, "margin_signal": {}, "coverage": {}}

    # invalidation context per generator (marginal Vreg, all issuance)
    for kind, g in rec.groupby("generator"):
        w["I_at_k"][kind] = {f"I@{k}": round(1 - float(g[f"Vreg_{k}"].mean()), 4)
                             for k in REPORT_KS
                             if f"Vreg_{k}" in g and g[f"Vreg_{k}"].notna().any()}

    # calibration-era margin-durability signal (comparable to E8 diagnostics:
    # pooled over generators, ok rows, Spearman(margin, Vreg_1))
    cs = cal.dropna(subset=["Vreg_1"])
    ms = {"n_cal": int(len(cs))}
    if len(cs) > 10:
        rho, p = spearmanr(cs["margin"], cs["Vreg_1"])
        ms["spearman_margin_Vreg1_pooled"] = round(float(rho), 4)
        ms["spearman_p"] = float(f"{p:.2e}")
        ms["per_generator"] = {
            kind: round(float(spearmanr(g["margin"], g["Vreg_1"])[0]), 4)
            for kind, g in cs.groupby("generator") if len(g) > 10}
    for k in REPORT_KS:
        col = f"Sthru_{k}"
        if col not in cal:
            continue
        c = cal.dropna(subset=[col])
        if not len(c):
            continue
        top = c[c["margin"] >= c["margin"].quantile(0.99)]
        ms[f"top1pct_survival_k{k}"] = (round(float(top[col].mean()), 4)
                                        if len(top) else None)
    w["margin_signal"] = ms

    # certificates: calm q(k), then per-quarter coverage + monitor + cert rate
    for k in REPORT_KS:
        col = f"Sthru_{k}"
        if col not in rec:
            continue
        c = cal.dropna(subset=[col])
        if not len(c):
            continue
        q_r = rcps_q(c["margin"].to_numpy(), (c[col] == 0).to_numpy(), ALPHA)
        cert_cal = c[c["margin"] >= q_r]
        e = {"q_rcps": round(q_r, 6) if np.isfinite(q_r) else None,
             "n_cal": int(len(c)),
             "cal_cert_rate": round(float((c["margin"] >= q_r).mean()), 4),
             "cal_coverage": (round(float(cert_cal[col].mean()), 4)
                              if len(cert_cal) else None)}
        cert_rate, cert_rate_tw, per_q, per_qw, n_cert = {}, {}, {}, {}, {}
        first_viol, alarm_j = None, None
        for j in issu:
            lbl = fr.qlabel(j)
            g_all = rec[rec["j"] == j]
            if len(g_all):
                cert_rate[lbl] = round(float((g_all["margin"] >= q_r).mean()), 4)
                tw = g_all[g_all["generator"] == "tweak"]
                if len(tw):
                    cert_rate_tw[lbl] = round(float((tw["margin"] >= q_r).mean()), 4)
            if j not in eval_js:
                continue
            g = g_all.dropna(subset=[col])
            certd = g[g["margin"] >= q_r]
            q_w = weighted_q(c[c[col] == 0], ALPHA, j)
            certw = g[g["margin"] >= q_w]
            if len(certw) >= 5:
                per_qw[lbl] = round(float(certw[col].mean()), 4)
            if len(certd) < 5:
                continue
            cov = float(certd[col].mean())
            per_q[lbl] = round(cov, 4)
            n_cert[lbl] = int(len(certd))
            if cov < 1 - ALPHA and first_viol is None:
                first_viol = j
            fails = int((certd[col] == 0).sum())
            p = binomtest(fails, len(certd), ALPHA,
                          alternative="greater").pvalue
            if p < 0.05 and alarm_j is None:
                alarm_j = j
        e.update({
            "cert_rate_per_quarter_pooled": cert_rate,
            "cert_rate_per_quarter_tweak": cert_rate_tw,
            "rcps_per_quarter": per_q, "rcps_n_certified": n_cert,
            "rcps_min": round(min(per_q.values()), 4) if per_q else None,
            "weighted_per_quarter": per_qw,
            "monitor": {
                "first_violation_issuance": fr.qlabel(first_viol)
                if first_viol is not None else None,
                "alarm_issuance": fr.qlabel(alarm_j)
                if alarm_j is not None else None,
                "alarm_calendar": fr.qlabel(alarm_j + k)
                if alarm_j is not None else None,
                "alarm_lag_quarters": (alarm_j - first_viol)
                if alarm_j is not None and first_viol is not None else None,
            }})
        w["coverage"][k] = e
    out["windows"][win] = w
    print(f"[{win}] margin signal:", json.dumps(w["margin_signal"]), flush=True)
    for k, e in w["coverage"].items():
        print(f"[{win}] k={k} q={e['q_rcps']} cal_cert={e['cal_cert_rate']} "
              f"min-cov={e['rcps_min']} monitor={e['monitor']}", flush=True)
        print(f"        series={e['rcps_per_quarter']}", flush=True)
    print(f"[{win}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=list(WINDOWS), default=None)
    args = ap.parse_args()
    t0 = time.time()
    outfile = RESULTS / f"{TAG}.json"
    out = {"experiment": TAG, "alpha": ALPHA, "gamma": GAMMA, "seed": SEED,
           "n_cal_quarters": N_CAL, "windows": {}}
    if outfile.exists():   # resume: keep previously finished windows
        try:
            prev = json.loads(outfile.read_text())
            out["windows"].update(prev.get("windows", {}))
        except Exception:
            pass
    wins = [args.window] if args.window else list(WINDOWS)
    for win in wins:
        run_window(win, WINDOWS[win], out)
        out["wall_s"] = round(time.time() - t0, 1)
        outfile.write_text(json.dumps(out, indent=2))
    print(f"E8c done in {time.time()-t0:.0f}s -> {outfile.name}", flush=True)
