"""E8: Freddie Mac crisis-spanning stress test.

Runs the EXPIRY pipeline on Freddie Standard-dataset vintages across the two
crisis windows and asks a question LC cannot answer:
does a real macroeconomic break (2008 GFC, 2020 COVID) defeat certificates
calibrated on pre-crisis transitions, and does weighted conformal help?

Per window: rolling LGBM regime (quarterly cadence, sliding 8q, rate cutoff,
maturity_lag=8 for the D90-in-24M label), tweak/nice/roar portfolio, E1-style
invalidation + E3b-style RCPS survival coverage calibrated on the window's
first four issuance quarters and evaluated per quarter across the crisis.

Usage:
  python e8_freddie.py             # runs on data/freddie/raw/*.zip
  python e8_freddie.py --selftest  # synthesizes Freddie-format zips with an
                                   # injected 2008-style break, runs end to end
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from common import RESULTS, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.retrain import Regime, build_sequence
import expiry.freddie as fr

KINDS = ["tweak", "nice", "roar"]
KS = list(range(1, 9))
ALPHA = 0.1
GAMMA = 0.8
N = 300
SEED = 42
# gfc window matches the downloaded vintages (2008Q1-2013Q4): models train on
# crisis-era vintages first and slide into recovery-era ones, so the sequence
# traverses the crisis->recovery label-distribution shift. covid needs
# 2018-2019 (+2022) vintages and is skipped until they are downloaded.
WINDOWS = {"gfc": (2008 * 4, 2013 * 4 + 3), "covid": (2018 * 4, 2022 * 4 + 3)}


def rcps_q(mu, inv, alpha):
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
    """Conservative recency-weighted quantile of invalid margins."""
    if not len(d):
        return 0.0
    mu = d["margin"].to_numpy()
    w = GAMMA ** (j_test - d["j"].to_numpy())
    order = np.argsort(mu)
    mu, w = mu[order], w[order]
    cum = np.cumsum(w) / (w.sum() + w.max())
    idx = np.searchsorted(cum, 1 - alpha, side="left")
    return float(mu[min(idx, len(mu) - 1)]) if idx < len(mu) else float(mu[-1])


def run_window(win: str, qs: list[int], n_per_q: int, out: dict) -> None:
    t0 = time.time()
    spec = fr.freddie_spec()
    stream = fr.load_stream(quarters=qs, max_loans_per_q=20000, seed=SEED)
    have = sorted(stream)
    regime = Regime(cadence=1, window="sliding8", cutoff="rate",
                    maturity_lag=8)
    deploy = [q for q in have if q >= have[0] + 8]
    if len(deploy) < 4:
        print(f"[{win}] not enough matured quarters, skipping", flush=True)
        return
    models = build_sequence(stream, spec, regime, deploy, seed=SEED)
    issu = [j for j in deploy if j < deploy[-1]]
    parts = PARTS   # tag-namespaced so selftest parts never leak into real runs
    parts.mkdir(exist_ok=True)
    for j in issu:
        part = parts / f"e8_{win}_j{j}.parquet"
        if part.exists():
            continue
        ks_j = [k for k in KS if j + k <= deploy[-1]]
        X0 = sample_rejected(stream, models, j, n=n_per_q, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
        pd.DataFrame(flatten_records(res, j, ks_j)).to_parquet(part)
        print(f"[{win} {fr.qlabel(j)}] done ({time.time()-t0:.0f}s)",
              flush=True)
    rec = pd.concat([pd.read_parquet(parts / f"e8_{win}_j{j}.parquet")
                     for j in issu], ignore_index=True)
    rec = rec[rec["ok"]].copy()
    for k in KS:
        cols = [f"Vreg_{kk}" for kk in range(1, k + 1)]
        cols = [c for c in cols if c in rec]
        if len(cols) == k:
            rec[f"Sthru_{k}"] = rec[cols].min(axis=1, skipna=False)

    w = {"issuance": [fr.qlabel(j) for j in issu], "I_at_k": {}, "coverage": {}}
    for kind, g in rec.groupby("generator"):
        w["I_at_k"][kind] = {f"I@{k}": round(1 - float(g[f"Vreg_{k}"].mean()), 4)
                             for k in (1, 2, 4, 8) if f"Vreg_{k}" in g}
    cal_js = issu[:4]
    cal = rec[rec["j"].isin(cal_js)]
    for k in (1, 2, 4, 8):
        col = f"Sthru_{k}"
        if col not in rec:
            continue
        c = cal.dropna(subset=[col])
        q_r = rcps_q(c["margin"].to_numpy(), (c[col] == 0).to_numpy(), ALPHA)
        per_q, per_qw = {}, {}
        for j in issu[4:]:
            g = rec[(rec["j"] == j)].dropna(subset=[col])
            cert = g[g["margin"] >= q_r]
            if len(cert) >= 5:
                per_q[fr.qlabel(j)] = round(float(cert[col].mean()), 4)
            q_w = weighted_q(c[c[col] == 0], ALPHA, j)
            certw = g[g["margin"] >= q_w]
            if len(certw) >= 5:
                per_qw[fr.qlabel(j)] = round(float(certw[col].mean()), 4)
        w["coverage"][k] = {
            "q_rcps": round(q_r, 4), "cal": [fr.qlabel(j) for j in cal_js],
            "rcps_per_quarter": per_q,
            "rcps_min": round(min(per_q.values()), 4) if per_q else None,
            "weighted_per_quarter": per_qw}
    out["windows"][win] = w
    print(f"[{win}] I@k:", json.dumps(w["I_at_k"]), flush=True)
    for k, v in w["coverage"].items():
        print(f"[{win}] k={k} q={v['q_rcps']} min-cov={v['rcps_min']} "
              f"series={v['rcps_per_quarter']}", flush=True)


# ---------------------------------------------------------------- selftest --
def make_synthetic_raw(dst: Path) -> None:
    """Freddie-format zips, 2005Q1-2010Q4, with a 2008 FICO-regime break."""
    rng = np.random.default_rng(0)
    dst.mkdir(parents=True, exist_ok=True)
    for q in range(2005 * 4, 2010 * 4 + 4):
        yr, qq = q // 4, q % 4 + 1
        n = 2000
        crisis = q >= 2008 * 4
        fico = rng.normal(720 - 25 * crisis, 55, n).clip(300, 850)
        dti = rng.normal(38 + 6 * crisis, 9, n).clip(1, 64)
        ltv = rng.normal(72 + 8 * crisis, 14, n).clip(6, 100)
        cltv = (ltv + rng.uniform(0, 12, n)).clip(6, 130)
        upb = rng.lognormal(12.2, 0.4, n).clip(2e4, 1.2e6)
        rate = rng.normal(6.0, 0.8, n).clip(2, 12)
        z = (-(fico - 700) / 60 + (dti - 38) / 15 + (ltv - 72) / 30
             + 2.2 * crisis - 2.0)
        d90 = rng.uniform(size=n) < 1 / (1 + np.exp(-z))
        rows_o, rows_p = [], []
        for i in range(n):
            seq = f"F{yr % 100:02d}Q{qq}{i:07d}"
            o = [""] * 32
            o[0] = f"{fico[i]:.0f}"; o[7] = rng.choice(["P", "S", "I"])
            o[8] = f"{cltv[i]:.0f}"; o[9] = f"{dti[i]:.0f}"
            o[10] = f"{upb[i]:.0f}"; o[11] = f"{ltv[i]:.0f}"
            o[12] = f"{rate[i]:.3f}"; o[16] = rng.choice(["CA", "TX", "NY", "FL"])
            o[19] = seq; o[20] = rng.choice(["P", "C", "N"])
            rows_o.append("|".join(o))
            when = rng.integers(3, 24) if d90[i] else None
            for m in range(0, 25, 3):
                ym = (yr * 12 + (qq - 1) * 3 + m)
                p = [""] * 8
                p[0] = seq; p[1] = f"{ym // 12}{ym % 12 + 1:02d}"
                p[3] = "3" if (when is not None and m >= when) else "0"
                rows_p.append("|".join(p))
        with zipfile.ZipFile(dst / f"historical_data_{yr}Q{qq}.zip", "w",
                             zipfile.ZIP_DEFLATED) as z_:
            z_.writestr(f"historical_data_{yr}Q{qq}.txt", "\n".join(rows_o))
            z_.writestr(f"historical_data_time_{yr}Q{qq}.txt",
                        "\n".join(rows_p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.selftest:
        tmp = RESULTS / "e8_selftest_raw"
        make_synthetic_raw(tmp)
        fr.RAW = tmp
        n_per_q = 50
        tag = "e8_selftest"
    else:
        n_per_q = N
        tag = "e8_freddie"
    PARTS = RESULTS / f"{tag}_parts"
    avail = sorted(fr.available_quarters())
    if not avail:
        sys.exit(f"no Freddie zips found under {fr.RAW} — see README.md")
    print("available vintages:", [fr.qlabel(q) for q in avail], flush=True)
    out = {"experiment": tag, "alpha": ALPHA, "n_per_q": n_per_q,
           "windows": {}}
    for win, (lo, hi) in WINDOWS.items():
        qs = [q for q in avail if lo <= q <= hi]
        if len(qs) >= 12:
            run_window(win, qs, n_per_q, out)
        else:
            print(f"[{win}] only {len(qs)} vintages in range, skipping",
                  flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    (RESULTS / f"{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"E8 done in {time.time()-t0:.0f}s -> {tag}.json", flush=True)
