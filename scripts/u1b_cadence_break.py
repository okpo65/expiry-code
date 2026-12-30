"""U1b: breaking-point search, scenario C/D — retraining CADENCE SWITCH.

E2 shows cadence is the dominant regime factor for recourse lifetime, yet U1's
two breaks (model-class swap, cutoff tightening) never touch it. U1b injects a
mid-stream cadence switch at the same SWITCH=2016Q3 and asks whether RCPS
certificates calibrated under the pre-switch cadence survive it.

Scenarios (unannounced at issuance time, mirroring u1_break_lc.py):
  C. quarterly -> annual  (cadence 1 -> 4): pre-switch world = the E1/U1 base
     quarterly sequence; calibration identical to U1 (e1 records, j'+k<SWITCH).
  D. annual -> quarterly  (cadence 4 -> 1): pre-switch world = the E2 annual
     sequence (c4_sliding8_rate); recourse + calibration records generated in
     that world (e1 is quarterly and cannot calibrate it).

SPLICE CONVENTION: the switch takes effect with a scheduled retrain AT the
switch quarter; subsequent retrains follow the new cadence anchored at SWITCH
(due when (j - SWITCH) % new_cadence == 0). This matches u1's swap-A anchoring
and models a lender that deploys the policy change together with a fresh
retrain. Because window/cutoff/maturity/seed are unchanged, the model+tau an
annual lender would produce at any retrain quarter is exactly the cached
quarterly sequence's entry at that quarter, so both spliced sequences are
assembled read-only from the E2 caches:
  C (Q->A): j < SWITCH: c1[j];  j >= SWITCH: c1[a], a = SWITCH+4*((j-SWITCH)//4)
            (retrains 2016Q3, 2017Q3, 2018Q3; tau carried between retrains).
  D (A->Q): j < SWITCH: c4[j];  j >= SWITCH: c1[j]
            (retrains every quarter from 2016Q3 on).

Design otherwise identical to U1: recourse issued in the PRE-break world (base
m_j, same seeds as E1 -> identical points for scenario C), RCPS calibration for
horizon k on transitions fully matured before SWITCH (j' + k < SWITCH),
evaluation re-scores the same points under base / spliced sequences. Detector:
per issuance-quarter exact one-sided binomial test of certified through-k
failures against alpha; alarm at p<0.05; delay = (first alarmed j + k) - SWITCH.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binomtest

from common import RESULTS, cached_sequence
from expiry.generators import generate
from expiry.harness import make_ctx, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Regime, score

N = 300
SEED = 42
JS_EVAL = list(range(2015 * 4 + 2, 2017 * 4 + 3 + 1))   # issuance 2015Q3..2017Q4 (= U1)
JS_ANN = list(range(2014 * 4 + 0, 2017 * 4 + 3 + 1))    # annual world: calib + eval
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
KINDS = ["dice", "tweak", "nice", "roar"]
ALPHA = 0.1
SWITCH = 2016 * 4 + 2                                   # 2016Q3 (= U1)
CAD_SLOW = 4                                            # annual, in quarters

# worker mode: `u1b_cadence_break.py --parts-only {q|a} LO HI` builds only the
# given slice of that world's part files, then exits (parallel generation;
# parts are deterministic given SEED, written atomically, skipped if present).
PARTS_ONLY, LO, HI = None, None, None
if len(sys.argv) > 1 and sys.argv[1] == "--parts-only":
    PARTS_ONLY, LO, HI = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
c1 = cached_sequence("lc", stream, spec,
                     Regime(cadence=1, window="sliding8", cutoff="rate",
                            maturity_lag=12), DEPLOY, SEED)
c4 = cached_sequence("lc", stream, spec,
                     Regime(cadence=CAD_SLOW, window="sliding8", cutoff="rate",
                            maturity_lag=12), DEPLOY, SEED)
assert all(c1[j].trained_at == j for j in DEPLOY), "c1 must retrain every quarter"
print("c4 retrain schedule:",
      sorted({qlabel(d.trained_at) for d in c4.values()}), flush=True)


def qa(j):  # scenario C deployed model at calendar quarter j (quarterly -> annual)
    if j < SWITCH:
        return c1[j]
    return c1[SWITCH + CAD_SLOW * ((j - SWITCH) // CAD_SLOW)]


def aq(j):  # scenario D deployed model at calendar quarter j (annual -> quarterly)
    return c4[j] if j < SWITCH else c1[j]


for name, seq in (("C Q->A", qa), ("D A->Q", aq)):
    sched = []
    for j in DEPLOY:
        d = seq(j)
        if not sched or sched[-1] != d.trained_at:
            sched.append(d.trained_at)
    print(f"splice {name}: retrains at {[qlabel(a) for a in sched]}", flush=True)

# ---- generate recourse in each PRE-break world, score under all sequences ----
PARTS = RESULTS / "u1b_parts"
PARTS.mkdir(exist_ok=True)


def build_parts(prefix, js, issue_seq, val_seqs):
    """issue_seq: j -> Deployed used for issuance (pre-break world).
    val_seqs: {colname: (j -> Deployed)} validity sequences to score."""
    for j in js:
        part = PARTS / f"{prefix}_j{j}.parquet"
        if part.exists():
            print(f"[{prefix} {qlabel(j)}] cached, skipping", flush=True)
            continue
        models = {jj: issue_seq(jj) for jj in DEPLOY}
        rows = []
        X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        base_j = issue_seq(j)
        for kind in KINDS:
            xp = generate(kind, base_j.model, base_j.tau, X0, ctx,
                          target_margin=0.0)
            okrow = xp.notna().all(axis=1)
            Xv = xp[okrow]
            if not len(Xv):
                continue
            margin = score(base_j.model, Xv) - base_j.tau
            rec = pd.DataFrame({"j": j, "kind": kind, "margin": margin},
                               index=Xv.index)
            for k in KS:
                if j + k > DEPLOY[-1]:
                    continue
                for col, seq in val_seqs.items():
                    m = seq(j + k)
                    rec[f"{col}_{k}"] = (score(m.model, Xv) >= m.tau).astype(float)
            rows.append(rec)
        tmp = part.with_suffix(".tmp")
        pd.concat(rows, ignore_index=True).to_parquet(tmp)
        tmp.rename(part)                     # atomic: readers never see partials
        print(f"[{prefix} {qlabel(j)}] generated+scored ({time.time()-t0:.0f}s)",
              flush=True)
    return pd.concat([pd.read_parquet(PARTS / f"{prefix}_j{j}.parquet")
                      for j in js], ignore_index=True)


Q_ARGS = ("u1b_q", JS_EVAL, lambda j: c1[j],
          {"Vq": lambda j: c1[j], "VswQA": qa})
A_ARGS = ("u1b_a", JS_ANN, lambda j: c4[j],
          {"Va": lambda j: c4[j], "VswAQ": aq})

if PARTS_ONLY:
    pfx, js, iss, vals = Q_ARGS if PARTS_ONLY == "q" else A_ARGS
    build_parts(pfx, js[LO:HI], iss, vals)
    print(f"parts-only {PARTS_ONLY}[{LO}:{HI}] done in {time.time()-t0:.0f}s",
          flush=True)
    sys.exit(0)

# scenario C world: issued under quarterly base (same points as U1/E1 seeds)
dfq = build_parts(*Q_ARGS)
# scenario D world: issued under annual base; extra early quarters feed calibration
dfa = build_parts(*A_ARGS)

for df, vs in ((dfq, ("Vq", "VswQA")), (dfa, ("Va", "VswAQ"))):
    for v in vs:
        for k in KS:
            cols = [f"{v}_{kk}" for kk in range(1, k + 1)]
            if all(c in df for c in cols):
                df[f"S{v}_{k}"] = df[cols].min(axis=1, skipna=False)
dfq.to_parquet(RESULTS / "u1b_q_records.parquet")
dfa.to_parquet(RESULTS / "u1b_a_records.parquet")

# ---- pre-break RCPS calibration (j' + k < SWITCH), one per pre-break world ----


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


# quarterly world: identical to U1 (e1 records, read-only)
e1 = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
e1 = e1[e1["ok"]].copy()
for k in KS:
    e1[f"Sthru_{k}"] = e1[[f"Vreg_{kk}" for kk in range(1, k + 1)]].min(axis=1)
qk_q = {}
for k in KS:
    c = e1[(e1["j"] + k < SWITCH)].dropna(subset=[f"Sthru_{k}"])
    qk_q[k] = rcps_q(c, f"Sthru_{k}", ALPHA) if len(c) else float("inf")
print("pre-break q(k) quarterly world (should match U1):",
      {k: round(v, 4) for k, v in qk_q.items()}, flush=True)

# annual world: from the u1b_a records' pure-annual survival
qk_a = {}
for k in KS:
    c = dfa[(dfa["j"] + k < SWITCH)].dropna(subset=[f"SVa_{k}"])
    qk_a[k] = rcps_q(c, f"SVa_{k}", ALPHA) if len(c) else float("inf")
print("pre-break q(k) annual world:",
      {k: round(v, 4) for k, v in qk_a.items()}, flush=True)

# ---- coverage + detector (identical mechanics to U1, plus per-quarter series) --
out = {"experiment": "U1b-cadence-break", "alpha": ALPHA,
       "switch": qlabel(SWITCH), "cadences": {"fast": 1, "slow": CAD_SLOW},
       "splice": "retrain at SWITCH, then new cadence anchored at SWITCH; "
                 "pre-switch models from old-cadence sequence "
                 "(both from E2 caches, window/cutoff/maturity/seed unchanged)",
       "q_prebreak_quarterly": {k: round(v, 4) for k, v in qk_q.items()},
       "q_prebreak_annual": {k: round(v, 4) for k, v in qk_a.items()},
       "scenarios": {}}

RUNS = [("Vq_base", dfq, "Vq", qk_q),      # no-break quarterly (sanity = U1 Vbase)
        ("VswQA", dfq, "VswQA", qk_q),     # C: quarterly -> annual
        ("Va_base", dfa, "Va", qk_a),      # no-break annual (sanity)
        ("VswAQ", dfa, "VswAQ", qk_a)]     # D: annual -> quarterly

for name, df, v, qk in RUNS:
    eval_df = df[df["j"].isin(JS_EVAL)]    # uniform issuance window (= U1)
    per_k = {}
    for k in KS:
        col = f"S{v}_{k}"
        if col not in eval_df or not np.isfinite(qk[k]):
            continue
        cert = eval_df[(eval_df["margin"] >= qk[k]) & eval_df[col].notna()]
        if not len(cert):
            continue
        cross = cert[cert["j"] + k >= SWITCH]
        pre = cert[cert["j"] + k < SWITCH]
        e = {"cov_all": round(float(cert[col].mean()), 4),
             "cov_precross": round(float(pre[col].mean()), 4) if len(pre) else None,
             "cov_crossing": round(float(cross[col].mean()), 4) if len(cross) else None,
             "n_crossing": len(cross)}
        # per-issuance-quarter coverage series + detector
        alarm_j = None
        series = {}
        for j in sorted(cert["j"].unique()):
            g = cert[cert["j"] == j]
            series[qlabel(int(j))] = [round(float(g[col].mean()), 4), len(g)]
            fails = int((g[col] == 0).sum())
            if len(g) >= 5:
                p = binomtest(fails, len(g), ALPHA, alternative="greater").pvalue
                if p < 0.05 and alarm_j is None:
                    alarm_j = int(j)
        e["cov_by_issuance"] = series
        post = [c for q, (c, n) in series.items()
                if (int(q[:4]) * 4 + int(q[-1]) - 1) + k >= SWITCH and n >= 30]
        if post:
            e["min_cov_postswitch"] = round(min(post), 4)
        if alarm_j is not None:
            e["alarm_issuance"] = qlabel(alarm_j)
            e["alarm_calendar"] = qlabel(alarm_j + k)
            e["detect_delay_q"] = alarm_j + k - SWITCH
        per_k[k] = e
    out["scenarios"][name] = per_k
    print(f"== {name} ==", flush=True)
    for k, e in per_k.items():
        print(f"  k={k}: all={e['cov_all']} pre={e['cov_precross']} "
              f"cross={e['cov_crossing']} (n={e['n_crossing']}) "
              f"min_post={e.get('min_cov_postswitch')} "
              f"alarm={e.get('alarm_calendar')} delay={e.get('detect_delay_q')}",
              flush=True)

out["wall_s"] = round(time.time() - t0, 1)
(RESULTS / "u1b_cadence_break.json").write_text(json.dumps(out, indent=2))
print(f"U1b done in {time.time()-t0:.0f}s", flush=True)
