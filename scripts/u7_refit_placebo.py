"""U7: same-data refit placebo — noise floors for E1 invalidation and E5 churn.

How much k=1 invalidation (and SHAP top-3 churn)
survives a placebo retrain on the IDENTICAL training window and data, varying
only model-training randomness? Without this, temporal invalidation/churn
cannot be attributed to time rather than refit noise (cf. Lin & Wang 2025 on
top-k SHAP churn under random retrains on static data).

Randomness source (verified): the training pipeline is bit-deterministic given
(data, seed) — a same-seed refit reproduces the deployed model exactly
(max |score diff| = 0). The only training randomness that varies in practice is
LightGBM `random_state`, which seeds the stochasticity actually enabled in
FIXED_HP: per-iteration row bagging (subsample=0.9, subsample_freq=1) and
per-tree feature subsampling (colsample_bytree=0.9). Siblings therefore vary
`random_state` only; data, window, HP, and row order are identical.

Part 1 (recourse placebo): for each issuance quarter j (2014Q1-2016Q4, as E1),
train K=5 siblings on base[j].train_periods, regenerate the E1 recourse
portfolio at j (same seeds/config as e1_lc.py), and measure the fraction of
issued-valid points each sibling invalidates AT j (zero drift).
  - reg analogue: sibling gets its own rate cutoff (20% quantile on the same
    applicant pool), mirroring V_reg semantics used by E1's I@k.
  - fix analogue: deployed tau frozen, mirroring V_fix.
Temporal I@1 (V_reg vs m_{j+1}) is recomputed on the SAME regenerated points so
placebo/temporal is apples-to-apples; E1-records pooled I@1 reported alongside.

Part 2 (SHAP placebo): E5-style top-3 SHAP reason codes on the same rejected
samples (sample_rejected, seed 42, N=300/quarter); Jaccard between deployed
model and each same-data sibling = churn with zero drift, next to E5's
temporal Jaccard@k curve.

Output: results/u7_refit_placebo.json (+ per-quarter parts in results/u7_parts).
Does not modify any existing cache or results.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from common import RESULTS, cached_sequence
from expiry.generators import generate
from expiry.harness import make_ctx, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.metrics import jaccard_topk, reason_topk
from expiry.retrain import FIXED_HP, Regime, score

N = 300
SEED = 42
JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))       # 2014Q1..2016Q4 (as E1)
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KINDS = ["dice", "tweak", "nice", "roar"]
SIB_SEEDS = [101, 202, 303, 404, 505]                   # K=5 siblings
TOPK = 3

t0 = time.time()
spec = lc_spec()
print("loading stream...", flush=True)
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)
models = cached_sequence("lc", stream, spec, regime, DEPLOY, SEED)

PARTS = RESULTS / "u7_parts"
PARTS.mkdir(exist_ok=True)


def fit_sibling(train: pd.DataFrame, seed: int) -> LGBMClassifier:
    m = LGBMClassifier(random_state=seed, **FIXED_HP)
    m.fit(train[spec.features], train["Y"], categorical_feature=spec.cat)
    return m


def write_atomic(df: pd.DataFrame, path, retries: int = 3):
    """Concurrent-run-safe parquet write: temp file + rename, with retry."""
    for a in range(retries):
        try:
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            df.to_parquet(tmp)
            os.replace(tmp, path)
            return
        except OSError:
            if a == retries - 1:
                raise
            time.sleep(2.0 * (a + 1))


# determinism check at the first quarter: same-seed refit must be bit-identical
det = None

for j in JS:
    part = PARTS / f"u7_j{j}.parquet"
    spart = PARTS / f"u7_shap_j{j}.json"
    if part.exists() and spart.exists():
        print(f"[{qlabel(j)}] cached part, skipping", flush=True)
        continue
    dep = models[j]
    train = pd.concat([stream[p] for p in dep.train_periods],
                      ignore_index=True)
    pool = stream[j][spec.features]
    sibs = []
    for s in SIB_SEEDS:
        m = fit_sibling(train, s)
        tau_s = float(np.quantile(score(m, pool), regime.reject_rate))
        sibs.append((s, m, tau_s))
    if det is None:
        m_same = fit_sibling(train, SEED)
        det = {"quarter": qlabel(j),
               "max_abs_score_diff_same_seed_refit":
                   float(np.abs(score(m_same, pool)
                                - score(dep.model, pool)).max())}
        print("determinism check:", det, flush=True)
    print(f"[{qlabel(j)}] {len(SIB_SEEDS)} siblings trained "
          f"({time.time()-t0:.0f}s)", flush=True)

    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)

    # ---- Part 2: SHAP top-3 placebo churn on the same rejected sample ------
    if not spart.exists():
        codes_dep = reason_topk(dep.model, X0, spec, k=TOPK)
        jac = {str(s): round(jaccard_topk(codes_dep,
                                          reason_topk(m, X0, spec, k=TOPK)), 4)
               for s, m, _ in sibs}
        spart.write_text(json.dumps({"j": j, "jaccard_per_sibling": jac}))
        print(f"[{qlabel(j)}] shap placebo jaccard: {jac}", flush=True)

    # ---- Part 1: recourse placebo -------------------------------------------
    if not part.exists():
        rows = []
        for kind in KINDS:
            xp = generate(kind, dep.model, dep.tau, X0, ctx,
                          target_margin=0.0)
            okrow = xp.notna().all(axis=1)
            Xv = xp[okrow]
            if not len(Xv):
                continue
            rec = pd.DataFrame(
                {"j": j, "kind": kind,
                 "margin": score(dep.model, Xv) - dep.tau}, index=Xv.index)
            # temporal k=1 on the same points (V_reg and V_fix)
            if j + 1 in models:
                m1 = models[j + 1]
                s1 = score(m1.model, Xv)
                rec["Vtemp_reg_1"] = (s1 >= m1.tau).astype(float)
                rec["Vtemp_fix_1"] = (s1 >= dep.tau).astype(float)
            # placebo: each same-data sibling at the SAME quarter (zero drift)
            for s, m, tau_s in sibs:
                ss = score(m, Xv)
                rec[f"Vsib{s}_reg"] = (ss >= tau_s).astype(float)
                rec[f"Vsib{s}_fix"] = (ss >= dep.tau).astype(float)
            rows.append(rec)
        write_atomic(pd.concat(rows, ignore_index=True), part)
        print(f"[{qlabel(j)}] generated+scored ({time.time()-t0:.0f}s)",
              flush=True)

# =========================== aggregation =====================================
df = pd.concat([pd.read_parquet(PARTS / f"u7_j{j}.parquet") for j in JS],
               ignore_index=True)
write_atomic(df, RESULTS / "u7_refit_placebo_records.parquet")

# E1 pooled temporal I@1 from the canonical records, for reference
e1 = pd.read_parquet(RESULTS / "e1_lc_records.parquet")
e1 = e1[e1["ok"]]
e1_I1 = {k: round(1 - float(g["Vreg_1"].mean()), 4)
         for k, g in e1.groupby("generator")}

part1 = {}
for kind, g in df.groupby("kind"):
    reg = [1 - float(g[f"Vsib{s}_reg"].mean()) for s in SIB_SEEDS]
    fix = [1 - float(g[f"Vsib{s}_fix"].mean()) for s in SIB_SEEDS]
    temp_reg = 1 - float(g["Vtemp_reg_1"].mean())
    temp_fix = 1 - float(g["Vtemp_fix_1"].mean())
    part1[kind] = {
        "n_points": int(len(g)),
        "placebo_I1_reg_mean": round(float(np.mean(reg)), 4),
        "placebo_I1_reg_per_sibling": [round(v, 4) for v in reg],
        "placebo_I1_fix_mean": round(float(np.mean(fix)), 4),
        "temporal_I1_reg_same_points": round(temp_reg, 4),
        "temporal_I1_fix_same_points": round(temp_fix, 4),
        "temporal_I1_reg_e1_records": e1_I1.get(kind),
        "placebo_share_of_temporal_reg":
            round(float(np.mean(reg)) / temp_reg, 4) if temp_reg > 0 else None,
        "drift_only_I1_reg":
            round(temp_reg - float(np.mean(reg)), 4),
    }
    print(f"{kind}: placebo I@1(reg) {np.mean(reg):.3f} "
          f"vs temporal {temp_reg:.3f} "
          f"(share {np.mean(reg)/max(temp_reg,1e-9):.2f})", flush=True)

# per-quarter placebo (reg), tweak
perq = {}
for (j, kind), g in df.groupby(["j", "kind"]):
    perq.setdefault(kind, {})[qlabel(j)] = round(
        float(np.mean([1 - g[f"Vsib{s}_reg"].mean() for s in SIB_SEEDS])), 4)

# ---- Part 2 aggregation ------------------------------------------------------
shap_parts = [json.loads((PARTS / f"u7_shap_j{j}.json").read_text())
              for j in JS]
allj = [v for p in shap_parts for v in p["jaccard_per_sibling"].values()]
per_sib = {str(s): round(float(np.mean(
    [p["jaccard_per_sibling"][str(s)] for p in shap_parts])), 4)
    for s in SIB_SEEDS}
e5 = json.loads((RESULTS / "e5_lc.json").read_text())
part2 = {
    "placebo_jaccard_top3_mean": round(float(np.mean(allj)), 4),
    "placebo_jaccard_top3_min_quarter": round(float(np.min(allj)), 4),
    "placebo_jaccard_top3_per_sibling_mean": per_sib,
    "per_quarter": {qlabel(p["j"]): p["jaccard_per_sibling"]
                    for p in shap_parts},
    "e5_temporal_jaccard_top3": e5["jaccard_top3"],
    "implied_placebo_churn": round(1 - float(np.mean(allj)), 4),
    "e5_temporal_churn_k1": round(1 - e5["jaccard_top3"]["1"], 4)
    if "1" in e5["jaccard_top3"] else None,
}

out = {
    "experiment": "U7-refit-placebo",
    "design": {
        "n_per_q": N, "js": [qlabel(j) for j in JS],
        "sibling_seeds": SIB_SEEDS, "regime": regime.key,
        "randomness_varied": "LightGBM random_state only (seeds bagging "
            "subsample=0.9/freq=1 and colsample_bytree=0.9); identical "
            "training window, data, row order, and HP",
        "determinism_check_same_seed_refit": det,
        "tau_placebo": "reg: sibling's own 20% rate quantile on the same "
                       "applicant pool; fix: deployed tau frozen",
    },
    "part1_recourse_placebo": part1,
    "part1_per_quarter_reg": perq,
    "part2_shap_placebo": part2,
    "wall_s": round(time.time() - t0, 1),
}
(RESULTS / "u7_refit_placebo.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in
                  ("part1_recourse_placebo", "part2_shap_placebo")}, indent=2),
      flush=True)
print(f"U7 done in {time.time()-t0:.0f}s", flush=True)
