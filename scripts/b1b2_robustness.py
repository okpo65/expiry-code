"""B1: model-class robustness — replay the baseline regime with a logistic
regression scorer (one-hot + scaling pipeline) instead of LightGBM, and
measure invalidation for the tweak/nice/roar portfolio.
B2: hyperparameter-policy regime — refit each cadence step with
champion-challenger HP selection (pick best of 3 candidates by AUC on the
most recent matured quarter) and compare lifetimes to the fixed-HP regime.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

from common import RESULTS, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import FIXED_HP, Deployed, Regime, score

KINDS = ["tweak", "nice", "roar"]
JS = list(range(2014 * 4 + 0, 2016 * 4 + 3 + 1))
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))
KS = list(range(1, 9))
N = 300
SEED = 42

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)


def build_sequence_custom(make_model, tag: str) -> dict:
    """Rolling refits with an arbitrary model factory make_model(train_df)."""
    all_periods = sorted(stream)
    out, current = {}, None
    for j in DEPLOY:
        due = current is None or (j - DEPLOY[0]) % regime.cadence == 0
        if due:
            avail = [p for p in all_periods if p <= j - regime.maturity_lag]
            avail = avail[-8:]
            train = pd.concat([stream[p] for p in avail], ignore_index=True)
            model = make_model(train)
            pool = stream[j][spec.features]
            tau = float(np.quantile(score(model, pool), regime.reject_rate))
            current = Deployed(model=model, tau=tau, trained_at=j,
                               train_periods=list(avail))
        out[j] = current
    print(f"[{tag}] sequence built ({time.time()-t0:.0f}s)", flush=True)
    return out


def run_e1_lite(models, tag: str) -> pd.DataFrame:
    recs = []
    for j in JS:
        ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
        X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
        ctx = make_ctx(stream, models, j, spec, seed=SEED)
        res = run_portfolio(KINDS, models, j, X0, ctx, ks_j)
        recs += flatten_records(res, j, ks_j)
        print(f"  [{tag} {qlabel(j)}] ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    ok = df[df["ok"]]
    out = {}
    for g, gg in ok.groupby("generator"):
        out[g] = {f"I@{k}": round(1 - float(gg[f"Vreg_{k}"].mean()), 4)
                  for k in (1, 4, 8)}
        # median lifetime
        surv = [float(gg[f"Vreg_{k}"].mean()) for k in KS]
        out[g]["median_lifetime_q"] = next(
            (k for k, s in zip(KS, surv) if s < 0.5), ">8")
    return out


# ---- B1: logistic regression scorer -----------------------------------------
def make_logreg(train: pd.DataFrame):
    pre = ColumnTransformer([
        ("num", StandardScaler(), spec.cont),
        ("cat", OneHotEncoder(handle_unknown="ignore"), spec.cat)])
    m = Pipeline([("pre", pre),
                  ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    m.fit(train[spec.features], train["Y"])
    return m


lr_models = build_sequence_custom(make_logreg, "B1-logreg")
b1 = run_e1_lite(lr_models, "B1")
print("B1 (logistic):", json.dumps(b1), flush=True)

# ---- B2: champion-challenger HP policy --------------------------------------
HP_GRID = [dict(FIXED_HP),
           {**FIXED_HP, "num_leaves": 63, "learning_rate": 0.1,
            "n_estimators": 200},
           {**FIXED_HP, "num_leaves": 15, "learning_rate": 0.03,
            "n_estimators": 500, "min_child_samples": 100}]


def make_lgbm_tuned(train: pd.DataFrame):
    # champion-challenger: evaluate candidates on the most recent matured
    # quarter (temporal holdout), promote the best
    cut = int(len(train) * 0.85)
    tr, va = train.iloc[:cut], train.iloc[cut:]
    best, best_auc = None, -1.0
    for hp in HP_GRID:
        m = LGBMClassifier(random_state=SEED, **hp)
        m.fit(tr[spec.features], tr["Y"], categorical_feature=spec.cat)
        auc = roc_auc_score(va["Y"], score(m, va[spec.features]))
        if auc > best_auc:
            best, best_auc = m, auc
    best.fit(train[spec.features], train["Y"], categorical_feature=spec.cat)
    return best


hp_models = build_sequence_custom(make_lgbm_tuned, "B2-hp")
b2 = run_e1_lite(hp_models, "B2")
print("B2 (HP-retuned):", json.dumps(b2), flush=True)

(RESULTS / "b1b2_robustness.json").write_text(json.dumps(
    {"B1_logistic": b1, "B2_hp_retuned": b2,
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"B1+B2 done in {time.time()-t0:.0f}s", flush=True)
