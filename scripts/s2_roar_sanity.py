"""S2: ROAR sanity check in its native (linear) setting.

In the paper's E4 sweep, ROAR-on-LightGBM validity is flat in rho (the
surrogate shift radius) because ROAR optimizes a distilled linear surrogate
of a non-linear scorer. S2 rules out a broken reimplementation: replay the
base regime (c1_sliding8_rate) with a LOGISTIC-REGRESSION scorer (as B1
does), where the distilled linear surrogate is essentially exact, and sweep
rho in {0.05, 0.1, 0.2, 0.4}. If the rho knob monotonically moves issuance
margin / cost / validity@k there, our ROAR is faithful and the GBDT flatness
is surrogate mismatch, not a bug. GBDT reference numbers are read from the
cached e4_lc_records.parquet (no GBDT re-run).
"""
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CACHE, RESULTS, flatten_records
from expiry.harness import make_ctx, run_portfolio, sample_rejected
from expiry.lc import lc_spec, load_stream, qlabel
from expiry.retrain import Deployed, Regime, score

N = 300
SEED = 42
JS = list(range(2015 * 4 + 2, 2016 * 4 + 1 + 1))        # 2015Q3..2016Q2
DEPLOY = list(range(2014 * 4 + 0, 2018 * 4 + 3 + 1))    # 2014Q1..2018Q4
KS = list(range(1, 9))
RHOS = [0.05, 0.10, 0.20, 0.40]
ARMS = [("tweak_std", "tweak", {})] + [
    (f"roar_r{int(r * 100):02d}", "roar", {"rho": r}) for r in RHOS]

t0 = time.time()
spec = lc_spec()
stream = load_stream(max_rows_per_q=20000, seed=SEED)
regime = Regime(cadence=1, window="sliding8", cutoff="rate", maturity_lag=12)

PARTS = RESULTS / "s2_parts"
PARTS.mkdir(exist_ok=True)


# ---- logistic scorer sequence (same construction as B1) ----------------------
def make_logreg(train: pd.DataFrame):
    pre = ColumnTransformer([
        ("num", StandardScaler(), spec.cont),
        ("cat", OneHotEncoder(handle_unknown="ignore"), spec.cat)])
    m = Pipeline([("pre", pre),
                  ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    m.fit(train[spec.features], train["Y"])
    return m


def logreg_sequence() -> dict[int, Deployed]:
    f = CACHE / f"s2_logreg_{regime.key}_s{SEED}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    all_periods = sorted(stream)
    out, current = {}, None
    for j in DEPLOY:
        due = current is None or (j - DEPLOY[0]) % regime.cadence == 0
        if due:
            avail = [p for p in all_periods if p <= j - regime.maturity_lag]
            avail = avail[-8:]
            train = pd.concat([stream[p] for p in avail], ignore_index=True)
            model = make_logreg(train)
            pool = stream[j][spec.features]
            tau = float(np.quantile(score(model, pool), regime.reject_rate))
            current = Deployed(model=model, tau=tau, trained_at=j,
                               train_periods=list(avail))
        out[j] = current
    f.write_bytes(pickle.dumps(out))
    return out


models = logreg_sequence()
print(f"logistic sequence ready ({time.time()-t0:.0f}s)", flush=True)


# ---- surrogate-fidelity diagnostic -------------------------------------------
def surrogate_fidelity(model, tau: float, X_train: pd.DataFrame) -> dict:
    """Replicate roar_generate's distillation (linear logit on standardized
    continuous features, labels = deployed accept/reject) and measure how
    faithful the surrogate is to the actual scorer's decision."""
    scaler = StandardScaler().fit(X_train[spec.cont].to_numpy(float))
    Z = scaler.transform(X_train[spec.cont].to_numpy(float))
    y = (score(model, X_train) >= tau).astype(int)
    lin = LogisticRegression(max_iter=1000).fit(Z, y)
    pred = lin.predict(Z)
    return {"agreement": float((pred == y).mean()),
            "auc": float(roc_auc_score(y, lin.decision_function(Z)))}


# ---- mechanism diagnostic ------------------------------------------------------
def roar_internals(model, tau: float, ctx, X0: pd.DataFrame, rho: float,
                   lr: float, max_iter: int) -> dict:
    """Instrumented replica of roar_generate's inner loop: records, at the
    accepting iteration, the surrogate logit, the rho-required margin
    r*||dz||, and the realized margin on the deployed scorer. Shows which
    constraint (rho ball vs real-model accept vs step quantization) binds."""
    from expiry.generators import _one

    X_tr = ctx.X_train
    scaler = StandardScaler().fit(X_tr[spec.cont].to_numpy(float))
    Z_tr = scaler.transform(X_tr[spec.cont].to_numpy(float))
    y_tr = (score(model, X_tr) >= tau).astype(int)
    lin = LogisticRegression(max_iter=1000).fit(Z_tr, y_tr)
    w, b = lin.coef_[0], float(lin.intercept_[0])
    r = rho * np.linalg.norm(w)
    act = [f for f in spec.actionable if f in spec.cont]
    aidx = [spec.cont.index(f) for f in act]
    mode = {spec.cont.index(f): spec.actionable[f] for f in act}
    lo = np.array([spec.bounds.get(f, (-np.inf, np.inf))[0] for f in spec.cont])
    hi = np.array([spec.bounds.get(f, (-np.inf, np.inf))[1] for f in spec.cont])
    zlo_all = scaler.transform(np.clip(lo, -1e12, 1e12)[None, :])[0]
    zhi_all = scaler.transform(np.clip(hi, -1e12, 1e12)[None, :])[0]

    rows = []
    for i in range(len(X0)):
        x0c = X0.iloc[i][spec.cont].to_numpy(float)
        z = scaler.transform(x0c[None, :])[0]
        z0 = z.copy()
        zlo, zhi = zlo_all.copy(), zhi_all.copy()
        for jj in aidx:
            if mode[jj] == "up":
                zlo[jj] = max(zlo[jj], z0[jj])
            elif mode[jj] == "down":
                zhi[jj] = min(zhi[jj], z0[jj])
        for it in range(max_iter):
            worst = w @ z + b - r * np.linalg.norm(z - z0)
            if worst >= 0:
                x1 = X0.iloc[i].copy()
                inv = scaler.inverse_transform(z[None, :])[0]
                for jj in aidx:
                    x1[spec.cont[jj]] = inv[jj]
                real = float(score(model, _one(x1, X0.dtypes))[0])
                if real >= tau:
                    rows.append({"it": it, "surr_logit": float(w @ z + b),
                                 "rho_req": float(r * np.linalg.norm(z - z0)),
                                 "real_margin": real - tau})
                    break
            g = w.copy()
            dz = z - z0
            nrm = np.linalg.norm(dz)
            if nrm > 1e-9:
                g -= r * dz / nrm
            for jj in range(len(z)):
                if jj not in aidx:
                    g[jj] = 0.0
            z = np.clip(z + lr * g, zlo, zhi)
    d = pd.DataFrame(rows)
    return {"lr": lr, "rho": rho, "n_ok": len(d), "lr_x_w": lr * float(np.linalg.norm(w)),
            "it_med": float(d["it"].median()),
            "surr_logit_med": round(float(d["surr_logit"].median()), 3),
            "rho_req_med": round(float(d["rho_req"].median()), 3),
            "real_margin_med": round(float(d["real_margin"].median()), 4)}


# ---- run ----------------------------------------------------------------------
records, fidelity = [], {}
for j in JS:
    fid_f = PARTS / f"s2_fid_j{j}.json"
    part = PARTS / f"s2_j{j}.parquet"
    ks_j = [k for k in KS if j + k <= DEPLOY[-1]]
    X0 = sample_rejected(stream, models, j, n=N, seed=SEED)
    ctx = make_ctx(stream, models, j, spec, seed=SEED)
    if fid_f.exists():
        fidelity[qlabel(j)] = json.loads(fid_f.read_text())
    else:
        fidelity[qlabel(j)] = surrogate_fidelity(models[j].model,
                                                 models[j].tau, ctx.X_train)
        fid_f.write_text(json.dumps(fidelity[qlabel(j)]))
    print(f"[{qlabel(j)}] surrogate fidelity: {fidelity[qlabel(j)]}",
          flush=True)
    if part.exists():
        records.append(pd.read_parquet(part))
        print(f"[{qlabel(j)}] cached", flush=True)
        continue
    rows = []
    for name, kind, kw in ARMS:
        res = run_portfolio([kind], models, j, X0, ctx, ks_j,
                            gen_kw={kind: kw})
        for r in flatten_records(res, j, ks_j):
            r["arm"] = name
            rows.append(r)
        print(f"  [{qlabel(j)} {name}] done ({time.time()-t0:.0f}s)",
              flush=True)
    dfp = pd.DataFrame(rows)
    dfp.to_parquet(part)
    records.append(dfp)

rec = pd.concat(records, ignore_index=True)
rec.to_parquet(RESULTS / "s2_roar_sanity_records.parquet")

# ---- summarize logistic sweep --------------------------------------------------
okr = rec[rec["ok"]]
base_cost = okr[okr["arm"] == "tweak_std"]["cost"].median()
tab = []
for name, _, _ in ARMS:
    g = okr[okr["arm"] == name]
    row = {"arm": name, "n_ok": len(g),
           "fail_rate": round(1 - rec[rec.arm == name]["ok"].mean(), 4),
           "median_margin": round(float(g["margin"].median()), 4),
           "median_cost": round(float(g["cost"].median()), 3),
           "cost_increase_pct": round(
               100 * (float(g["cost"].median()) / base_cost - 1), 1)}
    for k in (1, 4, 8):
        row[f"valid@{k}"] = round(float(g[f"Vreg_{k}"].mean()), 4)
    tab.append(row)
tab = pd.DataFrame(tab)
print("\nS2 logistic-scorer sweep:\n" + tab.to_string(index=False), flush=True)

# ---- mechanism diagnostic on first test quarter ----------------------------------
j0 = JS[0]
X0d = sample_rejected(stream, models, j0, n=100, seed=SEED)
ctx0 = make_ctx(stream, models, j0, spec, seed=SEED)
mech = []
for lr, mi in ((0.05, 300), (0.01, 1500)):     # production lr, then fine lr
    for r in RHOS:
        mech.append(roar_internals(models[j0].model, models[j0].tau,
                                   ctx0, X0d, r, lr, mi))
        print("mech:", mech[-1], flush=True)

# ---- GBDT surrogate fidelity (cached sequence; no generation re-run) -------------
gbdt_fid = {}
gf = CACHE / f"lc_{regime.key}_s{SEED}.pkl"
if gf.exists():
    gmodels = pickle.loads(gf.read_bytes())
    for j in JS:
        gctx = make_ctx(stream, gmodels, j, spec, seed=SEED)
        gbdt_fid[qlabel(j)] = surrogate_fidelity(gmodels[j].model,
                                                 gmodels[j].tau, gctx.X_train)
    print("GBDT surrogate fidelity:", gbdt_fid, flush=True)

# ---- GBDT reference (cached E4 records; no re-run) ------------------------------
gbdt = []
e4 = pd.read_parquet(RESULTS / "e4_lc_records.parquet")
e4ok = e4[e4["ok"]]
for arm in ("roar_r05", "roar_r10", "roar_r20"):
    g = e4ok[e4ok["arm"] == arm]
    if len(g) == 0:
        continue
    row = {"arm": arm, "n_ok": len(g),
           "fail_rate": round(1 - e4[e4.arm == arm]["ok"].mean(), 4),
           "median_margin": round(float(g["margin"].median()), 4),
           "median_cost": round(float(g["cost"].median()), 3)}
    for k in (1, 4, 8):
        row[f"valid@{k}"] = round(float(g[f"Vreg_{k}"].mean()), 4)
    gbdt.append(row)
print("\nGBDT reference (cached E4):\n"
      + pd.DataFrame(gbdt).to_string(index=False), flush=True)

# ---- paired knob-response tests (McNemar, widest rho pair) -----------------------
def mcnemar(df: pd.DataFrame, lo_arm: str, hi_arm: str) -> list[dict]:
    from scipy.stats import binomtest
    out = []
    okd = df[df["ok"]]
    for k in (1, 4, 8):
        a = okd[okd.arm == lo_arm].set_index(["j", "i"])[f"Vreg_{k}"]
        b = okd[okd.arm == hi_arm].set_index(["j", "i"])[f"Vreg_{k}"]
        m = a.to_frame("a").join(b.to_frame("b")).dropna()
        n01 = int(((m.a == 0) & (m.b == 1)).sum())
        n10 = int(((m.a == 1) & (m.b == 0)).sum())
        p = binomtest(n01, n01 + n10).pvalue if n01 + n10 else float("nan")
        out.append({"k": k, "pair": f"{hi_arm}-{lo_arm}",
                    "diff": round(float(m.b.mean() - m.a.mean()), 4),
                    "n01": n01, "n10": n10, "p": round(float(p), 5)})
    return out


knob_logistic = mcnemar(rec, "roar_r05", "roar_r40")
knob_gbdt = mcnemar(e4, "roar_r05", "roar_r20")
print("\nknob response (logistic, r40 vs r05):", knob_logistic, flush=True)
print("knob response (GBDT, r20 vs r05):", knob_gbdt, flush=True)

(RESULTS / "s2_roar_sanity.json").write_text(json.dumps(
    {"experiment": "S2 ROAR native-setting sanity check",
     "scorer": "logistic regression (B1 pipeline), regime c1_sliding8_rate",
     "issuance_quarters": [qlabel(j) for j in JS], "n_per_quarter": N,
     "rhos": RHOS, "surrogate_fidelity_logistic": fidelity,
     "surrogate_fidelity_gbdt": gbdt_fid,
     "mechanism_diagnostic": mech,
     "knob_response_mcnemar": {"logistic_r40_vs_r05": knob_logistic,
                               "gbdt_r20_vs_r05": knob_gbdt},
     "logistic_table": tab.to_dict(orient="records"),
     "gbdt_reference_from_e4": gbdt,
     "wall_s": round(time.time() - t0, 1)}, indent=2))
print(f"S2 done in {time.time()-t0:.0f}s", flush=True)
