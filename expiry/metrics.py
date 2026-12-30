"""Validity, survival, lifetime, conformal certificates, reason-code metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .retrain import Deployed, score


# ------------------------------------------------------------------- validity
def validity_matrix(xp: pd.DataFrame, j: int, ks: list[int],
                    models: dict[int, Deployed]) -> pd.DataFrame:
    """Rows = recourse points (NaN rows -> NaN), cols = k. Values in {0,1}.
    Returns dict with both cutoff definitions."""
    okrow = xp.notna().all(axis=1)
    Xv = xp[okrow]
    tau_j = models[j].tau
    rec = {"fix": {}, "reg": {}}
    for k in ks:
        if j + k not in models:
            continue
        m = models[j + k]
        s = score(m.model, Xv)
        vfix = pd.Series(np.nan, index=xp.index)
        vreg = pd.Series(np.nan, index=xp.index)
        vfix[okrow] = (s >= tau_j).astype(float)
        vreg[okrow] = (s >= m.tau).astype(float)
        rec["fix"][k] = vfix
        rec["reg"][k] = vreg
    return {d: pd.DataFrame(rec[d]) for d in rec}


def survival_curve(V: pd.DataFrame) -> pd.Series:
    """S(k) = mean validity at k (issued-valid points only)."""
    return V.mean(axis=0)


def median_lifetime(V: pd.DataFrame) -> float:
    """Median of L = min{k: V=0}; right-censored points count as > max k
    (Kaplan-Meier-free shortcut valid when S(max k) reported alongside)."""
    ks = sorted(V.columns)
    L = np.full(len(V), np.inf)
    arr = V[ks].to_numpy()
    for i in range(len(V)):
        row = arr[i]
        if np.isnan(row).all():
            L[i] = np.nan
            continue
        dead = np.where(row == 0)[0]
        L[i] = ks[dead[0]] if len(dead) else np.inf
    L = L[~np.isnan(L)]
    if len(L) == 0:
        return float("nan")
    return float(np.median(L))


# ------------------------------------------------------------------- conformal
def conformal_quantile(margins: np.ndarray, invalid: np.ndarray,
                       alpha: float = 0.1) -> float:
    """q_alpha = ceil((1-a)(n+1))/n empirical quantile of issuance margins
    among points that became invalid."""
    mu = np.asarray(margins, float)[np.asarray(invalid, bool)]
    n = len(mu)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((1 - alpha) * (n + 1)) / n)
    return float(np.quantile(mu, level, method="higher"))


def coverage(margins: np.ndarray, valid: np.ndarray, q: float) -> dict:
    """Empirical validity among certified points (margin >= q)."""
    m = np.asarray(margins, float)
    v = np.asarray(valid, float)
    sel = m >= q
    return {
        "q": q,
        "n_cert": int(sel.sum()),
        "cert_rate": float(sel.mean()) if len(m) else float("nan"),
        "coverage": float(v[sel].mean()) if sel.any() else float("nan"),
        "base_validity": float(v.mean()) if len(v) else float("nan"),
    }


# ---------------------------------------------------------------- reason codes
def reason_topk(model, X: pd.DataFrame, spec, k: int = 3) -> list[tuple]:
    """Adverse-action reason codes = top-k most negative SHAP (pred_contrib)
    features per row (Y=1 good, so negative contribs push toward denial)."""
    contrib = model.booster_.predict(X, pred_contrib=True)[:, :-1]
    names = np.array(spec.features)
    out = []
    for row in contrib:
        order = np.argsort(row)[:k]
        out.append(tuple(names[order]))
    return out


def jaccard_topk(codes_a: list[tuple], codes_b: list[tuple]) -> float:
    js = []
    for a, b in zip(codes_a, codes_b):
        sa, sb = set(a), set(b)
        js.append(len(sa & sb) / len(sa | sb))
    return float(np.mean(js))


def temporal_responsiveness(models: dict[int, Deployed], j: int,
                            ks: list[int], X0: pd.DataFrame, ctx,
                            feat: str) -> dict:
    """TR_f(k): among rejected x where a single-feature action on `feat`
    flips m_j, the fraction whose action still flips m_{j+k} (regime cutoff)."""
    from .generators import _feasible_values

    mj = models[j]
    flips = []
    for i in range(len(X0)):
        x0 = X0.iloc[i]
        vals = _feasible_values(ctx.spec, x0, feat,
                                ctx.cont_candidates(mj.model, feat))
        if len(vals) == 0:
            continue
        rows = []
        for v in vals:
            r = x0.copy(); r[feat] = v
            rows.append(r)
        cand = pd.DataFrame(rows).astype(X0.dtypes)
        s = score(mj.model, cand)
        hit = np.where(s >= mj.tau)[0]
        if len(hit) == 0:
            continue
        # minimal-cost flipping action
        deltas = np.abs(vals[hit] - float(x0[feat]))
        best = hit[int(np.argmin(deltas))]
        flips.append(cand.iloc[best])
    if not flips:
        return {k: float("nan") for k in ks}
    F = pd.DataFrame(flips).astype(X0.dtypes)
    out = {}
    for k in ks:
        if j + k not in models:
            continue
        m = models[j + k]
        out[k] = float((score(m.model, F) >= m.tau).mean())
    out["n_flip"] = len(F)
    return out
