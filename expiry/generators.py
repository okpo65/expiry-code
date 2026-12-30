"""Recourse generator portfolio (paired design).

All generators share the interface:
    generate(kind, model, tau, X0, ctx, target_margin=0.0) -> DataFrame
returning one recourse row per X0 row (NaN row = generation failure).
Feasibility (immutables, monotone directions, bounds) enforced via ctx.spec.
"""
from __future__ import annotations

import contextlib
import random
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .retrain import score
from .spec import DatasetSpec


@dataclass
class GenContext:
    spec: DatasetSpec
    X_train: pd.DataFrame            # reference pool (features only)
    scales: dict[str, float]         # MAD scales
    seed: int = 0
    period: int = 0                  # issuance period, enters the DiCE seed
    max_steps: int = 10
    n_quantile_cands: int = 25
    _cands: dict = field(default_factory=dict)

    def cont_candidates(self, model, feat: str) -> np.ndarray:
        key = (id(model), feat)
        if key not in self._cands:
            qs = np.quantile(self.X_train[feat].astype(float),
                             np.linspace(0.02, 0.98, self.n_quantile_cands))
            thr = _split_thresholds(model, feat, self.spec)
            eps = 1e-4 * max(1.0, np.abs(thr).max() if len(thr) else 1.0)
            cands = np.unique(np.concatenate([
                qs, thr + eps, thr - eps]))
            lo, hi = self.spec.bounds.get(feat, (-np.inf, np.inf))
            self._cands[key] = cands[(cands >= lo) & (cands <= hi)]
        return self._cands[key]


def _one(x: pd.Series, dtypes) -> pd.DataFrame:
    """One-row frame with the training schema dtypes (LightGBM needs exact
    categorical dtypes at predict time)."""
    return x.to_frame().T.astype(dtypes)


def _split_thresholds(model, feat: str, spec: DatasetSpec) -> np.ndarray:
    if not hasattr(model, "booster_"):   # non-GBDT model: quantile candidates only
        return np.array([])
    fidx = spec.features.index(feat)
    out = []

    def walk(node):
        if "split_feature" in node:
            if node["split_feature"] == fidx and node.get("decision_type") == "<=":
                out.append(float(node["threshold"]))
            walk(node["left_child"])
            walk(node["right_child"])

    for tree in model.booster_.dump_model()["tree_info"]:
        walk(tree["tree_structure"])
    return np.unique(np.array(out)) if out else np.array([])


def _feasible_values(spec: DatasetSpec, x0: pd.Series, feat: str,
                     values: np.ndarray) -> np.ndarray:
    mode = spec.actionable[feat]
    v0 = float(x0[feat])
    if mode == "up":
        values = values[values > v0]
    elif mode == "down":
        values = values[values < v0]
    return values


def _step_cost(spec: DatasetSpec, scales, feat: str, v0, v1) -> float:
    if feat in spec.cont:
        return abs(float(v1) - float(v0)) / scales[feat]
    return 1.0


# ---------------------------------------------------------------- greedy tweak
def greedy_tweak(model, tau: float, X0: pd.DataFrame, ctx: GenContext,
                 target_margin: float = 0.0) -> pd.DataFrame:
    """Feature-Tweaking-style greedy coordinate search over GBDT split
    thresholds + data quantiles; maximizes score gain per unit cost."""
    spec, scales = ctx.spec, ctx.scales
    target = tau + target_margin
    out = X0.copy()
    ok = np.zeros(len(X0), dtype=bool)
    act_cont = [f for f in spec.actionable if f in spec.cont]
    act_cat = [f for f in spec.actionable if f in spec.cat]
    cat_values = {f: [v for v in ctx.X_train[f].cat.categories] for f in act_cat}

    for i in range(len(X0)):
        x = X0.iloc[i].copy()
        s = float(score(model, _one(x, X0.dtypes))[0])
        for _ in range(ctx.max_steps):
            if s >= target:
                break
            best = None  # (gain_per_cost, feat, val, new_score)
            rows, meta = [], []
            for f in act_cont:
                vals = _feasible_values(spec, x, f,
                                        ctx.cont_candidates(model, f))
                for v in vals:
                    r = x.copy(); r[f] = v
                    rows.append(r); meta.append((f, v))
            for f in act_cat:
                for v in cat_values[f]:
                    if v == x[f]:
                        continue
                    r = x.copy(); r[f] = v
                    rows.append(r); meta.append((f, v))
            if not rows:
                break
            cand = pd.DataFrame(rows).astype(X0.dtypes)
            sc = score(model, cand)
            for (f, v), s_new in zip(meta, sc):
                gain = s_new - s
                if gain <= 1e-9:
                    continue
                c = _step_cost(spec, scales, f, x[f], v)
                key = gain / max(c, 1e-9)
                if best is None or key > best[0]:
                    best = (key, f, v, s_new)
            if best is None:
                break
            _, f, v, s = best
            x[f] = v
        if s >= target:
            out.iloc[i] = x
            ok[i] = True
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------------------ NICE
def nice_generate(model, tau: float, X0: pd.DataFrame, ctx: GenContext,
                  target_margin: float = 0.0, n_neighbors: int = 10,
                  pool_size: int = 4000) -> pd.DataFrame:
    """NICE-style: nearest 'accepted' training instances, greedily copy their
    actionable feature values (feasibility-respecting variant)."""
    spec, scales = ctx.spec, ctx.scales
    target = tau + target_margin
    rng = np.random.default_rng(ctx.seed)
    pool = ctx.X_train
    if len(pool) > pool_size * 4:
        pool = pool.iloc[np.sort(rng.choice(len(pool), pool_size * 4,
                                            replace=False))]
    s_pool = score(model, pool)
    pool = pool[s_pool >= target].head(pool_size).reset_index(drop=True)
    if len(pool) == 0:
        return X0.copy().mask(np.ones(len(X0), dtype=bool))

    # HEOM distance matrices (standardized L1 cont + mismatch cat)
    cont_p = pool[spec.cont].to_numpy(float)
    sc_vec = np.array([scales[c] for c in spec.cont])
    out = X0.copy()
    ok = np.zeros(len(X0), dtype=bool)
    act = list(spec.actionable)
    for i in range(len(X0)):
        x0 = X0.iloc[i]
        d = np.abs(cont_p - x0[spec.cont].to_numpy(float)).dot(1.0 / sc_vec)
        for c in spec.cat:
            d += (pool[c].to_numpy() != x0[c])
        order = np.argsort(d)[:n_neighbors]
        for nb in order:
            z = pool.iloc[nb]
            x = x0.copy()
            s = float(score(model, _one(x, X0.dtypes))[0])
            for _ in range(len(act)):
                if s >= target:
                    break
                rows, meta = [], []
                for f in act:
                    v = z[f]
                    if v == x[f]:
                        continue
                    if f in spec.cont:
                        vv = spec.clip_feasible(x0, f, float(v))
                        if vv is None:
                            continue
                        v = vv
                    r = x.copy(); r[f] = v
                    rows.append(r); meta.append((f, v))
                if not rows:
                    break
                sc = score(model, pd.DataFrame(rows).astype(X0.dtypes))
                k = int(np.argmax(sc))
                if sc[k] <= s + 1e-9:
                    break
                f, v = meta[k]
                x[f] = v
                s = float(sc[k])
            if s >= target:
                out.iloc[i] = x
                ok[i] = True
                break
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------------------ DiCE
class _ThresholdShiftModel:
    """sklearn-like wrapper mapping our decision threshold to 0.5 for DiCE,
    and coercing DiCE's object-dtype frames back to the training schema."""

    def __init__(self, model, threshold: float, template: pd.DataFrame):
        self.model = model
        self.t = float(np.clip(threshold, 1e-6, 1 - 1e-6))
        self.template = template
        self.classes_ = np.array([0, 1])
        self._estimator_type = "classifier"

    def _coerce(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, dt in self.template.dtypes.items():
            if isinstance(dt, pd.CategoricalDtype):
                X[c] = pd.Categorical(X[c].astype(str),
                                      categories=dt.categories)
            else:
                X[c] = X[c].astype(float)
        return X[list(self.template.columns)]

    def predict_proba(self, X):
        p = self.model.predict_proba(self._coerce(pd.DataFrame(X)))[:, 1]
        t = self.t
        shifted = np.where(p >= t, 0.5 + 0.5 * (p - t) / (1 - t),
                           0.5 * p / t)
        return np.column_stack([1 - shifted, shifted])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {}


@contextlib.contextmanager
def _seeded_globals(*key: int):
    """Seed the global `random`/`numpy.random` states inside the block, then
    restore them. dice-ml draws from both global states. Its own
    `random_seed` argument is deliberately NOT used: it re-seeds numpy before
    every continuous feature, which makes the sampled features perfectly
    rank-correlated and changes the generator."""
    py_state, np_state = random.getstate(), np.random.get_state()
    s = int(np.random.SeedSequence(key).generate_state(1)[0])
    random.seed(s)
    np.random.seed(s)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def dice_generate(model, tau: float, X0: pd.DataFrame, ctx: GenContext,
                  target_margin: float = 0.0, method: str = "random",
                  total_cfs: int = 5) -> pd.DataFrame:
    import dice_ml

    spec = ctx.spec
    target = tau + target_margin
    train = ctx.X_train.copy()
    wrapper = _ThresholdShiftModel(model, target, ctx.X_train)
    train_d = train.copy()
    for c in spec.cat:
        train_d[c] = train_d[c].astype(str)
    train_d["Y"] = wrapper.predict(train)
    data = dice_ml.Data(dataframe=train_d, continuous_features=spec.cont,
                        outcome_name="Y")
    dmodel = dice_ml.Model(model=wrapper, backend="sklearn")
    exp = dice_ml.Dice(data, dmodel, method=method)

    out = X0.copy()
    ok = np.zeros(len(X0), dtype=bool)
    for i in range(len(X0)):
        x0 = X0.iloc[i]
        query = x0.to_frame().T.copy()
        for c in spec.cat:
            query[c] = query[c].astype(str)
        pr = {}
        for f, mode in spec.actionable.items():
            if f not in spec.cont:
                continue
            lo, hi = spec.bounds.get(f, (train[f].min(), train[f].max()))
            v0 = float(x0[f])
            pr[f] = [v0, hi] if mode == "up" else ([lo, v0] if mode == "down"
                                                   else [lo, hi])
        try:
            with warnings.catch_warnings(), \
                    _seeded_globals(ctx.seed, ctx.period, i):
                warnings.simplefilter("ignore")
                r = exp.generate_counterfactuals(
                    query, total_CFs=total_cfs, desired_class=1,
                    features_to_vary=list(spec.actionable), permitted_range=pr,
                    verbose=False)
            cfs = r.cf_examples_list[0].final_cfs_df
            if cfs is None or len(cfs) == 0:
                continue
            cfs = cfs.drop(columns=["Y"], errors="ignore")
            cand = wrapper._coerce(cfs)
            sc = score(model, cand)
            valid = sc >= target
            if not valid.any():
                continue
            cand, sc = cand[valid], sc[valid]
            costs = spec.cost_matrix(
                pd.concat([x0.to_frame().T] * len(cand), ignore_index=True),
                cand.reset_index(drop=True), ctx.scales)
            best = int(np.argmin(costs))
            out.iloc[i] = cand.iloc[best]
            ok[i] = True
        except Exception:
            continue
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------------ ROAR-proxy
def roar_generate(model, tau: float, X0: pd.DataFrame, ctx: GenContext,
                  rho: float = 0.1, target_margin: float = 0.0,
                  lr: float = 0.05, max_iter: int = 300) -> pd.DataFrame:
    """ROAR-style robust recourse on a distilled linear surrogate:
    maximize worst-case margin over an L2 ball ||dw||<=rho*||w|| in weight
    space, moving only continuous actionable features (documented proxy)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    spec = ctx.spec
    target = tau + target_margin
    act = [f for f in spec.actionable if f in spec.cont]
    X_tr = ctx.X_train
    scaler = StandardScaler().fit(X_tr[spec.cont].to_numpy(float))
    Z_tr = scaler.transform(X_tr[spec.cont].to_numpy(float))
    y_tr = (score(model, X_tr) >= target).astype(int)
    if y_tr.min() == y_tr.max():
        return X0.copy().mask(np.ones(len(X0), dtype=bool))
    lin = LogisticRegression(max_iter=1000).fit(Z_tr, y_tr)
    w = lin.coef_[0]
    b = float(lin.intercept_[0])
    r = rho * np.linalg.norm(w)
    aidx = [spec.cont.index(f) for f in act]
    mode = {spec.cont.index(f): spec.actionable[f] for f in act}

    out = X0.copy()
    ok = np.zeros(len(X0), dtype=bool)
    lo = np.array([spec.bounds.get(f, (-np.inf, np.inf))[0] for f in spec.cont])
    hi = np.array([spec.bounds.get(f, (-np.inf, np.inf))[1] for f in spec.cont])
    zlo_all = scaler.transform(np.clip(lo, -1e12, 1e12)[None, :])[0]
    zhi_all = scaler.transform(np.clip(hi, -1e12, 1e12)[None, :])[0]

    for i in range(len(X0)):
        x0c = X0.iloc[i][spec.cont].to_numpy(float)
        z = scaler.transform(x0c[None, :])[0]
        z0 = z.copy()
        zlo, zhi = zlo_all.copy(), zhi_all.copy()
        for j in aidx:
            if mode[j] == "up":
                zlo[j] = max(zlo[j], z0[j])
            elif mode[j] == "down":
                zhi[j] = min(zhi[j], z0[j])
        found = False
        for it in range(max_iter):
            worst = w @ z + b - r * np.linalg.norm(z - z0)
            if worst >= 0:
                x1 = X0.iloc[i].copy()
                inv = scaler.inverse_transform(z[None, :])[0]
                for j in aidx:
                    x1[spec.cont[j]] = inv[j]
                if float(score(model, _one(x1, X0.dtypes))[0]) >= target:
                    out.iloc[i] = x1
                    ok[i] = True
                    found = True
                    break
            g = w.copy()
            dz = z - z0
            nrm = np.linalg.norm(dz)
            if nrm > 1e-9:
                g -= r * dz / nrm
            for j in range(len(z)):
                if j not in aidx:
                    g[j] = 0.0
            z = np.clip(z + lr * g, zlo, zhi)
        if not found:
            continue
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------- BetaRCE-style
def betarce_tweak(model, tau: float, X0: pd.DataFrame, ctx: GenContext,
                  target_margin: float = 0.0, boot: list | None = None,
                  s_min: int = 0) -> pd.DataFrame:
    """BetaRCE-style baseline (Stepka et al., KDD'25 — our implementation):
    admissible model-change space = bootstrap retrains of the deployed model.
    Greedy threshold search accepts x' when the deployed model accepts AND
    >= s_min of the B bootstrap models accept (s_min chosen so the Beta
    posterior gives P(validity >= delta) >= confidence). Purely
    generation-time: no temporal transition information is used."""
    spec, scales = ctx.spec, ctx.scales
    target = tau + target_margin
    boot = boot or []
    out = X0.copy()
    ok = np.zeros(len(X0), dtype=bool)
    act_cont = [f for f in spec.actionable if f in spec.cont]
    act_cat = [f for f in spec.actionable if f in spec.cat]
    cat_values = {f: [v for v in ctx.X_train[f].cat.categories] for f in act_cat}

    def util(s_dep: np.ndarray, S_boot: np.ndarray) -> np.ndarray:
        """Utility = #accepting boot models + clipped margins (dense signal)."""
        n_acc = (S_boot >= np.array([t for _, t in boot])[:, None]).sum(axis=0)
        dense = np.minimum(S_boot - np.array([t for _, t in boot])[:, None],
                           0.02).sum(axis=0)
        return n_acc + 50.0 * dense + 10.0 * np.minimum(s_dep - target, 0.02)

    for i in range(len(X0)):
        x = X0.iloc[i].copy()
        cur = _one(x, X0.dtypes)
        s = float(score(model, cur)[0])
        Sb = np.array([score(bm, cur)[0] for bm, _ in boot])[:, None]
        u = float(util(np.array([s]), Sb)[0])
        for _ in range(ctx.max_steps + 5):
            n_acc = int((Sb[:, 0] >= np.array([t for _, t in boot])).sum())
            if s >= target and n_acc >= s_min:
                break
            rows, meta = [], []
            for f in act_cont:
                for v in _feasible_values(spec, x, f,
                                          ctx.cont_candidates(model, f)):
                    r = x.copy(); r[f] = v
                    rows.append(r); meta.append((f, v))
            for f in act_cat:
                for v in cat_values[f]:
                    if v == x[f]:
                        continue
                    r = x.copy(); r[f] = v
                    rows.append(r); meta.append((f, v))
            if not rows:
                break
            cand = pd.DataFrame(rows).astype(X0.dtypes)
            sc = score(model, cand)
            Sc = np.stack([score(bm, cand) for bm, _ in boot])
            us = util(sc, Sc)
            best = None
            for idx, (f, v) in enumerate(meta):
                gain = us[idx] - u
                if gain <= 1e-9:
                    continue
                c = _step_cost(spec, scales, f, x[f], v)
                key = gain / max(c, 1e-9)
                if best is None or key > best[0]:
                    best = (key, idx)
            if best is None:
                break
            idx = best[1]
            f, v = meta[idx]
            x[f] = v
            s, u = float(sc[idx]), float(us[idx])
            Sb = Sc[:, idx][:, None]
        n_acc = int((Sb[:, 0] >= np.array([t for _, t in boot])).sum())
        if s >= target and n_acc >= s_min:
            out.iloc[i] = x
            ok[i] = True
    out[~ok] = np.nan
    return out


GENERATORS = {
    "dice": dice_generate,
    "tweak": greedy_tweak,
    "nice": nice_generate,
    "roar": roar_generate,
    "betarce": betarce_tweak,
}


def generate(kind: str, model, tau: float, X0: pd.DataFrame, ctx: GenContext,
             target_margin: float = 0.0, **kw) -> pd.DataFrame:
    return GENERATORS[kind](model, tau, X0, ctx, target_margin=target_margin,
                            **kw)
