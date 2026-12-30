"""Shared experiment harness: sample rejected applicants, run the paired
generator portfolio at an issuance period, evaluate validity over horizons."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .generators import GenContext, generate
from .metrics import validity_matrix
from .retrain import Deployed, score
from .spec import DatasetSpec


def sample_rejected(stream, models: dict[int, Deployed], j: int,
                    n: int, seed: int = 0) -> pd.DataFrame:
    df = stream[j]
    m = models[j]
    s = score(m.model, df[[c for c in df.columns if c != "Y"]])
    rej = df[s < m.tau]
    rng = np.random.default_rng(seed + j)
    if len(rej) > n:
        idx = rng.choice(len(rej), size=n, replace=False)
        rej = rej.iloc[np.sort(idx)]
    return rej.drop(columns=["Y"]).reset_index(drop=True)


def make_ctx(stream, models: dict[int, Deployed], j: int, spec: DatasetSpec,
             pool_rows: int = 20000, seed: int = 0) -> GenContext:
    train = pd.concat([stream[p] for p in models[j].train_periods],
                      ignore_index=True).drop(columns=["Y"])
    if len(train) > pool_rows:
        rng = np.random.default_rng(seed)
        train = train.iloc[np.sort(rng.choice(len(train), pool_rows,
                                              replace=False))]
        train = train.reset_index(drop=True)
    scales = spec.mad_scales(train)
    return GenContext(spec=spec, X_train=train, scales=scales, seed=seed,
                      period=int(j))


def run_portfolio(kinds: list[str], models: dict[int, Deployed], j: int,
                  X0: pd.DataFrame, ctx: GenContext, ks: list[int],
                  target_margins: dict[str, float] | None = None,
                  gen_kw: dict[str, dict] | None = None) -> dict:
    """Generate paired recourse for each kind and evaluate validity over ks."""
    m = models[j]
    res = {}
    for kind in kinds:
        t0 = time.time()
        tm = (target_margins or {}).get(kind, 0.0)
        kw = (gen_kw or {}).get(kind, {})
        xp = generate(kind, m.model, m.tau, X0, ctx, target_margin=tm, **kw)
        okrow = xp.notna().all(axis=1)
        margins = pd.Series(np.nan, index=xp.index)
        if okrow.any():
            margins[okrow] = score(m.model, xp[okrow]) - m.tau
        costs = pd.Series(np.nan, index=xp.index)
        if okrow.any():
            costs[okrow] = ctx.spec.cost_matrix(X0[okrow], xp[okrow],
                                                ctx.scales)
        V = validity_matrix(xp, j, ks, models)
        res[kind] = {
            "xp": xp, "margins": margins, "costs": costs,
            "n": len(X0), "n_ok": int(okrow.sum()),
            "V_fix": V["fix"], "V_reg": V["reg"],
            "runtime_s": round(time.time() - t0, 1),
        }
    return res


def summarize(res: dict, ks: list[int]) -> pd.DataFrame:
    rows = []
    for kind, r in res.items():
        row = {"generator": kind, "n_ok": r["n_ok"], "n": r["n"],
               "median_cost": float(np.nanmedian(r["costs"])),
               "median_margin": float(np.nanmedian(r["margins"])),
               "runtime_s": r["runtime_s"]}
        for k in ks:
            for d in ("fix", "reg"):
                V = r[f"V_{d}"]
                if k in V.columns:
                    row[f"I@{k}_{d}"] = round(1 - float(V[k].mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)
