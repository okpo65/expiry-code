"""Lending Club (Zenodo granting-model mirror) quarterly vintage stream.

Source: zenodo.org/records/11295916 (CC-BY-4.0), issue_d 2007-2018, terminal-
state loans only (Default in {0,1}). Y = 1 - Default (1 = good).
Quarter index q = year*4 + (quarter-1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .spec import DatasetSpec

CSV = Path(__file__).resolve().parents[1] / "data" / "lc_granting.csv"

EMP_MAP = {"< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
           "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8,
           "9 years": 9, "10+ years": 10}


def lc_spec() -> DatasetSpec:
    return DatasetSpec(
        name="lendingclub",
        cont=["revenue", "dti_n", "fico_n", "loan_amnt", "emp_length_n"],
        cat=["purpose", "home_ownership_n", "addr_state"],
        actionable={"revenue": "up", "dti_n": "down", "fico_n": "up",
                    "loan_amnt": "down"},
        bounds={"revenue": (0, 2_000_000), "dti_n": (0, 100),
                "fico_n": (300, 850), "loan_amnt": (500, 40_000)},
        period_unit="quarter",
    )


def qlabel(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def load_stream(max_rows_per_q: int | None = 20000,
                seed: int = 0) -> dict[int, pd.DataFrame]:
    spec = lc_spec()
    df = pd.read_csv(CSV, usecols=["issue_d", "revenue", "dti_n", "fico_n",
                                   "loan_amnt", "emp_length", "purpose",
                                   "home_ownership_n", "addr_state", "Default"],
                     low_memory=False)
    d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["q"] = (d.dt.year * 4 + (d.dt.quarter - 1)).astype(int)
    df["emp_length_n"] = df["emp_length"].map(EMP_MAP).astype(float)
    df = df.dropna(subset=["emp_length_n"])
    df = df[(df["dti_n"] <= 60) & (df["revenue"] <= 1_000_000)]
    df["Y"] = 1 - df["Default"].astype(int)
    for c in spec.cont:
        df[c] = df[c].astype(float)
    for c in spec.cat:
        df[c] = df[c].astype(str)
    cat_levels = {c: sorted(df[c].unique()) for c in spec.cat}
    for c in spec.cat:
        df[c] = pd.Categorical(df[c], categories=cat_levels[c])
    rng = np.random.default_rng(seed)
    stream = {}
    for q, g in df.groupby("q"):
        g = g[spec.features + ["Y"]].reset_index(drop=True)
        if max_rows_per_q and len(g) > max_rows_per_q:
            idx = rng.choice(len(g), size=max_rows_per_q, replace=False)
            g = g.iloc[np.sort(idx)].reset_index(drop=True)
        stream[int(q)] = g
    return stream
