"""ACS PUMS yearly vintage stream (folktables), ACSIncome-style task.

Y = 1 if PINCP > 50k (good/approve). 2020 1-Year PUMS was never released;
the 2020 deployment reuses the last available pool (documented).
Periods are calendar years. RELP/RELSHIPP (renamed in 2019) is avoided.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from folktables import ACSDataSource

from .spec import DatasetSpec

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023]


def acs_spec() -> DatasetSpec:
    return DatasetSpec(
        name="acs_income",
        cont=["AGEP", "SCHL", "WKHP"],
        cat=["COW", "MAR", "OCCP", "POBP", "SEX", "RAC1P"],
        actionable={"SCHL": "up", "WKHP": "both", "COW": "cat"},
        bounds={"SCHL": (1, 24), "WKHP": (1, 99)},
        period_unit="year",
    )


def load_stream(state: str = "CA", max_rows: int = 40000,
                seed: int = 0) -> dict[int, pd.DataFrame]:
    spec = acs_spec()
    rng = np.random.default_rng(seed)
    frames = {}
    for year in YEARS:
        src = ACSDataSource(survey_year=str(year), horizon="1-Year",
                            survey="person", root_dir=str(DATA_ROOT))
        raw = src.get_data(states=[state], download=False)
        df = raw[(raw["AGEP"] > 16) & (raw["PINCP"] > 100)
                 & (raw["WKHP"] > 0) & (raw["PWGTP"] >= 1)]
        out = df[spec.features].dropna().copy()
        for c in spec.cont:
            out[c] = out[c].astype(float)
        for c in spec.cat:
            out[c] = out[c].astype(int)
        out["Y"] = (df.loc[out.index, "PINCP"] > 50000).astype(int)
        out = out.reset_index(drop=True)
        if max_rows and len(out) > max_rows:
            idx = rng.choice(len(out), size=max_rows, replace=False)
            out = out.iloc[np.sort(idx)].reset_index(drop=True)
        frames[year] = out
    # fixed categorical levels across all years
    levels = {c: sorted(set().union(*[set(f[c].unique()) for f in frames.values()]))
              for c in spec.cat}
    for y, f in frames.items():
        for c in spec.cat:
            f[c] = pd.Categorical(f[c], categories=levels[c])
    return frames
