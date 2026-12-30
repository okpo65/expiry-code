"""Freddie Mac Single-Family Loan-Level Dataset (Standard) quarterly stream.

Each `historical_data_YYYYQQ.zip` in data/freddie/raw/ is one
origination-quarter vintage and contains two pipe-delimited, headerless files:
  historical_data_YYYYQQ.txt       (origination)
  historical_data_time_YYYYQQ.txt  (monthly performance)
Label: D90+ within 24 months of origination (delinquency status >= 3 or RA),
Y = 1 - default. Loans that prepay inside the window without a D90 event count
as good (censoring noted in the paper). Label maturity = 8 quarters.

Setup: see README.md (free registration with Freddie Mac required).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .spec import DatasetSpec

RAW = Path(__file__).resolve().parents[1] / "data" / "freddie" / "raw"

# Standard-dataset origination layout (0-indexed positions we consume)
ORIG_COLS = {0: "fico_n", 7: "occupancy", 8: "cltv_n", 9: "dti_n",
             10: "upb", 11: "ltv_n", 12: "rate", 16: "state",
             19: "loan_seq", 20: "purpose"}
PERF_COLS = {0: "loan_seq", 1: "period", 3: "dlq"}


def freddie_spec() -> DatasetSpec:
    return DatasetSpec(
        name="freddie",
        cont=["fico_n", "dti_n", "ltv_n", "cltv_n", "upb", "rate"],
        cat=["purpose", "occupancy", "state"],
        actionable={"fico_n": "up", "dti_n": "down", "ltv_n": "down",
                    "cltv_n": "down", "upb": "down"},
        bounds={"fico_n": (300, 850), "dti_n": (0, 65), "ltv_n": (1, 110),
                "cltv_n": (1, 135), "upb": (10_000, 2_000_000)},
        period_unit="quarter",
    )


def qlabel(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def _quarter_of(zip_path: Path) -> int:
    stem = zip_path.stem.replace("historical_data_", "")   # YYYYQn
    return int(stem[:4]) * 4 + (int(stem[-1]) - 1)


def available_quarters() -> dict[int, Path]:
    return {(_quarter_of(p)): p for p in sorted(RAW.glob("historical_data_*.zip"))}


def _read_pipe(fh, colmap: dict[int, str], chunksize=None):
    usecols = sorted(colmap)
    names = [colmap[i] for i in usecols]
    return pd.read_csv(fh, sep="|", header=None, usecols=usecols,
                       names=names, dtype=str, na_values=["", " "],
                       chunksize=chunksize, low_memory=True)


def _load_vintage(zp: Path, q: int, max_loans: int | None,
                  seed: int) -> pd.DataFrame:
    spec = freddie_spec()
    with zipfile.ZipFile(zp) as z:
        orig_name = next(n for n in z.namelist()
                         if "time" not in n and n.endswith(".txt"))
        perf_name = next(n for n in z.namelist()
                         if "time" in n and n.endswith(".txt"))
        with z.open(orig_name) as fh:
            og = _read_pipe(io.TextIOWrapper(fh, "latin-1"), ORIG_COLS)
        for c in spec.cont:
            og[c] = pd.to_numeric(og[c], errors="coerce")
        og = og[(og["fico_n"].between(300, 850)) & (og["dti_n"] < 999)
                & (og["ltv_n"].between(1, 998)) & (og["cltv_n"].between(1, 998))]
        og = og.dropna(subset=spec.cont + ["loan_seq"])
        for c in spec.cont:
            og[c] = og[c].astype(float)
        if max_loans and len(og) > max_loans:
            rng = np.random.default_rng(seed + q)
            og = og.iloc[np.sort(rng.choice(len(og), max_loans, replace=False))]
        keep = set(og["loan_seq"])
        # D90-in-24M from performance, restricted to sampled loans
        orig_ym = (q // 4) * 12 + (q % 4) * 3   # first month of the vintage q
        bad: set[str] = set()
        with z.open(perf_name) as fh:
            for ch in _read_pipe(io.TextIOWrapper(fh, "latin-1"), PERF_COLS,
                                 chunksize=2_000_000):
                ch = ch[ch["loan_seq"].isin(keep)]
                if not len(ch):
                    continue
                per = pd.to_numeric(ch["period"], errors="coerce")
                months = (per // 100) * 12 + (per % 100) - 1 - orig_ym
                ch = ch[(months >= 0) & (months <= 26)]
                dlq = ch["dlq"].astype(str).str.strip()
                d90 = dlq.eq("RA") | pd.to_numeric(
                    dlq, errors="coerce").ge(3)
                bad.update(ch.loc[d90, "loan_seq"])
    og["Y"] = (~og["loan_seq"].isin(bad)).astype(int)
    return og[spec.features + ["Y"]].reset_index(drop=True)


def load_stream(quarters: list[int] | None = None,
                max_loans_per_q: int | None = 20000,
                seed: int = 0) -> dict[int, pd.DataFrame]:
    spec = freddie_spec()
    avail = available_quarters()
    qs = sorted(avail) if quarters is None else [q for q in quarters
                                                 if q in avail]
    if not qs:
        raise FileNotFoundError(
            f"no historical_data_*.zip under {RAW} — see README.md")
    frames = {q: _load_vintage(avail[q], q, max_loans_per_q, seed) for q in qs}
    # harmonize categorical levels across the stream
    levels = {c: sorted(set().union(*[set(f[c].astype(str).unique())
                                      for f in frames.values()]))
              for c in spec.cat}
    for q, f in frames.items():
        for c in spec.cat:
            f[c] = pd.Categorical(f[c].astype(str), categories=levels[c])
    return frames
