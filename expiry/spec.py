"""Dataset-agnostic feature specification + cost model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class DatasetSpec:
    name: str
    cont: list[str]                      # continuous features
    cat: list[str]                       # categorical features (int-coded)
    actionable: dict[str, str]           # feature -> 'up' | 'down' | 'both' | 'cat'
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    period_unit: str = "quarter"         # for reporting only

    @property
    def features(self) -> list[str]:
        return self.cont + self.cat

    @property
    def immutable(self) -> list[str]:
        return [f for f in self.features if f not in self.actionable]

    def mad_scales(self, df: pd.DataFrame) -> dict[str, float]:
        scales = {}
        for c in self.cont:
            med = df[c].median()
            mad = (df[c] - med).abs().median()
            scales[c] = float(max(mad, 1e-6))
        return scales

    def cost_matrix(self, x0: pd.DataFrame, x1: pd.DataFrame,
                    scales: dict[str, float]) -> np.ndarray:
        """Row-wise MAD-standardized L1 (cont) + unit switch cost (cat)."""
        cost = np.zeros(len(x0))
        for c in self.cont:
            cost += np.abs(x1[c].to_numpy(float) - x0[c].to_numpy(float)) / scales[c]
        for c in self.cat:
            cost += (x1[c].to_numpy() != x0[c].to_numpy()).astype(float)
        return cost

    def clip_feasible(self, x0: pd.Series, feat: str, value: float) -> float | None:
        """Return feasible value for `feat` starting from x0, or None if disallowed."""
        mode = self.actionable.get(feat)
        if mode is None:
            return None
        if mode == "cat":
            return value
        lo, hi = self.bounds.get(feat, (-np.inf, np.inf))
        v = float(np.clip(value, lo, hi))
        if mode == "up" and v < float(x0[feat]):
            return None
        if mode == "down" and v > float(x0[feat]):
            return None
        return v
