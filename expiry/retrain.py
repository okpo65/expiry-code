"""Rolling retraining simulator: regime R -> deployed model sequence {(m_j, tau_j)}."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .spec import DatasetSpec

FIXED_HP = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                min_child_samples=50, subsample=0.9, subsample_freq=1,
                colsample_bytree=0.9, verbosity=-1, n_jobs=4)


@dataclass
class Regime:
    cadence: int = 1            # retrain every `cadence` periods
    window: str = "sliding8"    # 'sliding8' | 'sliding4' | 'expanding'
    cutoff: str = "rate"        # 'rate' (re-set at each retrain) | 'fixed' (frozen at first deploy)
    reject_rate: float = 0.20
    maturity_lag: int = 0       # label maturity in periods (LC quarterly: 12; ACS yearly: 0)

    @property
    def key(self) -> str:
        return f"c{self.cadence}_{self.window}_{self.cutoff}"


@dataclass
class Deployed:
    model: LGBMClassifier
    tau: float
    trained_at: int
    train_periods: list[int] = field(default_factory=list)


def score(model, X: pd.DataFrame) -> np.ndarray:
    """Approval score = P(Y=1 = good)."""
    return model.predict_proba(X)[:, 1]


def build_sequence(stream: dict[int, pd.DataFrame], spec: DatasetSpec,
                   regime: Regime, deploy_periods: list[int],
                   seed: int = 0) -> dict[int, Deployed]:
    """Train/carry-forward deployed models for each period in deploy_periods.

    stream: period -> frame with spec.features + 'Y' (Y=1 good). Labels for
    period p are usable at deployment j only if p <= j - maturity_lag.
    """
    all_periods = sorted(stream)
    out: dict[int, Deployed] = {}
    current: Deployed | None = None
    for j in deploy_periods:
        due = current is None or (j - deploy_periods[0]) % regime.cadence == 0
        if due:
            avail = [p for p in all_periods if p <= j - regime.maturity_lag]
            if regime.window.startswith("sliding"):
                n = int(regime.window.removeprefix("sliding"))
                avail = avail[-n:]
            if not avail:
                raise ValueError(f"no matured training data at period {j}")
            train = pd.concat([stream[p] for p in avail], ignore_index=True)
            model = LGBMClassifier(random_state=seed, **FIXED_HP)
            model.fit(train[spec.features], train["Y"],
                      categorical_feature=spec.cat)
            # threshold set on current-period applicant pool (features only)
            if j in stream:
                pool = stream[j][spec.features]
            else:  # period without a vintage (e.g. ACS 2020): use last available
                pool = stream[max(p for p in all_periods if p < j)][spec.features]
            tau_rate = float(np.quantile(score(model, pool), regime.reject_rate))
            if regime.cutoff == "fixed" and current is not None:
                tau = current.tau
            else:
                tau = tau_rate
            current = Deployed(model=model, tau=tau, trained_at=j,
                               train_periods=list(avail))
        out[j] = current
    return out
