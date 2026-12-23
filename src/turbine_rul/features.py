"""Turn raw sensor history into model features.

The same code runs in training and in the deployed model, so the endpoint
receives raw sensor readings and nobody has to rebuild the features outside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SENSORS

WINDOW = 30


class RegimeScaler:
    """Standardise each sensor inside its operating regime.

    Pressure and temperature change far more with altitude than with wear.
    Without this step the model sees the flight plan instead of the damage.
    """

    def fit(self, df: pd.DataFrame) -> RegimeScaler:
        share = df["op1"].round().value_counts(normalize=True)
        self.centers_ = np.sort(share[share > 0.01].index.to_numpy(dtype=float))
        regime = self.regime(df)
        mean = df[SENSORS].groupby(regime).mean()
        std = df[SENSORS].groupby(regime).std()
        # A sensor that does not move inside a regime carries no information there.
        self.mean_, self.std_ = mean, std.where(std > 1e-6 * mean.abs() + 1e-9)
        self.sensors_ = [s for s in SENSORS if self.std_[s].notna().any()]
        return self

    def regime(self, df: pd.DataFrame) -> np.ndarray:
        gap = np.abs(df["op1"].to_numpy()[:, None] - self.centers_[None, :])
        return gap.argmin(axis=1)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        regime = self.regime(df)
        mean = self.mean_[self.sensors_].to_numpy()[regime]
        std = self.std_[self.sensors_].to_numpy()[regime]
        z = (df[self.sensors_].to_numpy(dtype=float) - mean) / std
        return pd.DataFrame(np.nan_to_num(z), columns=self.sensors_, index=df.index)


def rolling_features(z: pd.DataFrame, unit: pd.Series, window: int = WINDOW) -> pd.DataFrame:
    """Level, noise and trend of each sensor over the last `window` cycles.

    Only past cycles are used. The first cycles of an engine use what is available.
    """
    parts = []
    for _, block in z.groupby(unit.to_numpy(), sort=False):
        x = block.to_numpy(dtype=float)
        n = len(x)
        t = np.arange(n, dtype=float)
        start = np.maximum(np.arange(n) - window + 1, 0)
        count = (np.arange(n) - start + 1).astype(float)

        def total(values, start=start, n=n):
            csum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
            return csum[1 : n + 1] - csum[start]

        sx, sxx = total(x), total(x * x)
        st, stt = total(t[:, None]), total((t * t)[:, None])
        stx = total(t[:, None] * x)
        c = count[:, None]
        mean = sx / c
        std = np.sqrt(np.maximum(sxx / c - mean**2, 0))
        spread = stt - st**2 / c
        slope = np.divide(stx - st * sx / c, spread, out=np.zeros_like(x), where=spread > 1e-9)
        # A slope over a handful of cycles is mostly noise.
        slope[count < 5] = 0
        cols = [f"{s}_{k}" for k in ("mean", "std", "slope") for s in z.columns]
        parts.append(pd.DataFrame(np.hstack([mean, std, slope]), columns=cols, index=block.index))
    return pd.concat(parts).loc[z.index]


def build_features(df: pd.DataFrame, scaler: RegimeScaler) -> pd.DataFrame:
    return rolling_features(scaler.transform(df), df["unit"])
