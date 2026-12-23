from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turbine_rul.data import RUL_CAP, SENSORS, SETTINGS

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


def make_fleet(engines=12, seed=0, altitude=0.0, wear=1.0) -> pd.DataFrame:
    """Small artificial fleet: half of the sensors drift as the engine wears out."""
    rng = np.random.default_rng(seed)
    frames = []
    for unit in range(1, engines + 1):
        life = int(rng.integers(140, 220))
        cycle = np.arange(1, life + 1)
        damage = wear * np.exp((cycle - life) / 30)
        df = pd.DataFrame({"unit": unit, "cycle": cycle})
        df[SETTINGS] = np.column_stack(
            [altitude + rng.normal(0, 1e-3, life), rng.normal(0, 1e-4, life), np.full(life, 100.0)]
        )
        for i, sensor in enumerate(SENSORS):
            trend = damage * 5 if i % 2 else 0
            df[sensor] = 100 + 10 * i + 3 * altitude + trend + rng.normal(0, 1, life)
        df["rul"] = np.minimum(life - cycle, RUL_CAP)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def fleet():
    return make_fleet()


@pytest.fixture(scope="session")
def nasa():
    if not (DATA / "train_FD001.txt").exists():
        pytest.skip("run python -m turbine_rul.data first")
    return DATA
