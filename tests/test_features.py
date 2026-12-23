import numpy as np
import pandas as pd

from turbine_rul.data import SENSORS, stack_fleets
from turbine_rul.features import WINDOW, RegimeScaler, build_features, rolling_features


def test_rolling_features_match_a_direct_computation(fleet):
    z = RegimeScaler().fit(fleet).transform(fleet)
    fast = rolling_features(z, fleet["unit"])
    row = fleet.index[fleet["unit"] == 3][70]
    past = z["s2"].loc[row - WINDOW + 1 : row].to_numpy()
    assert np.isclose(fast.loc[row, "s2_mean"], past.mean())
    assert np.isclose(fast.loc[row, "s2_std"], past.std())
    assert np.isclose(fast.loc[row, "s2_slope"], np.polyfit(np.arange(WINDOW), past, 1)[0])


def test_the_future_never_changes_a_feature(fleet):
    scaler = RegimeScaler().fit(fleet)
    engine = fleet[fleet["unit"] == 1].reset_index(drop=True)
    whole = build_features(engine, scaler)
    cut = build_features(engine.iloc[:80], scaler)
    pd.testing.assert_frame_equal(whole.iloc[:80], cut)


def test_the_last_window_is_enough(fleet):
    """The caller can send 30 cycles instead of the full history."""
    scaler = RegimeScaler().fit(fleet)
    engine = fleet[fleet["unit"] == 2].reset_index(drop=True)
    whole = build_features(engine, scaler).iloc[-1]
    short = build_features(engine.tail(WINDOW), scaler).iloc[-1]
    assert np.allclose(whole, short, atol=1e-6)


def test_one_engine_does_not_leak_into_another(fleet):
    scaler = RegimeScaler().fit(fleet)
    both = build_features(fleet[fleet["unit"].isin([1, 2])], scaler)
    alone = build_features(fleet[fleet["unit"] == 2], scaler)
    pd.testing.assert_frame_equal(both.loc[alone.index], alone)


def test_scaler_removes_the_effect_of_altitude():
    from conftest import make_fleet

    mixed = stack_fleets([make_fleet(6, 1), make_fleet(6, 2, altitude=20.0)])
    z = RegimeScaler().fit(mixed).transform(mixed)
    low, high = z[mixed["op1"] < 10], z[mixed["op1"] > 10]
    assert np.allclose(low[SENSORS].mean(), high[SENSORS].mean(), atol=1e-6)
    assert mixed.groupby("unit")["cycle"].min().eq(1).all()
