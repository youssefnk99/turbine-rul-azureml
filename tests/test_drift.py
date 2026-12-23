import pytest

from conftest import make_fleet
from turbine_rul import drift
from turbine_rul.data import load_cycles, load_test, load_train


def test_same_fleet_is_quiet_and_new_altitude_is_not():
    reference = drift.build_reference(make_fleet(40, 1), rounds=50)
    assert not drift.check(make_fleet(40, 2), reference)["drift"]
    assert drift.check(make_fleet(20, 3, altitude=20.0), reference)["drift"]


def test_a_young_fleet_is_not_an_alarm():
    """Engines in service are younger than engines that ran until failure."""
    reference = drift.build_reference(make_fleet(40, 1), rounds=50)
    young = make_fleet(40, 4)
    assert not drift.check(young[young["cycle"] <= 100], reference)["drift"]


def test_one_faulty_sensor_is_reported_without_a_fleet_alarm():
    reference = drift.build_reference(make_fleet(40, 1), rounds=50)
    new = make_fleet(40, 5)
    new["s4"] += 50
    result = drift.check(new, reference)
    assert result["moved"] == ["s4"] and not result["drift"]


@pytest.fixture(scope="module")
def references(nasa):
    return {f: drift.build_reference(load_train(nasa, f), rounds=50) for f in ("FD001", "FD002")}


def test_nasa_fleets(nasa, references):
    fleet_1, fleet_2 = (load_cycles(nasa / f"test_{f}.txt") for f in ("FD001", "FD002"))
    only_first = {"FD001": references["FD001"]}
    assert not drift.check_fleets(fleet_1, only_first)["drift"]
    assert drift.check_fleets(fleet_2, only_first)["drift"]
    # Once the second fleet is part of the training data, the alarm must stop.
    for name, cycles in (("FD001", fleet_1), ("FD002", fleet_2)):
        result = drift.check_fleets(cycles, references)
        assert result["closest_fleet"] == name and not result["drift"]


def test_answers_match_the_number_of_engines(nasa):
    cycles, truth = load_test(nasa, "FD002")
    assert cycles["unit"].nunique() == len(truth) == 259
