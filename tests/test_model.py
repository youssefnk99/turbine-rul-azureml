import json
import os
import subprocess
import sys

import mlflow
import numpy as np
import pytest
from mlflow.pyfunc import scoring_server

from turbine_rul.data import COLUMNS, export_batch, load_train
from turbine_rul.metrics import nasa_score, report
from turbine_rul.model import cross_validate, fit, input_example, save


@pytest.fixture(scope="module")
def saved(tmp_path_factory, nasa):
    """The real model, saved exactly as it is deployed."""
    train = load_train(nasa, "FD001")
    path = tmp_path_factory.mktemp("release") / "model"
    save(fit(train, "xgboost"), path, input_example(train))
    return path


def test_model_carries_the_package_azure_imports_to_serve_it(saved):
    assert "azureml-ai-monitoring" in (saved / "requirements.txt").read_text()


def test_late_predictions_cost_more_than_early_ones():
    assert nasa_score([50], [70]) > nasa_score([50], [30])
    assert nasa_score([50], [50]) == 0


def test_report_counts_missed_engines_and_false_alerts():
    r = report([10, 20, 100, 90], [12, 60, 25, 95])
    assert (r["engines_due"], r["due_found"], r["false_alerts"]) == (2, 1, 1)


def test_validation_engines_are_never_used_for_training(fleet, monkeypatch):
    from turbine_rul import model

    seen, original = [], model.fit

    def spy(df, name):
        seen.append(set(df["unit"]))
        return original(df, name)

    monkeypatch.setattr(model, "fit", spy)
    oof = cross_validate(fleet, "ridge", folds=4)
    assert len(oof) == len(fleet)
    assert all(len(units) == 9 for units in seen)


def test_answer_for_one_row_per_engine(fleet):
    out = fit(fleet, "ridge").predict(None, fleet[COLUMNS].sample(frac=1, random_state=0))
    assert list(out["unit"]) == sorted(fleet["unit"].unique())
    assert out["rul"].between(0, 125).all()


def test_missing_sensor_is_refused(fleet):
    model = fit(fleet, "ridge")
    with pytest.raises(ValueError, match="missing columns"):
        model.predict(None, fleet[COLUMNS].drop(columns="s4"))
    broken = fleet[COLUMNS].copy()
    broken.loc[5, "s4"] = np.nan
    with pytest.raises(ValueError, match="refuse to guess"):
        model.predict(None, broken)


def test_saved_model_works_without_the_repository(saved, nasa, tmp_path):
    """A server only receives the model folder, never this repository."""
    code = (
        "import mlflow, pandas as pd, sys;"
        "d = pd.read_csv(sys.argv[2]);"
        "print(mlflow.pyfunc.load_model(sys.argv[1]).predict(d).to_json(orient='records'))"
    )
    # Same file format as the batch endpoint, whole numbers included.
    export_batch(nasa, tmp_path)
    request = tmp_path / "fd001" / "fleet.csv"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-c", code, str(saved), str(request)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    rows = json.loads(done.stdout.splitlines()[-1])
    assert [r["unit"] for r in rows] == list(range(1, 101))


def test_control_request_through_the_scoring_server(saved):
    """Same HTTP layer as a deployed MLflow model, with the request used at each rollout."""
    from pathlib import Path

    from turbine_rul.rollout import check_answer

    body = json.loads(Path("azureml/sample-request.json").read_text())
    app = scoring_server.init(mlflow.pyfunc.load_model(str(saved)))
    answer = app.test_client().post("/invocations", json={"dataframe_split": body["input_data"]})
    assert answer.status_code == 200, answer.data[-2000:]
    check_answer(json.dumps(json.loads(answer.data)["predictions"]))
