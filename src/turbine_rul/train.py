"""Choose a model by cross validation, test it once, and write a release folder.

release/
  model/                 MLflow model, ready for a managed endpoint
  evaluation.json        every score, and the reasons to refuse if any
  drift_reference.json   what each training fleet looks like
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from . import drift, gate
from .data import RUL_CAP, load_test, load_train, stack_fleets
from .metrics import report, rmse
from .model import CANDIDATES, cross_validate, fit, input_example, save


def select(train: pd.DataFrame, names: list[str], folds: int) -> dict[str, float]:
    # Reference point: always answer the average remaining life.
    scores = {"always_the_mean": rmse(train["rul"], np.full(len(train), train["rul"].mean()))}
    for name in names:
        scores[name] = rmse(train["rul"], cross_validate(train, name, folds))
        print(f"cv {name}: {scores[name]:.2f}", flush=True)
    return scores


def test(model, data_dir: str, fleet: str) -> dict[str, float]:
    """Score the last known cycle of each official test engine."""
    cycles, truth = load_test(data_dir, fleet)
    last = cycles.groupby("unit").tail(1).index
    return report(truth, model.predict_cycles(cycles).loc[last])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--fleets", nargs="+", default=["FD001"])
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES), choices=CANDIDATES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", default="release")
    args = parser.parse_args()

    frames = [load_train(args.data_dir, fleet) for fleet in args.fleets]
    train = stack_fleets(frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run():
        mlflow.log_params(
            {"fleets": " ".join(args.fleets), "engines": train["unit"].nunique(), "cap": RUL_CAP}
        )
        cv = select(train, args.candidates, args.folds)
        best = min(args.candidates, key=cv.get)
        model = fit(train, best)
        tests = {fleet: test(model, args.data_dir, fleet) for fleet in args.fleets}
        evaluation = {
            "model": best,
            "fleets": args.fleets,
            "cv_rmse": cv,
            "test": tests,
            "refusals": gate.refusals(tests),
        }

        mlflow.log_param("model", best)
        mlflow.log_metrics({f"cv_rmse_{name}": value for name, value in cv.items()})
        for fleet, result in tests.items():
            mlflow.log_metrics({f"{fleet}_{name}": value for name, value in result.items()})

        save(model, out / "model", input_example(train))
        references = {
            fleet: drift.build_reference(frame)
            for fleet, frame in zip(args.fleets, frames, strict=True)
        }
        (out / "drift_reference.json").write_text(json.dumps(references))
        (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
        mlflow.log_artifact(str(out / "evaluation.json"))

    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
