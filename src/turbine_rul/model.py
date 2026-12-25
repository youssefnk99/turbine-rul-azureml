"""Candidate models, and the MLflow model that is actually deployed."""

from __future__ import annotations

import shutil
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from .data import COLUMNS, RUL_CAP
from .features import RegimeScaler, build_features
from .metrics import ALERT_AT

SEED = 7

CANDIDATES = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)),
    "knn": lambda: make_pipeline(
        StandardScaler(), KNeighborsRegressor(50, weights="distance", n_jobs=-1)
    ),
    "svm": lambda: make_pipeline(StandardScaler(), SVR(C=20, gamma=0.005, epsilon=5)),
    "random_forest": lambda: RandomForestRegressor(
        200, min_samples_leaf=20, max_features=0.33, n_jobs=-1, random_state=SEED
    ),
    "xgboost": lambda: XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=20,
        n_jobs=-1,
        random_state=SEED,
    ),
}


class TurbineRUL(mlflow.pyfunc.PythonModel):
    """Raw sensor history in, one prediction per engine out."""

    def __init__(self, scaler: RegimeScaler, regressor):
        self.scaler = scaler
        self.regressor = regressor

    def predict_cycles(self, df: pd.DataFrame) -> pd.Series:
        """Prediction after every cycle. Used for evaluation."""
        x = build_features(df, self.scaler)
        return pd.Series(self.regressor.predict(x), index=df.index).clip(0, RUL_CAP)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        missing = [c for c in COLUMNS if c not in model_input.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        df = model_input[COLUMNS]
        if df.isna().any().any():
            raise ValueError("missing sensor values: refuse to guess a remaining life")
        df = df.sort_values(["unit", "cycle"], ignore_index=True)
        rul = self.predict_cycles(df)
        last = df.groupby("unit").tail(1).index
        out = df.loc[last, ["unit", "cycle"]].copy()
        out["rul"] = rul.loc[last].astype(float).round(1)
        out["plan_maintenance"] = rul.loc[last] <= ALERT_AT
        return out.reset_index(drop=True)


def fit(df: pd.DataFrame, name: str) -> TurbineRUL:
    scaler = RegimeScaler().fit(df)
    regressor = CANDIDATES[name]().fit(build_features(df, scaler), df["rul"])
    return TurbineRUL(scaler, regressor)


def input_example(df: pd.DataFrame) -> pd.DataFrame:
    unit = df["unit"].iloc[0]
    return df.loc[df["unit"] == unit, COLUMNS].head(3).reset_index(drop=True)


def save(model: TurbineRUL, path: str | Path, example: pd.DataFrame) -> None:
    # MLflow refuses to write over an earlier model.
    shutil.rmtree(path, ignore_errors=True)
    signature = mlflow.models.infer_signature(example, model.predict(None, example))
    requirements = [
        "mlflow==2.16.2",
        "xgboost==2.1.1",
        "scikit-learn==1.5.2",
        "pandas==2.2.3",
        "numpy==1.26.4",
        "scipy==1.13.1",
        "setuptools<81",
        # The program Azure adds in front of the model imports this package.
        "azureml-ai-monitoring==1.0.0",
    ]
    mlflow.pyfunc.save_model(
        path=str(path),
        python_model=model,
        signature=signature,
        input_example=example,
        code_paths=[str(Path(__file__).parent)],
        pip_requirements=requirements,
    )


def cross_validate(df: pd.DataFrame, name: str, folds: int = 5) -> np.ndarray:
    """Out of fold predictions. An engine is never in both training and validation."""
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(df))
    for fit_rows, held_out in GroupKFold(folds).split(df, groups=df["unit"]):
        model = fit(df.iloc[fit_rows], name)
        oof[held_out] = model.predict_cycles(df.iloc[held_out]).to_numpy()
    return oof
