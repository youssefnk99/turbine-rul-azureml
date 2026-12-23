"""Scores used to choose, accept or refuse a model."""

from __future__ import annotations

import numpy as np

# Below this many cycles left, the engine must be planned for maintenance.
ALERT_AT = 30


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def nasa_score(y, p) -> float:
    """Official PHM08 score. Predicting too late costs more than predicting too early."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def report(y, p) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    due, flagged = y <= ALERT_AT, p <= ALERT_AT
    hit = int((due & flagged).sum())
    return {
        "rmse": rmse(y, p),
        "mae": float(np.mean(np.abs(p - y))),
        "nasa_score": nasa_score(y, p),
        "nasa_score_per_engine": nasa_score(y, p) / len(y),
        "engines": int(len(y)),
        "engines_due": int(due.sum()),
        "due_found": hit,
        "false_alerts": int((flagged & ~due).sum()),
    }
