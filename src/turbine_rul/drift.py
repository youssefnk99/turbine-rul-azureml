"""Detect when incoming sensor data no longer looks like the training fleet.

Statistical tests such as Kolmogorov Smirnov assume independent rows. Here the
rows of one engine are strongly related, so with thousands of cycles they always
report a difference. We measure the size of the change instead (population
stability index) and learn the normal amount of variation from the training
fleet itself, by comparing groups of training engines with each other.

A live fleet is always younger than a training fleet that ran until failure, and
sensors change with age. New data is therefore compared with training cycles of
the same age. Otherwise a perfectly normal young fleet raises an alarm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SENSORS, SETTINGS, load_cycles

SIGNALS = [*SETTINGS, *SENSORS]
BINS = 10
FLOOR = 1e-3
# Usual rule of thumb: above 0.25 the distribution has clearly moved.
MIN_LIMIT = 0.25
# One moving sensor is a sensor problem. Several at once is a fleet problem.
MIN_SIGNALS = 3
# Age groups, in cycles since the engine entered service.
AGES = [50, 100, 150, 200]


def _edges(x: np.ndarray) -> list[float]:
    inner = np.unique(np.quantile(x, np.linspace(0, 1, BINS + 1)[1:-1]))
    return inner.tolist()


def _counts(x: np.ndarray, age: np.ndarray, edges: list[float]) -> np.ndarray:
    """Cycles per age group (rows) and per value bin (columns)."""
    # side="left": a value equal to an edge stays with the values below it.
    idx = np.searchsorted(np.asarray(edges), x, side="left")
    width = len(edges) + 1
    flat = np.bincount(age * width + idx, minlength=(len(AGES) + 1) * width)
    return flat.reshape(len(AGES) + 1, width).astype(float)


def _age(df: pd.DataFrame) -> np.ndarray:
    return np.searchsorted(AGES, df["cycle"].to_numpy(), side="left")


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.maximum(expected, FLOOR), np.maximum(actual, FLOOR)
    return float(np.sum((a - e) * np.log(a / e)))


def _compare(reference: np.ndarray, new: np.ndarray) -> float:
    """PSI after giving the training fleet the same age mix as the new data."""
    known = reference.sum(axis=1) > 0
    per_age = reference[known] / reference[known].sum(axis=1, keepdims=True)
    weight = new[known].sum(axis=1)
    if weight.sum() == 0:
        raise ValueError("no cycle of a known age in the new data")
    expected = (weight[:, None] * per_age).sum(axis=0) / weight.sum()
    return psi(expected, new[known].sum(axis=0) / weight.sum())


def build_reference(df: pd.DataFrame, group: int = 20, rounds: int = 200, seed: int = 7) -> dict:
    """Describe the training fleet and learn how much a normal group can vary."""
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    units = df["unit"].unique()
    group = min(group, len(units) // 2)
    rows = {u: g.index.to_numpy() for u, g in df.groupby("unit")}
    draws = [
        np.concatenate([rows[u] for u in rng.choice(units, group, replace=False)])
        for _ in range(rounds)
    ]
    age, signals = _age(df), {}
    for name in SIGNALS:
        x = df[name].to_numpy(dtype=float)
        edges = _edges(x)
        counts = _counts(x, age, edges)
        normal = [_compare(counts, _counts(x[d], age[d], edges)) for d in draws]
        signals[name] = {
            "edges": edges,
            "counts": counts.astype(int).tolist(),
            "limit": max(MIN_LIMIT, float(np.quantile(normal, 0.99))),
        }
    return {"engines": int(len(units)), "signals": signals}


def check(df: pd.DataFrame, reference: dict) -> dict:
    age, values = _age(df), {}
    for name, ref in reference["signals"].items():
        new = _counts(df[name].to_numpy(dtype=float), age, ref["edges"])
        value = _compare(np.asarray(ref["counts"], dtype=float), new)
        values[name] = {"psi": round(value, 3), "limit": round(ref["limit"], 3)}
    moved = [n for n, v in values.items() if v["psi"] > v["limit"]]
    return {
        "drift": len(moved) >= MIN_SIGNALS,
        "engines": int(df["unit"].nunique()),
        "moved": sorted(moved, key=lambda n: -values[n]["psi"]),
        "signals": values,
    }


def check_fleets(df: pd.DataFrame, references: dict[str, dict]) -> dict:
    """Compare one fleet with each known fleet and keep the closest.

    Mixing the known fleets into a single reference would raise an alarm for each
    of them, because no single fleet looks like the mixture.
    """
    results = {name: check(df, ref) for name, ref in references.items()}
    closest = min(results, key=lambda n: sum(v["psi"] for v in results[n]["signals"].values()))
    return {"closest_fleet": closest, **results[closest]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare new data with the training fleets")
    parser.add_argument("--data", required=True, help="cycles file, NASA text format")
    parser.add_argument("--reference", required=True, help="drift_reference.json")
    parser.add_argument("--out", default="outputs/drift_report.json")
    args = parser.parse_args()

    result = check_fleets(load_cycles(args.data), json.loads(Path(args.reference).read_text()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"drift={result['drift']} closest={result['closest_fleet']} moved={result['moved']}")


if __name__ == "__main__":
    main()
