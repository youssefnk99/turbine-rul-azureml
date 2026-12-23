"""Decide whether a trained model may be deployed."""

from __future__ import annotations

# Fixed after the first study. Cycles of error on the official NASA test engines.
MAX_RMSE = {"FD001": 14.0, "FD002": 16.0}
# Share of the engines close to failure that the model must find.
MIN_FOUND = 0.80
# Small losses against the live model are accepted, because the test sets are small.
TOLERANCE = 1.05


def refusals(tests: dict[str, dict], live: dict[str, float] | None = None) -> list[str]:
    """Reasons to refuse the model. An empty list means it can go out.

    `tests` holds one report per fleet. `live` holds the RMSE of the model that is
    serving now, per fleet. A fleet it was not trained on is simply absent.
    """
    reasons = []
    for fleet, result in tests.items():
        limit = MAX_RMSE.get(fleet)
        if limit is None:
            reasons.append(f"{fleet}: no limit defined for this fleet")
            continue
        if result["rmse"] > limit:
            reasons.append(f"{fleet}: RMSE {result['rmse']:.2f} above {limit}")
        found = result["due_found"] / max(result["engines_due"], 1)
        if found < MIN_FOUND:
            reasons.append(f"{fleet}: finds {found:.0%} of engines close to failure")
    for fleet, rmse in (live or {}).items():
        if fleet not in tests:
            reasons.append(f"{fleet}: served today but not tested")
        elif tests[fleet]["rmse"] > rmse * TOLERANCE:
            reasons.append(f"{fleet}: RMSE {tests[fleet]['rmse']:.2f}, live model has {rmse:.2f}")
    return reasons
