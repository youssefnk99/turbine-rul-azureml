"""Rebuild the numbers and the figure of the README.

The model trained on the first fleet meets a second fleet that flies in six
conditions instead of one. Then it is trained again with both fleets.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from turbine_rul.data import load_test, load_train, stack_fleets
from turbine_rul.metrics import ALERT_AT, report
from turbine_rul.model import fit

DATA = "data/raw"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SAFE, DUE = "#257de0", "#f47230"


def predict(model, fleet):
    cycles, truth = load_test(DATA, fleet)
    last = cycles.groupby("unit").tail(1).index
    return truth.to_numpy(), model.predict_cycles(cycles).loc[last].to_numpy()


def main():
    first, second = (load_train(DATA, f) for f in ("FD001", "FD002"))
    models = {
        "Before: trained on the first fleet only": fit(first, "xgboost"),
        "After: trained on both fleets": fit(stack_fleets([first, second]), "xgboost"),
    }
    results = {
        title: {fleet: report(*predict(model, fleet)) for fleet in ("FD001", "FD002")}
        for title, model in models.items()
    }
    Path("docs/study.json").write_text(json.dumps(results, indent=2) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3), sharex=True, sharey=True)
    for ax, (title, model) in zip(axes, models.items(), strict=True):
        truth, guess = predict(model, "FD002")
        due = truth <= ALERT_AT
        ax.axhspan(0, ALERT_AT, color=GRID, alpha=0.6, lw=0)
        ax.plot([0, 125], [0, 125], color=MUTED, lw=1)
        for mask, color, name in (
            (~due, SAFE, "more than 30 cycles left"),
            (due, DUE, "30 cycles or fewer left"),
        ):
            ax.scatter(
                truth[mask], guess[mask], s=34, color=color, edgecolor="white", lw=0.8, label=name
            )
        r = results[title]["FD002"]
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=24)
        ax.text(
            0, 1.025,
            f"{r['due_found']} of {r['engines_due']} engines close to failure found, "
            f"RMSE {r['rmse']:.1f} cycles",
            transform=ax.transAxes, color=MUTED,
        )  # fmt: skip
        ax.set(xlim=(-4, 129), ylim=(-4, 129), xticks=range(0, 126, 25), yticks=range(0, 126, 25))
        ax.set_xlabel("True cycles left", color=MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Predicted cycles left", color=MUTED)
    axes[0].text(127, 3, "maintenance planned", color=MUTED, ha="right", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, labelcolor=MUTED)
    fig.suptitle(
        "Second fleet, 259 engines the model never saw",
        x=0.065, ha="left", color=INK, fontsize=13,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("docs/new_fleet.png", dpi=150)


if __name__ == "__main__":
    main()
