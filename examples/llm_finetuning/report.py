"""Summarize a completed --compare run without loading the model."""

import csv
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def summarize(root):
    report = json.loads((root / "results.json").read_text())
    curves = defaultdict(list)
    weights = defaultdict(list)
    with (root / "test.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "method", "nll", "accuracy", "choice_accuracy"])
        base = report["base"]
        writer.writerow(["", "base", base["nll"], base["accuracy"], base["choice_accuracy"]])
        for run in report["runs"]:
            method, seed, test = run["method"], run["seed"], run["test"]
            writer.writerow([seed, method, test["nll"], test["accuracy"], test["choice_accuracy"]])
            path = root / str(seed) / method / "validation.json"
            history = json.loads(path.read_text())
            steps = [v["step"] for v in history]
            curves[method].append([v["nll"] for v in history])
            weights[method].append(history[-1]["weights"])

    colors = {
        "uniform": "#727988",
        "pooled": "#aa6a27",
        "RAD": "#386ac6",
        "NS": "#7d4ead",
        "CG": "#00816f",
    }
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.1), width_ratios=[1.45, 1], layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.14)
    for ax in (left, right):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2cbd3")
        ax.grid(axis="y", color="#e1e6ec")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    for name, series in curves.items():
        left.plot(
            steps,
            np.mean(series, axis=0),
            label=name,
            color=colors[name],
            lw=2,
            linestyle="--" if name.islower() else "-",
            marker="o" if len(steps) == 1 else None,
        )
    left.set_title("Validation loss", loc="left", weight="bold", pad=12)
    left.set_xlabel("Outer iteration")
    left.set_ylabel("Full-vocabulary NLL")
    left.legend(edgecolor="none", framealpha=1, ncols=3, fontsize=9)
    x = np.arange(len(report["noise"]))
    for i, name in enumerate(("RAD", "NS", "CG")):
        right.bar(
            x + (i - 1) * 0.25,
            np.mean(weights[name], axis=0),
            width=0.23,
            label=name,
            color=colors[name],
        )
    right.set_title("Learned source weights", loc="left", weight="bold", pad=12)
    right.set_xlabel("Probability of an incorrect annotation")
    right.set_xticks(x, [f"{rate:.0%}" for rate in report["noise"]])
    right.set_ylim(0, 1)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.legend(edgecolor="none", framealpha=1)
    fig.savefig(root / "validation.png", dpi=160)
    plt.close(fig)
