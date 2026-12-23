"""Summarize repeated runs without opening a checkpoint or modifying a run."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

NAMES = {
    "gatv2": "Heterogeneous GATv2 + GRU",
    "gat": "Homogeneous GAT + GRU",
    "lstm": "Flat LSTM",
    "edge-gru": "Edge statistics + GRU",
}


def summarize(path: Path) -> dict:
    results = json.loads(path.read_text(encoding="utf-8"))
    groups = {}
    seeds = None
    for coverage in ("observed", "common"):
        for model in NAMES:
            runs = [
                r
                for r in results
                if r["run"]["model"] == model and r["run"]["coverage"] == coverage
            ]
            ids = {r["run"]["seed"] for r in runs}
            if len(ids) < 2 or len(ids) != len(runs) or (seeds is not None and seeds != ids):
                raise ValueError("Each combination must have the same distinct seeds")
            seeds = ids
            values = [r["macro_f1"] for r in runs]
            groups[coverage, model] = (mean(values), stdev(values))
    return groups


def plot(groups: dict) -> Figure:
    fig = Figure(figsize=(10.0, 4.65), facecolor="white")
    axis = fig.add_axes([0.30, 0.17, 0.65, 0.61])
    ink = "#192a36"
    fig.text(
        0.028,
        0.90,
        "How recording length changes the comparison",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.028,
        0.83,
        "Test macro F1 across training seeds. Whiskers show one sample standard deviation.",
        fontsize=10.5,
        color="#405667",
    )
    axis.set(xlim=(0, 1.035), ylim=(-0.5, 3.5))
    axis.xaxis.set_major_locator(MultipleLocator(0.2))
    axis.grid(axis="x", color="#d9e2e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_yticks([3, 2, 1, 0], labels=list(NAMES.values()))
    axis.tick_params(axis="both", length=0, pad=8, colors=ink, labelsize=10.5)
    axis.spines[:].set_visible(False)
    for coverage, offset, color, label in [
        ("observed", 0.16, "#126760", "All observations"),
        ("common", -0.16, "#a33e20", "Shared duration (exploratory)"),
    ]:
        scores, errors = zip(*(groups[coverage, name] for name in NAMES), strict=True)
        y = [3 - i + offset for i in range(4)]
        axis.barh(
            y,
            scores,
            xerr=errors,
            height=0.28,
            color=color,
            label=label,
            error_kw={"capsize": 3, "elinewidth": 1.1, "ecolor": ink},
        )
        for pos, score, err in zip(y, scores, errors, strict=True):
            axis.text(
                score - err - 0.018,
                pos,
                f"{score:.3f}",
                color="white",
                ha="right",
                va="center",
                fontsize=9.2,
                weight="bold",
            )
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.095),
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=ink,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    groups = summarize(args.summary)
    for (coverage, model), (value, sd) in groups.items():
        print(f"{coverage:10s}  {NAMES[model]:30s}  {value:.4f}  SD {sd:.4f}")
    if args.figure:
        plot(groups).savefig(args.figure, dpi=180)


if __name__ == "__main__":
    main()
