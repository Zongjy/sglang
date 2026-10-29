"""Plot only throughput from a benchmark summary.csv or plots/comparison.csv."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {
    "dflash+serial+cut": ("Serial + CUT", "#0072B2", "o"),
    "dflash+tbo+cut": ("TBO + CUT", "#009E73", "^"),
}
DATASETS = {"sharegpt": "ShareGPT", "math500": "MATH-500"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, help="Output prefix, without .png/.pdf")
    args = parser.parse_args()
    points = {}
    with args.csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] not in DATASETS or row["label"] not in METHODS:
                continue
            key = row["dataset"], row["label"], int(row["max_concurrency"])
            if key in points:
                raise ValueError(f"Duplicate point {key}; provide one summary or an aggregated CSV")
            if "completed" in row and int(row["completed"]) != int(row["num_requests"]):
                raise ValueError(f"Incomplete point: {key}")
            value = float(row["output_throughput_tok_s"])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid throughput: {key}")
            points[key] = value
    datasets = [d for d in DATASETS if any(k[0] == d for k in points)]
    if not datasets:
        raise ValueError("No serial CUT / TBO+CUT results found")

    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.8), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        cs = sorted({c for d, _, c in points if d == dataset})
        for method, (label, color, marker) in METHODS.items():
            values = [points[dataset, method, c] for c in cs]
            ax.plot(cs, values, label=label, color=color, marker=marker, linewidth=2)
        ax.set(title=DATASETS[dataset], xlabel="Concurrency", ylabel="Output throughput (tokens/s)")
        ax.set_xticks(cs)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    output = args.output or args.csv_path.parent / "throughput"
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = Path(f"{output}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
