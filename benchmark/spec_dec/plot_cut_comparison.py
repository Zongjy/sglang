#!/usr/bin/env python3
"""Plot CUT / CUT-online / TBO+CUT Poisson runs; requires matplotlib.

Usage: python plot_cut_comparison.py RESULTS_ROOT [--output-dir DIR]
Accepts a run root with r*/compare/summary.csv, a compare directory, or one CSV.
Across repetitions, pool throughput by elapsed time and lengths by verify rounds.
Error bars show the observed min/max across runs, not confidence intervals.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


METHODS = {
    "dflash+cut": ("DFlash + CUT", "#0072B2", "o", "-"),
    "dflash+cut-online": ("DFlash + CUT-online", "#D55E00", "s", "--"),
    "dflash+tbo+cut": ("DFlash + TBO + CUT", "#009E73", "^", "-."),
}
DATASETS = {"sharegpt": "ShareGPT", "cnn": "CNN/DailyMail",
            "math500": "MATH-500", "humaneval": "HumanEval"}
METRICS = ("output_throughput_tok_s", "mean_decode_advance", "mean_spec_cap_length")
NUMERIC_FIELDS = (
    "max_concurrency", "request_rate_rps", "num_requests", "completed",
    "measurement_duration_s", "output_throughput_tok_s", "mean_decode_advance",
    "mean_spec_cap_length", "total_spec_verify_ct", "total_spec_num_correct_drafts",
    "num_gpus", "spec_metric_requests",
)


def load_runs(root):
    files = ([root] if root.is_file() else
             sorted(root.glob("r*/compare/summary.csv")) or [root / "summary.csv"])
    groups, reference_keys = defaultdict(list), None
    for path in files:
        keys = set()
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                if raw["label"] not in METHODS:
                    continue
                row = {k: (float(raw[k]) if raw.get(k) else None)
                       for k in NUMERIC_FIELDS}
                row.update(dataset=raw["dataset"], label=raw["label"])
                key = (row["dataset"], row["label"], int(row["max_concurrency"]))
                if key in keys:
                    raise ValueError(f"Duplicate point in {path}: {key}")
                keys.add(key)
                for name in (*METRICS, "measurement_duration_s", "total_spec_verify_ct"):
                    value = row.get(name)
                    if value is None or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Missing/invalid {name} in {path}: {key}")
                if row["completed"] != row["num_requests"] or row["completed"] <= 0:
                    raise ValueError(f"Incomplete requests in {path}: {key}")
                if row["spec_metric_requests"] != row["completed"]:
                    raise ValueError(f"Incomplete speculative metrics in {path}: {key}")
                if (row["num_requests"] != 4 * key[2]
                        or row["request_rate_rps"] != key[2] / 2):
                    raise ValueError(f"Expected QPS=C/2 and N=4C: {path}: {key}")
                groups[key].append(row)
        if not keys:
            raise ValueError(f"No matching rows in {path}")
        expected = {(d, m, c) for d, _, _ in keys for m in METHODS
                    for c in {k[2] for k in keys}}
        if keys != expected:
            raise ValueError(f"Missing points in {path}: {sorted(expected - keys)}")
        if reference_keys is not None and keys != reference_keys:
            raise ValueError(f"Repetitions cover different points: {path}")
        reference_keys = keys
    return groups, files


def aggregate(groups):
    result = {}
    for key, runs in groups.items():
        duration = sum(r["measurement_duration_s"] for r in runs)
        rounds = sum(r["total_spec_verify_ct"] for r in runs)
        gpus = {int(r["num_gpus"]) for r in runs}
        if len(gpus) != 1:
            raise ValueError(f"Inconsistent GPU counts for {key}: {sorted(gpus)}")
        row = dict(dataset=key[0], label=key[1], max_concurrency=key[2],
                   repeats=len(runs), num_gpus=gpus.pop(),
                   completed=sum(r["completed"] for r in runs),
                   measurement_duration_s=duration, total_spec_verify_ct=rounds)
        # The saved throughput * duration recovers the measured output token count.
        row["output_throughput_tok_s"] = sum(
            r["output_throughput_tok_s"] * r["measurement_duration_s"] for r in runs
        ) / duration
        row["mean_accept_length"] = 1 + sum(
            r["total_spec_num_correct_drafts"] for r in runs
        ) / rounds
        for name in ("mean_decode_advance", "mean_spec_cap_length"):
            row[name] = sum(r[name] * r["total_spec_verify_ct"] for r in runs) / rounds
        for name in METRICS:
            row[name + "_min"] = min(r[name] for r in runs)
            row[name + "_max"] = max(r[name] for r in runs)
        result[key] = row
    for (dataset, _, concurrency), row in result.items():
        baseline = result[dataset, "dflash+cut", concurrency]["output_throughput_tok_s"]
        row["speedup_vs_cut"] = row["output_throughput_tok_s"] / baseline
    return result


def draw(ax, data, dataset, metric, concurrencies, bars=False):
    width = 0.24
    for index, (method, (label, color, marker, line)) in enumerate(METHODS.items()):
        rows = [data[dataset, method, c] for c in concurrencies]
        values = [r[metric] for r in rows]
        errors = None
        if rows[0]["repeats"] > 1:
            errors = ([max(0, r[metric] - r[metric + "_min"]) for r in rows],
                      [max(0, r[metric + "_max"] - r[metric]) for r in rows])
        if bars:
            positions = [x + (index - (len(METHODS) - 1) / 2) * width
                         for x in range(len(rows))]
            ax.bar(positions, values, width=width, yerr=errors, color=color,
                   edgecolor="white", linewidth=0.5, capsize=3, label=label)
        else:
            ax.errorbar(range(len(rows)), values, yerr=errors, color=color,
                        marker=marker, linestyle=line, linewidth=1.8, markersize=6,
                        capsize=3, label=label)
    ax.set_xticks(range(len(concurrencies)), concurrencies)
    ax.set_xlim((-0.5, len(concurrencies) - 0.5) if bars
                else (-0.2, len(concurrencies) - 0.8))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Concurrency cap C")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def decorate(fig, title, repeats, footer, gpus, bars=False):
    fig.suptitle(title, y=0.985, fontsize=15, weight="bold")
    handles = [(Patch(label=label, facecolor=color) if bars else
                Line2D([], [], label=label, color=color, marker=marker, linestyle=line))
               for label, color, marker, line in METHODS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.943),
               ncol=3, frameon=False)
    run_note = "1 run; no error bars" if repeats == 1 else f"{repeats} runs; bars = observed min/max"
    fig.text(0.5, 0.035, f"Poisson arrivals | QPS = C/2 | N = 4C | {gpus} GPUs | {run_note}",
             ha="center", fontsize=9, color="#444444")
    fig.text(0.5, 0.009, footer, ha="center", fontsize=8, color="#555555")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.results.resolve()
    out = args.output_dir or (root.parent if root.is_file() else root) / "plots"
    groups, sources = load_runs(root)
    data = aggregate(groups)
    present = {k[0] for k in data}
    datasets = [d for d in DATASETS if d in present] + sorted(present - DATASETS.keys())
    concurrencies = sorted({k[2] for k in data})
    repeats = len(sources)
    gpus = {r["num_gpus"] for r in data.values()}
    if len(gpus) != 1:
        raise ValueError(f"Inconsistent GPU counts across points: {sorted(gpus)}")
    gpus = gpus.pop()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200})
    out.mkdir(parents=True, exist_ok=True)
    csv_rows = sorted(data.values(), key=lambda r: (datasets.index(r["dataset"]),
                      r["max_concurrency"], list(METHODS).index(r["label"])))
    with (out / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    columns = min(2, len(datasets))
    nrows = math.ceil(len(datasets) / columns)
    fig, axes = plt.subplots(nrows, columns, figsize=(10, 3 * nrows + 0.8), squeeze=False)
    for ax, dataset in zip(axes.flat, datasets):
        draw(ax, data, dataset, "output_throughput_tok_s", concurrencies)
        ax.set_title(DATASETS.get(dataset, dataset))
        ax.set_ylabel("Output throughput (tokens/s)")
    for ax in list(axes.flat)[len(datasets):]:
        ax.set_visible(False)
    decorate(fig, "Serving throughput", repeats,
             "Total output tokens / measured wall time; warmup excluded.", gpus)
    fig.tight_layout(rect=(0, 0.07, 1, 0.89), h_pad=2)
    save(fig, out, "throughput_4datasets")

    fig, axes = plt.subplots(2, len(datasets), figsize=(3.35 * len(datasets), 6.6),
                             squeeze=False, sharey="row")
    for i, dataset in enumerate(datasets):
        for row, metric in enumerate(("mean_decode_advance", "mean_spec_cap_length")):
            draw(axes[row, i], data, dataset, metric, concurrencies, bars=True)
        axes[0, i].set_title(DATASETS.get(dataset, dataset))
    for row, metric in enumerate(("mean_decode_advance", "mean_spec_cap_length")):
        axes[row, 0].set_ylim(0, 1.12 * max(r[metric + "_max"] for r in data.values()))
    axes[0, 0].set_ylabel("Effective accepted length\n(tokens / request verify round)")
    axes[1, 0].set_ylabel("Verification length\n(positions / request verify round)")
    decorate(fig, "Acceptance and verification lengths", repeats,
             "Top: emitted decode tokens / verify rounds, excluding the initial token. "
             "Bottom: kept verification positions, including the anchor.", gpus, bars=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.89), h_pad=2)
    save(fig, out, "verify_accept_lengths_4datasets")
    (out / "plot_notes.txt").write_text(
        "Sources:\n" + "\n".join(str(p) for p in sources) + "\n\n"
        "Throughput is pooled by duration; lengths are weighted by request verify rounds.\n"
        "mean_decode_advance is plotted for consistent final-step truncation semantics.\n"
        "Raw mean_accept_length (1 + accepted drafts / verify rounds) is kept in comparison.csv.\n"
        "Error bars, when multiple runs exist, are observed min/max, not confidence intervals.\n"
        "speedup_vs_cut compares the same dataset and concurrency; all methods use 2 GPUs.\n"
    )
    print(f"{repeats} run(s), {len(data)} points. Output: {out.resolve()}")


def save(fig, out, name):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
