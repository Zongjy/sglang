#!/usr/bin/env python3
"""Plot the throughput/GPU frontier, plus throughput, TPOT p99 and TTFT p50 vs concurrency.

TPS = 1 / mean_tpot_s (decode speed, excluding TTFT and client queueing).
Throughput/GPU counts every participating GPU, including a remote PSD drafter.
Total throughput (throughput.pdf) is output token/s for the whole run, unnormalized.
Each method's curve connects measured batch/concurrency points without fitting.
Colors and markers identify methods; all batch sizes use the same method marker.
Cut variants share their drafter color and use dashed/dotted lines with hollow markers.
--include draws only the listed methods, --exclude drops the listed ones; both accept
repeats and comma-separated lists, and both filter throughput_points.csv.
For this online benchmark, B is max_concurrency, not a measured fixed batch size.
"""

import argparse
import csv
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLES = {
    "AR": dict(color="gray", linestyle="-", marker="x"),
    "Standalone": dict(color="tab:blue", linestyle="-", marker="o"),
    "Standalone+SBO-spectre": dict(
        color="tab:blue", linestyle="--", marker="o", markerfacecolor="none"
    ),
    "EAGLE3": dict(color="tab:orange", linestyle="-", marker="s"),
    "EAGLE3+SBO-spectre": dict(
        color="tab:orange", linestyle="--", marker="s", markerfacecolor="none"
    ),
    "dflash": dict(color="tab:green", linestyle="-", marker="^"),
    "dflash+serial": dict(color="tab:green", linestyle="-", marker="^"),
    "dflash+serial+cut": dict(
        color="tab:green", linestyle="--", marker="^", markerfacecolor="none"
    ),
    "dflash-cut": dict(
        color="tab:green", linestyle="--", marker="^", markerfacecolor="none"
    ),
    "dspark": dict(color="tab:brown", linestyle="-", marker="h"),
    "dspark-cut": dict(
        color="tab:brown", linestyle="--", marker="h", markerfacecolor="none"
    ),
    "dflash+tbo+cut": dict(
        color="tab:green", linestyle=":", marker="v", markerfacecolor="none"
    ),
    "dspark+tbo+cut": dict(
        color="tab:brown", linestyle=":", marker="v", markerfacecolor="none"
    ),
}
DISPLAY_NAMES = {label: label.replace("+", " + ") for label in STYLES}
DISPLAY_NAMES.update({label: label for label in ("dflash+tbo+cut", "dspark+tbo+cut")})
DATASET_NAMES = {
    "sharegpt": "ShareGPT", "math500": "MATH-500",
    "humaneval": "HumanEval", "alpaca": "Alpaca", "cnn": "CNN/DailyMail",
}


def parse_labels(items):
    """Split --include/--exclude values; accepts repeats and comma-separated lists."""
    return {
        label.strip() for item in items for label in item.split(",") if label.strip()
    }


def style_for(label):
    if label in STYLES:
        return STYLES[label]
    parts = label.split("+")
    budget = next(
        (int(p[4:]) for p in parts if p.startswith("tree") and p[4:].isdigit()),
        None,
    )
    if parts[0] in ("dflash", "dspark") and (budget or parts[1:] == ["tbo"]):
        style = dict(STYLES[parts[0]])
        cut, parallel = "cut" in parts, "tbo" in parts
        style["linestyle"] = (
            ":" if cut and parallel else "--" if cut else "-." if parallel else "-"
        )
        style["marker"] = {8: "o", 16: "s", 32: "D"}.get(budget, "P")
        if cut:
            style["markerfacecolor"] = "none"
        return style
    raise SystemExit(f"unknown plot label: {label}")


def curve_style(label):
    """Plot kwargs for one method curve."""
    style = style_for(label)
    return dict(style, linewidth=1.8, markersize=6, markeredgewidth=1, zorder=2)


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"expected a positive finite number, got {value!r}")
    return number


def positive_int(value):
    number = positive_number(value)
    if not number.is_integer():
        raise ValueError(f"expected an integer, got {value!r}")
    return int(number)


def gpu_count(args, dataset, label, row):
    """Prefer explicit counts, then the saved launch/config, then CLI defaults."""
    if label in args.gpu_counts:
        return args.gpu_counts[label]
    if row.get("num_gpus"):
        return positive_int(row["num_gpus"])
    root = args.csv_path.parent
    if dataset and (root / dataset).is_dir():
        root /= dataset
    method_dirs = [root / label, *sorted(root.glob(f"*/{label}"))]
    remote_draft = "tbo" in label.split("+") or "SBO-spectre" in label
    for method_dir in method_dirs:
        commands = sorted(method_dir.glob(f"c{row['max_concurrency']}_*/command.sh"))
        if not commands:
            continue
        config_path = method_dir.parent / "config.json"
        if remote_draft and config_path.is_file():
            config = json.loads(config_path.read_text())
            return positive_int(config["tp_size"]) + len(
                config["draft_gpus"].split(",")
            )
        command = shlex.split(commands[0].read_text())
        if remote_draft:
            participants = {}
            for word in command:
                if not word.startswith("{"):
                    continue
                try:
                    saved = json.loads(word)
                    argv = saved["command"]
                    role = argv[argv.index("--role") + 1]
                    if role == "target":
                        participants[role] = int(argv[argv.index("--target-tp") + 1])
                    elif role == "draft":
                        participants[role] = len(
                            saved["env"]["CUDA_VISIBLE_DEVICES"].split(",")
                        )
                except (ValueError, KeyError, TypeError):
                    continue
            if "target" in participants and "draft" in participants:
                return positive_int(participants["target"] + participants["draft"])
        for flag in ("--tensor-parallel-size", "--tp-size"):
            if flag in command:
                return positive_int(command[command.index(flag) + 1])
        for word in command:
            if word.startswith("CUDA_VISIBLE_DEVICES="):
                devices = word.split("=", 1)[1].split(",")
                if all(device.strip() for device in devices):
                    return len(devices)
    count = args.target_gpus + (args.draft_gpus if remote_draft else 0)
    key = (dataset, label)
    if key not in args.fallbacks:
        print(
            f"{dataset or args.csv_path.parent.name}/{label}: no saved GPU count; using {count} GPUs (CLI defaults)",
            file=sys.stderr,
        )
        args.fallbacks.add(key)
    return count


def load_groups(args):
    datasets = defaultdict(lambda: defaultdict(list))
    with args.csv_path.open(newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), 2):
            if not row.get("label"):
                continue
            try:
                if float(row.get("completed") or 0) != positive_number(
                    row["num_requests"]
                ):
                    continue
                label, dataset = row["label"], row.get("dataset") or ""
                if args.include:
                    if label not in args.include:
                        continue
                    args.included.add(label)
                if label in args.exclude:
                    args.excluded.add(label)
                    continue
                parsed = dict(row)
                parsed["label"] = label
                parsed["max_concurrency"] = positive_int(row["max_concurrency"])
                parsed["batch_size"] = positive_int(
                    row.get("batch_size") or row["max_concurrency"]
                )
                parsed["batch_size_source"] = (
                    "batch_size" if row.get("batch_size") else "max_concurrency"
                )
                parsed["mean_tpot_s"] = positive_number(row["mean_tpot_s"])
                parsed["tps_tok_s_per_request"] = 1 / parsed["mean_tpot_s"]
                parsed["num_gpus"] = gpu_count(args, dataset, row["label"], parsed)
                parsed["throughput_tok_s"] = positive_number(
                    row["output_throughput_tok_s"]
                )
                parsed["throughput_tok_s_per_gpu"] = (
                    parsed["throughput_tok_s"] / parsed["num_gpus"]
                )
                for key in ("tpot_p99_s", "ttft_p50_s"):
                    parsed[key] = positive_number(row[key]) if row.get(key) else None
                parsed["dataset"] = dataset
                datasets[dataset][label].append(parsed)
            except (KeyError, ValueError) as exc:
                raise SystemExit(f"{args.csv_path}:{line_number}: {exc}") from exc
    for groups in datasets.values():
        for rows in groups.values():
            rows.sort(key=lambda row: row["batch_size"])
    if not datasets:
        hint = "; check --include/--exclude" if (args.include or args.exclude) else ""
        raise SystemExit(f"no complete rows found in {args.csv_path}{hint}")
    return datasets


def dataset_title(dataset, csv_path):
    if dataset:
        return DATASET_NAMES.get(dataset, dataset)
    return next(
        (DATASET_NAMES[p.name] for p in csv_path.parents if p.name in DATASET_NAMES), ""
    )


def add_shared_legend(fig, axes, args):
    if not args.legend_outside:
        return
    entries = {}
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        entries.update(zip(names, handles))
    if entries:
        fig.legend(
            entries.values(),
            entries.keys(),
            loc="center left",
            bbox_to_anchor=(1.005, 0.5),
            fontsize=9,
            handlelength=2.8,
        )


def save_figure(fig, output_dir, name):
    path = output_dir / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    print(f"saved {path}")
    plt.close(fig)


def style_concurrency_axis(ax, groups):
    """One log2 tick per measured load point, shared by the concurrency plots."""
    ticks = sorted({r["max_concurrency"] for rows in groups.values() for r in rows})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Concurrency")


def plot_throughput_per_gpu(args, datasets, labels):
    batches = sorted(
        {
            r["batch_size"]
            for groups in datasets.values()
            for rows in groups.values()
            for r in rows
        }
    )
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(7.5 * len(datasets), 6.5), squeeze=False
    )
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = groups.get(label, [])
            if not rows:
                continue
            style = curve_style(label)
            ax.plot(
                [r["tps_tok_s_per_request"] for r in rows],
                [r["throughput_tok_s_per_gpu"] for r in rows],
                label=DISPLAY_NAMES.get(label, label),
                **style,
            )
            if args.annotate_batches:
                for row in rows:
                    x, y = row["tps_tok_s_per_request"], row["throughput_tok_s_per_gpu"]
                    ax.annotate(
                        f"B={row['batch_size']}",
                        (x, y),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                        color=style["color"],
                    )
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_xlabel("TPS (token/s/request)")
        ax.set_ylabel("Throughput (token/s/GPU)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if not args.legend_outside:
            ax.legend(
                loc="upper right",
                frameon=True,
                facecolor="white",
                edgecolor="0.5",
                framealpha=1,
                fontsize=9,
                handlelength=2.8,
            )
    footer_inches = 0.65
    fig.set_size_inches(7.5 * len(datasets), 4.8 + footer_inches)
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, footer_inches / height, 1, 1))
    sources = {
        r["batch_size_source"]
        for groups in datasets.values()
        for rows in groups.values()
        for r in rows
    }
    batch_values = ", ".join(map(str, batches))
    batch_note = (
        f"B = {batch_values} (request concurrency cap)"
        if sources == {"max_concurrency"}
        else f"B = {batch_values} (batch_size when supplied, otherwise request concurrency cap)"
    )
    if any("tbo" in label.split("+") for label in labels):
        batch_note += "; TBO: two microbatches, each up to B/2"
    fig.text(0.5, 0.04, batch_note, ha="center", fontsize=8)
    fig.text(
        0.5,
        0.012,
        "TPS = 1 / mean TPOT; throughput normalized by all target + draft GPUs",
        ha="center",
        fontsize=8,
    )
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "throughput_per_gpu")
    fields = [
        "dataset",
        "label",
        "batch_size",
        "batch_size_source",
        "max_concurrency",
        "num_gpus",
        "mean_tpot_s",
        "tps_tok_s_per_request",
        "throughput_tok_s",
        "throughput_tok_s_per_gpu",
    ]
    with (args.output_dir / "throughput_points.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for groups in datasets.values():
            for rows in groups.values():
                writer.writerows(rows)


def plot_throughput(args, datasets, labels):
    """Total output throughput per load point, without GPU normalization."""
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False
    )
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = sorted(groups.get(label, []), key=lambda r: r["max_concurrency"])
            if rows:
                ax.plot(
                    [r["max_concurrency"] for r in rows],
                    [r["throughput_tok_s"] for r in rows],
                    label=DISPLAY_NAMES.get(label, label),
                    **curve_style(label),
                )
        style_concurrency_axis(ax, groups)
        ax.set_ylabel("Throughput (token/s)")
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        if ax.lines and not args.legend_outside:
            ax.legend(
                loc="upper left",
                frameon=True,
                facecolor="white",
                edgecolor="0.5",
                framealpha=1,
                fontsize=8,
                handlelength=2.8,
            )
    fig.tight_layout()
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "throughput")


def plot_latency(args, datasets, labels):
    for column, ylabel, name in (
        ("tpot_p99_s", "TPOT p99 (ms)", "tpot"),
        ("ttft_p50_s", "TTFT p50 (ms)", "ttft"),
    ):
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False
        )
        for ax, (dataset, groups) in zip(axes[0], datasets.items()):
            for label in labels:
                rows = sorted(
                    (r for r in groups.get(label, []) if r[column] is not None),
                    key=lambda r: r["max_concurrency"],
                )
                if rows:
                    ax.plot(
                        [r["max_concurrency"] for r in rows],
                        [r[column] * 1000 for r in rows],
                        label=DISPLAY_NAMES.get(label, label),
                        **curve_style(label),
                    )
            style_concurrency_axis(ax, groups)
            ax.set_ylabel(ylabel)
            ax.set_title(dataset_title(dataset, args.csv_path))
            ax.grid(True, alpha=0.3)
            if ax.lines and not args.legend_outside:
                ax.legend(
                    loc="upper right",
                    frameon=True,
                    facecolor="white",
                    edgecolor="0.5",
                    framealpha=1,
                    fontsize=8,
                    handlelength=2.8,
                )
        fig.tight_layout()
        add_shared_legend(fig, axes[0], args)
        save_figure(fig, args.output_dir, name)


def plot_accept_length(args, datasets, labels):
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False
    )
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = []
            values = []
            for row in sorted(
                groups.get(label, []), key=lambda r: r["max_concurrency"]
            ):
                value = row.get("mean_accept_length")
                if label == "AR":
                    value = 1
                if value not in (None, ""):
                    rows.append(row)
                    values.append(positive_number(value))
            if rows:
                ax.plot(
                    [r["max_concurrency"] for r in rows],
                    values,
                    label=DISPLAY_NAMES.get(label, label),
                    **curve_style(label),
                )
        style_concurrency_axis(ax, groups)
        ax.set_ylabel("Mean accept length (tokens / verify)")
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        if ax.lines and not args.legend_outside:
            ax.legend(loc="upper right", fontsize=8, handlelength=2.8)
    fig.tight_layout()
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "accept_length")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("results") / "summary.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="default: directory containing the CSV"
    )
    parser.add_argument(
        "--target-gpus",
        type=positive_int,
        default=2,
        help="fallback when saved GPU configuration is absent (default: 2)",
    )
    parser.add_argument(
        "--draft-gpus",
        type=positive_int,
        default=1,
        help="additional PSD GPUs for the fallback (default: 1)",
    )
    parser.add_argument(
        "--gpu-count",
        action="append",
        default=[],
        metavar="LABEL=N",
        help="override total GPU count for a method; repeatable",
    )
    parser.add_argument(
        "--legend-outside",
        action="store_true",
        help="one shared legend beside the panels, useful for all-method comparisons",
    )
    parser.add_argument(
        "--accept-length",
        action="store_true",
        help="also plot mean accept length (AR shown as one token per step)",
    )
    parser.add_argument(
        "--annotate-batches",
        action="store_true",
        help="also write B values beside individual points",
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="LABEL",
        help="draw only these methods; repeatable, comma-separated",
    )
    select.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="LABEL",
        help="drop a method from every figure and from throughput_points.csv; repeatable, comma-separated",
    )
    args = parser.parse_args(argv)
    args.csv_path = args.csv_path.resolve()
    args.output_dir = (args.output_dir or args.csv_path.parent).resolve()
    args.gpu_counts, args.fallbacks = {}, set()
    args.include, args.included = parse_labels(args.include), set()
    args.exclude, args.excluded = parse_labels(args.exclude), set()
    for override in args.gpu_count:
        try:
            label, value = override.rsplit("=", 1)
            if not label:
                raise ValueError("missing label")
            args.gpu_counts[label] = positive_int(value)
        except ValueError:
            parser.error(
                f"invalid --gpu-count {override!r}; expected LABEL=positive_integer"
            )
    datasets = load_groups(args)
    for label in sorted(args.exclude - args.excluded):
        print(
            f"{args.csv_path.name}: --exclude {label} matched no rows", file=sys.stderr
        )
    for label in sorted(args.include - args.included):
        print(
            f"{args.csv_path.name}: --include {label} matched no rows", file=sys.stderr
        )
    present = {label for groups in datasets.values() for label in groups}
    labels = [label for label in STYLES if label in present] + sorted(
        present - STYLES.keys()
    )
    for label in labels:
        style_for(label)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10}):
        plot_throughput(args, datasets, labels)
        plot_throughput_per_gpu(args, datasets, labels)
        plot_latency(args, datasets, labels)
        if args.accept_length:
            plot_accept_length(args, datasets, labels)


if __name__ == "__main__":
    main()
