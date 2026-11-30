#!/usr/bin/env python3
"""Plot the throughput/GPU frontier and metrics versus concurrency or request rate.

TPS = 1 / mean_tpot_s (decode speed, excluding TTFT and client queueing).
Throughput/GPU counts every participating GPU, including a remote PSD drafter.
Total throughput (throughput.pdf) is output token/s for the recorded measurement window.
Each method's curve connects measured batch/concurrency points without fitting.
Colors and markers identify methods; all batch sizes use the same method marker.
TBO methods use dashed lines. All other methods use solid lines.
Verify-cut variants reuse their drafter color. Draft-cut variants use separate colors.
--include draws only the listed methods, --exclude drops the listed ones; both accept
repeats and comma-separated lists, and both filter throughput_points.csv.
In fixed-batch results, B is the total decode cohort size across both TBO lanes.
In serving results, B is the request concurrency cap.
--goodput also draws SLO-compliant output token/s from goodput_tok_s.
--x-axis auto uses request rate for trace workloads or a rate sweep at fixed
concurrency; ordinary throughput sweeps retain their concurrency axis.
"""

import argparse
import csv
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path

from method_labels import VERIFY_CUT_POLICIES, canonical_label, legend_label

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NATIVE_COLOR = "#2a78d6"
TBO_COLOR = "#eb6834"
DRAFT_CUT_COLOR = "#7046a1"
TBO_DRAFT_CUT_COLOR = "#00828a"
TBO_ASYNC_DRAFT_CUT_COLOR = "#c23a61"
AR_LABELS = ("AR", "AR-1gpu", "AR-2gpu", "ar-1gpu")
LEGEND_NAMES = {
    "AR": "AR",
    "dflash": "DFlash",
    "dflash+verify-cut": "DFlash+VC",
    "dflash+tbo": "DFlash+TBO",
    "dflash+verify-cut+draft-cut": "DFlash+DC+VC",
    "dflash+tbo+verify-cut": "DFlash+VC+TBO",
    "dflash+tbo+verify-cut+async_overlap": "DFlash+VC+TBO+Async",
    "dflash+tbo+verify-cut+draft-cut+async_overlap": "DFlash+DC+VC+TBO+Async",
    "dflash+tbo+verify-cut+draft-cut": "DFlash+DC+VC+TBO",
}

STYLES = {
    # AR baselines stay neutral so the method hues carry the comparison.
    "AR-2gpu": dict(color="#0b0b0b", marker="o"),
    "AR-1gpu": dict(
        color="#898781", marker="s", markerfacecolor="none"
    ),
    # Legacy labels, kept for older result directories.
    "AR": dict(color="gray", marker="x"),
    "ar-1gpu": dict(color="dimgray", marker="+"),
    "Standalone": dict(color="tab:blue", marker="o"),
    "Standalone+SBO-spectre": dict(
        color="tab:blue", marker="o", markerfacecolor="none"
    ),
    "EAGLE3": dict(color="tab:orange", marker="s"),
    "EAGLE3+SBO-spectre": dict(
        color="tab:orange", marker="s", markerfacecolor="none"
    ),
    "dflash": dict(color=NATIVE_COLOR, marker="^"),
    "dflash+verify-cut": dict(
        color=NATIVE_COLOR, marker="^", markerfacecolor="none"
    ),
    "dflash+tbo": dict(color="tab:green", marker="^"),
    "dspark": dict(color="tab:brown", marker="h"),
    "dspark+verify-cut": dict(
        color="tab:brown", marker="h", markerfacecolor="none"
    ),
    "dflash+tbo+verify-cut": dict(
        color=TBO_COLOR, marker="^", markerfacecolor="none"
    ),
    "dflash+tbo+verify-cut+async_overlap": dict(
        color=TBO_COLOR, marker="s"
    ),
    "dspark+tbo+verify-cut": dict(
        color="tab:brown", marker="v", markerfacecolor="none"
    ),
}
DATASET_NAMES = {
    "sharegpt": "ShareGPT", "math500": "MATH-500",
    "swebench": "SWEbench-Lite", "livecodebench": "LiveCodeBench", "arena": "Arena-Hard",
    "humaneval": "HumanEval", "mbpp": "MBPP", "gsm8k": "GSM8K",
    "alpaca": "Alpaca", "cnn": "CNN/DailyMail",
    "adaserve": "AdaServe mixed workload",
}


def display_name(label):
    return LEGEND_NAMES.get(canonical_label(label)) or legend_label(label)


def cut_variant(label):
    variants = {policy: policy for policy in VERIFY_CUT_POLICIES}
    variants.update({policy + "-online": policy for policy in VERIFY_CUT_POLICIES
                     if policy != "verify-cut-feedback"})
    return next((variants[part] for part in label.split("+") if part in variants), None)


def parse_labels(items):
    """Split --include/--exclude values; accepts repeats and comma-separated lists."""
    return {
        canonical_label(label.strip()) for item in items for label in item.split(",") if label.strip()
    }


def style_for(label):
    label = canonical_label(label)
    if label in STYLES:
        return STYLES[label]
    parts = label.split("+")
    if "draft-cut" in parts:
        base = "+".join(p for p in parts if p not in ("draft-cut", "eager", "graph"))
        async_on = "async_overlap" in parts
        color = DRAFT_CUT_COLOR
        if "tbo" in parts:
            color = TBO_ASYNC_DRAFT_CUT_COLOR if async_on else TBO_DRAFT_CUT_COLOR
        return dict(style_for(base), color=color, marker="D" if "eager" not in parts else "v")
    if parts[-1] == "async_overlap":
        return dict(style_for("+".join(parts[:-1])), marker="s")
    if label in ("pre_draft", "pre_draft+verify-cut"):
        return dict(STYLES["dflash+verify-cut" if label.endswith("+verify-cut") else "dflash"], marker="*")
    if label.endswith("-online"):
        return dict(style_for(label.removesuffix("-online")), marker="P")
    policy = cut_variant(label)
    if policy in ("verify-cut-adaserve", "verify-cut-greedy", "verify-cut-feedback", "verify-cut-goodput"):
        base = label.replace(policy, "verify-cut")
        color, marker = {"verify-cut-adaserve": ("tab:orange", "X"),
                         "verify-cut-greedy": ("tab:purple", "D"),
                         "verify-cut-feedback": ("tab:brown", "*"),
                         "verify-cut-goodput": ("tab:cyan", "v")}[policy]
        return dict(style_for(base), color=color, marker=marker, markerfacecolor="none")
    parts = label.split("+")
    budget = next(
        (int(p[4:]) for p in parts if p.startswith("tree") and p[4:].isdigit()),
        None,
    )
    if parts[0] in ("dflash", "dspark") and (budget or parts[1:] == ["tbo"]):
        style = dict(STYLES[parts[0]])
        cut, parallel = "verify-cut" in parts, "tbo" in parts
        if parts[0] == "dflash" and parallel:
            style["color"] = TBO_COLOR
        style["marker"] = {8: "o", 16: "s", 32: "D"}.get(budget, "v")
        if cut:
            style["markerfacecolor"] = "none"
        return style
    raise SystemExit(f"unknown plot label: {label}")


def curve_style(label):
    """Plot kwargs for one method curve."""
    style = style_for(label)
    linestyle = "--" if "tbo" in canonical_label(label).split("+") else "-"
    return dict(style, linestyle=linestyle, linewidth=1.8, markersize=6, markeredgewidth=1, zorder=2)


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


def nonnegative_number(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"expected a nonnegative finite number, got {value!r}")
    return number


def gpu_count(args, dataset, label, row):
    """Prefer explicit counts, then the saved launch/config, then CLI defaults."""
    if canonical_label(label) in args.gpu_counts:
        return args.gpu_counts[canonical_label(label)]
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
                label, dataset = canonical_label(row["label"]), row.get("dataset") or ""
                if (args.verify_cut_policy != "all"
                        and cut_variant(label) not in (None, args.verify_cut_policy)):
                    continue
                if args.include:
                    if label not in args.include:
                        continue
                    args.included.add(label)
                if label in args.exclude:
                    args.excluded.add(label)
                    continue
                parsed = dict(row)
                parsed["label"] = label
                for mode in ("fixed_batch", "steady_concurrency"):
                    parsed[mode] = (row.get(mode) or "").lower() == "true"
                parsed["max_concurrency"] = positive_int(row["max_concurrency"])
                parsed["batch_size"] = positive_int(
                    row.get("batch_size") or row["max_concurrency"]
                )
                parsed["batch_size_source"] = (
                    "batch_size" if row.get("batch_size") else "max_concurrency"
                )
                if parsed["fixed_batch"] and not row.get("mean_tpot_s"):
                    parsed["mean_tpot_s"] = None
                else:
                    parsed["mean_tpot_s"] = positive_number(row["mean_tpot_s"])
                parsed["tps_tok_s_per_request"] = (
                    None if parsed["fixed_batch"] or parsed["steady_concurrency"]
                    else 1 / parsed["mean_tpot_s"]
                )
                parsed["num_gpus"] = gpu_count(args, dataset, row["label"], parsed)
                parsed["throughput_tok_s"] = positive_number(
                    row["output_throughput_tok_s"]
                )
                parsed["throughput_tok_s_per_gpu"] = (
                    parsed["throughput_tok_s"] / parsed["num_gpus"]
                )
                parsed["request_rate_rps"] = (
                    positive_number(row["request_rate_rps"])
                    if row.get("request_rate_rps") not in (None, "", "inf", "Infinity") else None
                )
                parsed["goodput_tok_s"] = (
                    nonnegative_number(row["goodput_tok_s"])
                    if row.get("goodput_tok_s") not in (None, "") else None
                )
                for key in ("tpot_p90_s", "tpot_p99_s", "ttft_p50_s"):
                    parsed[key] = positive_number(row[key]) if row.get(key) else None
                for key in ("tbt_p90_s", "tbt_p99_s"):
                    parsed[key] = nonnegative_number(row[key]) if row.get(key) not in (None, "") else None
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


def add_shared_legend(fig, axes, *, footer_inches=0.0):
    entries = {}
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        entries.update(zip(names, handles))

    order = {name: index for index, name in enumerate(LEGEND_NAMES.values())}
    names = sorted(entries, key=lambda name: order.get(name.partition(" (")[0], len(order)))
    options = dict(fontsize=15, handlelength=2.8, labelspacing=0.65)
    legend_inches = 0.0
    if names and len(axes) == 4:
        renderer = fig.canvas.get_renderer()
        bottom_options = dict(options, handlelength=2.25, columnspacing=1.05, borderaxespad=0)
        max_columns = min(4, len(names))
        if len(names) == max_columns + 1:
            max_columns -= 1
        for columns in range(max_columns, 0, -1):
            # Matplotlib fills downward, so pass each column consecutively
            # to make the displayed legend read left to right.
            ordered = [name for column in range(columns) for name in names[column::columns]]
            legend = fig.legend(
                [entries[name] for name in ordered], ordered,
                loc="lower center", bbox_to_anchor=(0.5, 0), ncols=columns,
                **bottom_options,
            )
            extent = legend.get_window_extent(renderer)
            if extent.width <= fig.bbox.width or columns == 1:
                break
            legend.remove()
        padding_inches = options["fontsize"] / 144
        legend_inches = extent.height / fig.dpi + 2 * padding_inches
        height = fig.get_figheight() + legend_inches
        fig.set_size_inches(fig.get_figwidth(), height)
        legend.set_bbox_to_anchor((0.5, (footer_inches + padding_inches) / height))

    fig.tight_layout(rect=(0, (footer_inches + legend_inches) / fig.get_figheight(), 1, 1))
    if not names or len(axes) == 4:
        return

    handles = [entries[name] for name in names]
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        if ax.get_visible():
            continue
        legend = ax.legend(handles, names, loc="center", **options)
        panel = ax.get_window_extent(renderer)
        extent = legend.get_window_extent(renderer)
        if extent.width <= panel.width and extent.height <= panel.height:
            ax.set_visible(True)
            ax.set_axis_off()
            return
        legend.remove()

    # A sidebar leaves every dataset panel readable when there is no room
    # inside the grid, and save_figure includes the sidebar in the output.
    sidebar = dict(loc="center left", bbox_to_anchor=(1.005, 0.5))
    legend = fig.legend(handles, names, **sidebar, **options)
    height = legend.get_window_extent(renderer).height
    columns = min(len(names), math.ceil(height / fig.bbox.height))
    if columns > 1:
        legend.remove()
        fig.legend(handles, names, ncols=columns, **sidebar, **options)


def save_figure(fig, output_dir, name):
    path = output_dir / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")
    plt.close(fig)


def style_concurrency_axis(ax, groups, *, fixed_batch=False):
    """One tick per measured load point, shared by the concurrency plots."""
    ticks = sorted({r["max_concurrency"] for rows in groups.values() for r in rows})
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Batch size" if fixed_batch else "Concurrency")


def load_axis(args, groups):
    """Choose one load coordinate per dataset, after method filtering."""
    axis = args.x_axis
    rows = [row for values in groups.values() for row in values]
    if axis == "auto":
        rates_by_concurrency = defaultdict(set)
        for row in rows:
            rates_by_concurrency[row["max_concurrency"]].add(row["request_rate_rps"])
        axis = (
            "request-rate"
            if any(row.get("arrival_process") == "trace" for row in rows)
            or any(len(rates) > 1 for rates in rates_by_concurrency.values())
            else "concurrency"
        )
    if axis == "request-rate":
        if any(row["request_rate_rps"] is None for row in rows):
            raise SystemExit("request-rate axis requires request_rate_rps for every selected row")
        return "request_rate_rps"
    return "max_concurrency"


def load_curves(args, groups, label):
    """Keep separate concurrency caps when drawing a request-rate sweep."""
    rows = groups.get(label, [])
    if not rows:
        return []
    column = load_axis(args, groups)
    name = display_name(label)
    if column == "request_rate_rps":
        secondary, prefix = "max_concurrency", "C"
        split = len({row[secondary] for row in rows}) > 1
    else:
        secondary, prefix = "request_rate_rps", "RPS"
        rates = defaultdict(set)
        for row in rows:
            rates[row[column]].add(row[secondary])
        split = any(len(values) > 1 for values in rates.values())
    curves = defaultdict(list)
    for row in rows:
        curves[row[secondary] if split else None].append(row)
    return [(f"{name} ({prefix}={value:g})" if split else name,
             sorted(values, key=lambda row: row[column]))
            for value, values in sorted(curves.items())]


def style_load_axis(ax, args, groups):
    column = load_axis(args, groups)
    if column == "max_concurrency":
        style_concurrency_axis(ax, groups, fixed_batch=args.fixed_batch)
    else:
        ticks = sorted({row[column] for rows in groups.values() for row in rows})
        ax.set_xticks(ticks, [f"{value:g}" for value in ticks])
        ax.set_xlabel("Request rate (requests/s)")


GRID_COLUMNS = 3


def dataset_axes(datasets, *, panel_width, panel_height, footer_inches=0.0):
    """Use a square grid for four datasets and rows of up to three otherwise."""
    ncols = 2 if len(datasets) == 4 else min(GRID_COLUMNS, len(datasets))
    nrows = math.ceil(len(datasets) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_width * ncols, panel_height * nrows + footer_inches),
        squeeze=False,
    )
    axes = list(axes.flat)
    for ax in axes[len(datasets):]:
        ax.set_visible(False)
    return fig, axes


def plot_throughput_per_gpu(args, datasets, labels):
    batches = sorted(
        {
            r["batch_size"]
            for groups in datasets.values()
            for rows in groups.values()
            for r in rows
        }
    )
    footer_inches = 0.65
    x_column = "batch_size" if args.windowed else "tps_tok_s_per_request"
    fig, axes = dataset_axes(
        datasets, panel_width=5.6, panel_height=4.2, footer_inches=footer_inches
    )
    for ax, (dataset, groups) in zip(axes, datasets.items()):
        for label in labels:
            rows = groups.get(label, [])
            if not rows:
                continue
            style = curve_style(label)
            ax.plot(
                [r[x_column] for r in rows],
                [r["throughput_tok_s_per_gpu"] for r in rows],
                label=display_name(label),
                **style,
            )
            if args.annotate_batches and not args.windowed:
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
        if args.windowed:
            style_concurrency_axis(ax, groups, fixed_batch=args.fixed_batch)
            ax.set_ylabel(f"{args.throughput_name} (token/s/GPU)")
        else:
            ax.set_xlabel("TPS (token/s/request)")
            ax.set_ylabel("Throughput (token/s/GPU)")
            ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    base_height = fig.get_figheight()
    add_shared_legend(fig, axes, footer_inches=footer_inches)
    footer_scale = base_height / fig.get_figheight()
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
    if args.fixed_batch:
        batch_note = f"B = {batch_values} (total requests per batch)"
    if any("tbo" in label.split("+") for label in labels):
        batch_note += "; TBO: two microbatches, each up to B/2"
    fig.text(0.5, 0.04 * footer_scale, batch_note, ha="center", fontsize=8)
    fig.text(
        0.5,
        0.012 * footer_scale,
        ("Throughput normalized by all target + draft GPUs" if args.windowed else
         "TPS = 1 / mean TPOT; throughput normalized by all target + draft GPUs"),
        ha="center",
        fontsize=8,
    )
    save_figure(fig, args.output_dir, "throughput_per_gpu")
    fields = [
        "dataset",
        "label",
        "batch_size",
        "batch_size_source",
        "max_concurrency",
        "request_rate_rps",
        "num_gpus",
        "mean_tpot_s",
        "tps_tok_s_per_request",
        "throughput_tok_s",
        "throughput_tok_s_per_gpu",
        "goodput_tok_s",
    ]
    if args.mode is not None:
        fields.append(args.mode)
    with (args.output_dir / "throughput_points.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for groups in datasets.values():
            for rows in groups.values():
                writer.writerows(rows)


def plot_load_metric(args, datasets, labels, column, ylabel, name, *, scale=1,
                     zero_origin=True):
    """Draw one saved metric using the common load axis, styles and filters."""
    fig, axes = dataset_axes(datasets, panel_width=5.6, panel_height=4.2)
    for ax, (dataset, groups) in zip(axes, datasets.items()):
        x_column = load_axis(args, groups)
        for label in labels:
            for curve_name, curve in load_curves(args, groups, label):
                rows = [row for row in curve if row.get(column) is not None]
                if not rows:
                    continue
                ax.plot(
                    [r[x_column] for r in rows],
                    [r[column] * scale for r in rows],
                    label=curve_name,
                    **curve_style(label),
                )
        style_load_axis(ax, args, groups)
        ax.set_ylabel(ylabel)
        ax.set_title(dataset_title(dataset, args.csv_path))
        if zero_origin:
            ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    add_shared_legend(fig, axes)
    save_figure(fig, args.output_dir, name)


def plot_throughput(args, datasets, labels):
    """Total output throughput per load point, without GPU normalization."""
    plot_load_metric(args, datasets, labels, "throughput_tok_s",
                     f"{args.throughput_name} (token/s)", "throughput")


def plot_goodput(args, datasets, labels):
    """Use measured goodput; missing SLO metrics are not zero-goodput points."""
    measured = {}
    for dataset, groups in datasets.items():
        selected = {label: [row for row in rows if row["goodput_tok_s"] is not None]
                    for label, rows in groups.items()}
        selected = {label: rows for label, rows in selected.items() if rows}
        if selected:
            measured[dataset] = selected
    plot_load_metric(args, measured, labels, "goodput_tok_s",
                     "Goodput (token/s)", "goodput")


def plot_latency(args, datasets, labels):
    scope = "Whole-run " if args.windowed else ""
    for column, ylabel, name in (
        ("tpot_p99_s", "TPOT p99 (ms)", "tpot"),
        ("tpot_p90_s", "TPOT p90 (ms)", "tpot_p90"),
        ("ttft_p50_s", "TTFT p50 (ms)", "ttft"),
    ):
        plot_load_metric(args, datasets, labels, column, scope + ylabel, name,
                         scale=1000, zero_origin=False)
    for column, ylabel, name in (
        ("tbt_p90_s", "Pooled token TBT p90 (ms)", "tbt_p90"),
        ("tbt_p99_s", "Pooled token TBT p99 (ms)", "tbt_p99"),
    ):
        if any(row.get(column) is not None for groups in datasets.values()
               for rows in groups.values() for row in rows):
            plot_load_metric(args, datasets, labels, column, scope + ylabel, name,
                             scale=1000, zero_origin=False)


def plot_accept_length(args, datasets, labels):
    fig, axes = dataset_axes(datasets, panel_width=5.6, panel_height=4.2)
    for ax, (dataset, groups) in zip(axes, datasets.items()):
        x_column = load_axis(args, groups)
        for label in labels:
            for curve_name, curve in load_curves(args, groups, label):
                rows, values = [], []
                for row in curve:
                    value = 1 if label in AR_LABELS else row.get("mean_accept_length")
                    if value not in (None, ""):
                        rows.append(row)
                        values.append(positive_number(value))
                if not rows:
                    continue
                ax.plot(
                    [r[x_column] for r in rows],
                    values,
                    label=curve_name,
                    **curve_style(label),
                )
        style_load_axis(ax, args, groups)
        ylabel = "Mean accept length (tokens / verify)"
        ax.set_ylabel("Whole-run " + ylabel.lower() if args.windowed else ylabel)
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    add_shared_legend(fig, axes)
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
        "--goodput", action="store_true",
        help="also plot measured goodput_tok_s; requires SLO-labelled results",
    )
    parser.add_argument("--verify-cut-policy",
                        choices=(*VERIFY_CUT_POLICIES, "all"),
                        default="all",
                        help="Choose verify cut curves; including AR and unpruned baselines")
    parser.add_argument(
        "--x-axis", choices=("auto", "concurrency", "request-rate"), default="auto",
        help="load-plot x axis; auto detects trace/rate sweeps (default: auto)",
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
            args.gpu_counts[canonical_label(label)] = positive_int(value)
        except ValueError:
            parser.error(
                f"invalid --gpu-count {override!r}; expected LABEL=positive_integer"
            )
    datasets = load_groups(args)
    measurement_modes = {
        tuple(mode for mode in ("fixed_batch", "steady_concurrency") if row[mode])
        for groups in datasets.values() for rows in groups.values() for row in rows
    }
    if len(measurement_modes) != 1 or len(next(iter(measurement_modes))) > 1:
        parser.error("Plot results with one measurement mode at a time")
    args.mode = next(iter(measurement_modes.pop()), None)
    args.windowed = args.mode is not None
    args.fixed_batch = args.mode == "fixed_batch"
    args.throughput_name = {
        None: "Throughput",
        "fixed_batch": "Decode throughput",
        "steady_concurrency": "Steady serving throughput",
    }[args.mode]
    for groups in datasets.values():
        load_axis(args, groups)
    if args.goodput and not any(
        row["goodput_tok_s"] is not None
        for groups in datasets.values() for rows in groups.values() for row in rows
    ):
        parser.error("--goodput requires nonempty goodput_tok_s values; use the mixed-SLO summary.csv")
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
        if args.goodput:
            plot_goodput(args, datasets, labels)
        if args.accept_length:
            plot_accept_length(args, datasets, labels)


if __name__ == "__main__":
    main()
