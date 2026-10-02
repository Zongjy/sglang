#!/usr/bin/env python3
"""Plot the throughput/GPU frontier, plus throughput, TPOT p99 and TTFT p50 vs concurrency.

TPS = 1 / mean_tpot_s (decode speed, excluding TTFT and client queueing).
Throughput/GPU counts every participating GPU, including a remote PSD drafter.
Total throughput (throughput.pdf) is output token/s for the whole run, unnormalized.
Each method's curve connects measured batch/concurrency points without fitting.
Colors and markers identify methods; all batch sizes use the same method marker.
DFlash/PSD TBO auto variants share the base style, with dashed lines and hollow markers.
SBO-suffix is the method under evaluation, so it is drawn heavier than the baselines.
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
    "Standalone+SBO-spectre": dict(color="tab:blue", linestyle="--", marker="o", markerfacecolor="none"),
    "EAGLE3": dict(color="tab:orange", linestyle="-", marker="s"),
    "EAGLE3+SBO-spectre": dict(color="tab:orange", linestyle="--", marker="s", markerfacecolor="none"),
    "DFlash": dict(color="tab:green", linestyle="-", marker="^"),
    "DFlash+Cut-auto": dict(color="tab:green", linestyle="--", marker="^", markerfacecolor="none"),
    "DFlash+TBO-minedraft": dict(color="tab:purple", linestyle="-", marker="v"),
    "DFlash+TBO-minedraft+Cut-auto": dict(color="tab:purple", linestyle="--", marker="v", markerfacecolor="none"),
    "DFlash+SBO-suffix+Cut-fixed": dict(color="tab:cyan", linestyle="-", marker="<"),
    "DFlash+SBO-suffix+Cut-auto": dict(color="tab:cyan", linestyle="--", marker="<", markerfacecolor="none"),
    "DFlash+SBO-spectre+Cut-auto": dict(color="tab:red", linestyle="--", marker="P"),
    "DFlash+SBO-spectre": dict(color="tab:red", linestyle="-", marker="D"),
}
HERO_PREFIX = "DFlash+SBO-suffix"
DCUT_MARKERS = ("X", "h", "*", "p", "8", "+", "H", "d")
DISPLAY_NAMES = {label: label.replace("+", " + ") for label in STYLES}
LEGACY_LABELS = {
    "ar": "AR", "standalone": "Standalone", "eagle3": "EAGLE3", "dflash": "DFlash",
    "dflash_dcut_auto": "DFlash+Cut-auto",
    "psd_tbo": "DFlash+TBO-minedraft",
    "psd_tbo_dcut_auto": "DFlash+TBO-minedraft+Cut-auto",
    "psd_sbo": "DFlash+SBO-suffix+Cut-fixed",
    "psd_sbo_dcut_auto": "DFlash+SBO-suffix+Cut-auto",
    "sbo_suffix": "DFlash+SBO-suffix+Cut-auto",
    "spectre": "DFlash+SBO-spectre",
    "spectre-cut_auto": "DFlash+SBO-spectre+Cut-auto",
    "spectre-standalone": "Standalone+SBO-spectre",
    "spectre-eagle3": "EAGLE3+SBO-spectre",
    "sbo_spectre": "DFlash+SBO-spectre",
    "sbo_spectre-cut_auto": "DFlash+SBO-spectre+Cut-auto",
    "sbo_spectre-standalone": "Standalone+SBO-spectre",
    "sbo_spectre-eagle3": "EAGLE3+SBO-spectre",
    "DFlash+PSD-TBO": "DFlash+TBO-minedraft",
    "DFlash+PSD-TBO+Cut-auto": "DFlash+TBO-minedraft+Cut-auto",
    "DFlash+PSD-SBO+Cut-fixed": "DFlash+SBO-suffix+Cut-fixed",
    "DFlash+PSD-SBO+Cut-auto": "DFlash+SBO-suffix+Cut-auto",
    "DFlash+SBO_SUFFIX+Cut-fixed": "DFlash+SBO-suffix+Cut-fixed",
    "DFlash+SBO_SUFFIX+Cut-auto": "DFlash+SBO-suffix+Cut-auto",
    "DFlash+SPECTRE": "DFlash+SBO-spectre",
    "DFlash+SPECTRE+Cut-auto": "DFlash+SBO-spectre+Cut-auto",
    "DFlash+SBO_SPECTRE": "DFlash+SBO-spectre",
    "DFlash+SBO_SPECTRE+Cut-auto": "DFlash+SBO-spectre+Cut-auto",
    "Standalone+SPECTRE": "Standalone+SBO-spectre",
    "Standalone+SBO_SPECTRE": "Standalone+SBO-spectre",
    "EAGLE3+SPECTRE": "EAGLE3+SBO-spectre",
    "EAGLE3+SBO_SPECTRE": "EAGLE3+SBO-spectre",
}
DATASET_NAMES = {"sharegpt": "ShareGPT", "math500": "MATH-500"}


def canonical_label(label):
    """Read old results using current names without rewriting their files."""
    label = label.replace("psd_one_batch", "psd_sbo", 1)
    if "_draftreq" in label:
        base, ratio = label.rsplit("_draftreq", 1)
        return canonical_label(base) + "+Draft-requests-r" + ratio
    if label in LEGACY_LABELS:
        return LEGACY_LABELS[label]
    for old, new in (
        ("dflash_dcut_r", "DFlash+Cut-fixed-r"),
        ("psd_tbo_dcut_r", "DFlash+TBO-minedraft+Cut-fixed-r"),
        ("psd_sbo_dcut_r", "DFlash+SBO-suffix+Cut-fixed-r"),
    ):
        if label.startswith(old):
            ratio = label[len(old):]
            if old == "psd_sbo_dcut_r" and float(ratio) == 1:
                return "DFlash+SBO-suffix+Cut-fixed"
            return new + ratio
    return label


def parse_excludes(items):
    """Canonicalize --exclude values; accepts repeats and comma-separated lists."""
    return {canonical_label(label.strip()) for item in items for label in item.split(",") if label.strip()}


def style_for(label, dcut_index):
    if label in STYLES:
        return STYLES[label]
    if label in dcut_index:
        i = dcut_index[label]
        marker = DCUT_MARKERS[i] if i < len(DCUT_MARKERS) else f"${i + 1}$"
        return dict(color=f"C{i % 10}", linestyle="-", marker=marker)
    raise SystemExit(f"unknown plot label: {label}")


def curve_style(label, dcut_index):
    """Plot kwargs for one curve; the method under evaluation is drawn heavier."""
    style = style_for(label, dcut_index)
    if label.startswith(HERO_PREFIX):
        return dict(style, linewidth=3, markersize=7, markeredgewidth=1, zorder=3)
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
    canonical = canonical_label(label)
    if canonical in args.gpu_counts:
        return args.gpu_counts[canonical]
    if row.get("num_gpus"):
        return positive_int(row["num_gpus"])
    root = args.csv_path.parent
    if dataset and (root / dataset).is_dir():
        root /= dataset
    method_dirs = [root / label, *sorted(root.glob(f"*/{label}"))]
    remote_draft = (
        "TBO-minedraft" in canonical
        or "SBO-suffix" in canonical
        or "SBO-spectre" in canonical
    )
    for method_dir in method_dirs:
        commands = sorted(method_dir.glob(f"c{row['max_concurrency']}_*/command.sh"))
        if not commands:
            continue
        config_path = method_dir.parent / "config.json"
        if remote_draft and config_path.is_file():
            config = json.loads(config_path.read_text())
            return positive_int(config["tp_size"]) + len(config["draft_gpus"].split(","))
        command = shlex.split(commands[0].read_text())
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
        print(f"{dataset or args.csv_path.parent.name}/{label}: no saved GPU count; using {count} GPUs (CLI defaults)", file=sys.stderr)
        args.fallbacks.add(key)
    return count


def load_groups(args):
    datasets = defaultdict(lambda: defaultdict(list))
    with args.csv_path.open(newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), 2):
            if not row.get("label"):
                continue
            try:
                if float(row.get("completed") or 0) != positive_number(row["num_requests"]):
                    continue
                label, dataset = canonical_label(row["label"]), row.get("dataset") or ""
                if label in args.exclude:
                    args.excluded.add(label)
                    continue
                parsed = dict(row)
                parsed["label"] = label
                parsed["max_concurrency"] = positive_int(row["max_concurrency"])
                parsed["batch_size"] = positive_int(row.get("batch_size") or row["max_concurrency"])
                parsed["batch_size_source"] = "batch_size" if row.get("batch_size") else "max_concurrency"
                parsed["mean_tpot_s"] = positive_number(row["mean_tpot_s"])
                parsed["tps_tok_s_per_request"] = 1 / parsed["mean_tpot_s"]
                parsed["num_gpus"] = gpu_count(args, dataset, row["label"], parsed)
                parsed["throughput_tok_s"] = positive_number(row["output_throughput_tok_s"])
                parsed["throughput_tok_s_per_gpu"] = parsed["throughput_tok_s"] / parsed["num_gpus"]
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
        raise SystemExit(f"no complete rows found in {args.csv_path}")
    return datasets


def dataset_title(dataset, csv_path):
    if dataset:
        return DATASET_NAMES.get(dataset, dataset)
    return next((DATASET_NAMES[p.name] for p in csv_path.parents if p.name in DATASET_NAMES), "")


def add_shared_legend(fig, axes, args):
    if not args.legend_outside:
        return
    entries = {}
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        entries.update(zip(names, handles))
    if entries:
        fig.legend(entries.values(), entries.keys(), loc="center left",
                   bbox_to_anchor=(1.005, .5), fontsize=9, handlelength=2.8)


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


def plot_throughput_per_gpu(args, datasets, labels, dcut_index):
    batches = sorted({r["batch_size"] for groups in datasets.values() for rows in groups.values() for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.5 * len(datasets), 6.5), squeeze=False)
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = groups.get(label, [])
            if not rows:
                continue
            style = curve_style(label, dcut_index)
            ax.plot([r["tps_tok_s_per_request"] for r in rows], [r["throughput_tok_s_per_gpu"] for r in rows], label=DISPLAY_NAMES.get(label, label), **style)
            if args.annotate_batches:
                for row in rows:
                    x, y = row["tps_tok_s_per_request"], row["throughput_tok_s_per_gpu"]
                    ax.annotate(f"B={row['batch_size']}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=style["color"])
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_xlabel("TPS (token/s/request)")
        ax.set_ylabel("Throughput (token/s/GPU)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        if not args.legend_outside:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.5", framealpha=1, fontsize=9, handlelength=2.8)
    footer_inches = .65
    fig.set_size_inches(7.5 * len(datasets), 4.8 + footer_inches)
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, footer_inches / height, 1, 1))
    sources = {r["batch_size_source"] for groups in datasets.values() for rows in groups.values() for r in rows}
    batch_values = ", ".join(map(str, batches))
    batch_note = f"B = {batch_values} (request concurrency cap)" if sources == {"max_concurrency"} else f"B = {batch_values} (batch_size when supplied, otherwise request concurrency cap)"
    if any("TBO-minedraft" in label for label in labels):
        batch_note += "; TBO-minedraft: two microbatches, each up to B/2"
    fig.text(.5, .04, batch_note, ha="center", fontsize=8)
    fig.text(.5, .012, "TPS = 1 / mean TPOT; throughput normalized by all target + draft GPUs", ha="center", fontsize=8)
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "throughput_per_gpu")
    fields = ["dataset", "label", "batch_size", "batch_size_source", "max_concurrency", "num_gpus", "mean_tpot_s", "tps_tok_s_per_request", "throughput_tok_s", "throughput_tok_s_per_gpu"]
    with (args.output_dir / "throughput_points.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for groups in datasets.values():
            for rows in groups.values():
                writer.writerows(rows)


def plot_throughput(args, datasets, labels, dcut_index):
    """Total output throughput per load point, without GPU normalization."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False)
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = sorted(groups.get(label, []), key=lambda r: r["max_concurrency"])
            if rows:
                ax.plot([r["max_concurrency"] for r in rows], [r["throughput_tok_s"] for r in rows], label=DISPLAY_NAMES.get(label, label), **curve_style(label, dcut_index))
        style_concurrency_axis(ax, groups)
        ax.set_ylabel("Throughput (token/s)")
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=.3)
        if ax.lines and not args.legend_outside:
            ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.5", framealpha=1, fontsize=8, handlelength=2.8)
    fig.tight_layout()
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "throughput")


def plot_latency(args, datasets, labels, dcut_index):
    for column, ylabel, name in (("tpot_p99_s", "TPOT p99 (ms)", "tpot"), ("ttft_p50_s", "TTFT p50 (ms)", "ttft")):
        fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False)
        for ax, (dataset, groups) in zip(axes[0], datasets.items()):
            for label in labels:
                rows = sorted((r for r in groups.get(label, []) if r[column] is not None), key=lambda r: r["max_concurrency"])
                if rows:
                    ax.plot([r["max_concurrency"] for r in rows], [r[column] * 1000 for r in rows], label=DISPLAY_NAMES.get(label, label), **curve_style(label, dcut_index))
            style_concurrency_axis(ax, groups)
            ax.set_ylabel(ylabel)
            ax.set_title(dataset_title(dataset, args.csv_path))
            ax.grid(True, alpha=.3)
            if ax.lines and not args.legend_outside:
                ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.5", framealpha=1, fontsize=8, handlelength=2.8)
        fig.tight_layout()
        add_shared_legend(fig, axes[0], args)
        save_figure(fig, args.output_dir, name)


def plot_accept_length(args, datasets, labels, dcut_index):
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False)
    for ax, (dataset, groups) in zip(axes[0], datasets.items()):
        for label in labels:
            rows = []
            values = []
            for row in sorted(groups.get(label, []), key=lambda r: r["max_concurrency"]):
                value = row.get("mean_accept_length")
                if label == "AR":
                    value = 1
                if value not in (None, ""):
                    rows.append(row)
                    values.append(positive_number(value))
            if rows:
                ax.plot([r["max_concurrency"] for r in rows], values,
                        label=DISPLAY_NAMES.get(label, label), **curve_style(label, dcut_index))
        style_concurrency_axis(ax, groups)
        ax.set_ylabel("Mean accept length (tokens / verify)")
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=.3)
        if ax.lines and not args.legend_outside:
            ax.legend(loc="upper right", fontsize=8, handlelength=2.8)
    fig.tight_layout()
    add_shared_legend(fig, axes[0], args)
    save_figure(fig, args.output_dir, "accept_length")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=Path(__file__).with_name("results") / "summary.csv")
    parser.add_argument("--output-dir", type=Path, help="default: directory containing the CSV")
    parser.add_argument("--target-gpus", type=positive_int, default=2, help="fallback when saved GPU configuration is absent (default: 2)")
    parser.add_argument("--draft-gpus", type=positive_int, default=1, help="additional PSD GPUs for the fallback (default: 1)")
    parser.add_argument("--gpu-count", action="append", default=[], metavar="LABEL=N", help="override total GPU count for a method; repeatable")
    parser.add_argument("--legend-outside", action="store_true", help="one shared legend beside the panels, useful for all-method comparisons")
    parser.add_argument("--accept-length", action="store_true", help="also plot mean accept length (AR shown as one token per step)")
    parser.add_argument("--annotate-batches", action="store_true", help="also write B values beside individual points")
    parser.add_argument("--exclude", action="append", default=[], metavar="LABEL", help="drop a method from every figure and from throughput_points.csv; repeatable, comma-separated, accepts legacy names")
    args = parser.parse_args(argv)
    args.csv_path = args.csv_path.resolve()
    args.output_dir = (args.output_dir or args.csv_path.parent).resolve()
    args.gpu_counts, args.fallbacks = {}, set()
    args.exclude, args.excluded = parse_excludes(args.exclude), set()
    for override in args.gpu_count:
        try:
            label, value = override.rsplit("=", 1)
            if not label:
                raise ValueError("missing label")
            args.gpu_counts[canonical_label(label)] = positive_int(value)
        except ValueError:
            parser.error(f"invalid --gpu-count {override!r}; expected LABEL=positive_integer")
    datasets = load_groups(args)
    for label in sorted(args.exclude - args.excluded):
        print(f"{args.csv_path.name}: --exclude {label} matched no rows", file=sys.stderr)
    present = {label for groups in datasets.values() for label in groups}
    labels = [label for label in STYLES if label in present] + sorted(present - STYLES.keys())
    dcut_index = {label: i for i, label in enumerate(label for label in labels if label not in STYLES and ("+Cut-fixed-r" in label or "+Draft-requests-r" in label))}
    for label in labels:
        style_for(label, dcut_index)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10}):
        plot_throughput(args, datasets, labels, dcut_index)
        plot_throughput_per_gpu(args, datasets, labels, dcut_index)
        plot_latency(args, datasets, labels, dcut_index)
        if args.accept_length:
            plot_accept_length(args, datasets, labels, dcut_index)


if __name__ == "__main__":
    main()
