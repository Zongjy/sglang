#!/usr/bin/env python3
"""Plot per-request decode speed versus throughput per equivalent target GPU."""

import csv
import sys
from fnmatch import fnmatchcase

from method_labels import canonical_label
from plot_performance import (
    PLOT_RC,
    add_shared_legend,
    curve_style,
    dataset_axes,
    dataset_title,
    load_curves,
    plt,
    positive_number,
    prepare_plots,
    save_figure,
)


def method_weights(specs, labels):
    weights = {}
    for spec in specs:
        pattern, sep, raw = spec.rpartition("=")
        try:
            if not sep or not pattern.strip():
                raise ValueError
            weight = positive_number(raw)
        except ValueError:
            raise SystemExit(f"invalid --weight {spec!r}, expected METHOD=positive_number") from None
        matches = [label for label in labels if fnmatchcase(label, canonical_label(pattern.strip()))]
        if not matches:
            raise SystemExit(f"--weight {pattern!r} matched no selected method")
        for label in matches:
            if label in weights and weights[label] != weight:
                raise SystemExit(f"conflicting weights for {label}")
            weights[label] = weight
    return weights


def plot_throughput_per_gpu(args, datasets, labels):
    weights = method_weights(args.weight, labels)
    output_rows = []
    footer_inches = 0.36
    fig, axes = dataset_axes(
        datasets, panel_width=5.6, panel_height=4.2, footer_inches=footer_inches
    )
    for ax, (dataset, groups) in zip(axes, datasets.items()):
        for label in labels:
            for name, rows in load_curves(args, groups, label):
                points = []
                for row in rows:
                    gpus = row["num_gpus"]
                    if label in weights:
                        gpus = args.target_gpus * weights[label]
                    point = dict(row, equivalent_gpus=gpus,
                                 throughput_tok_s_per_gpu=row["throughput_tok_s"] / gpus)
                    output_rows.append(point)
                    if point["tps_tok_s_per_request"] is not None:
                        points.append(point)
                if len(points) < len(rows):
                    print(f"{dataset}/{name}: missing mean_tpot_s for {len(rows) - len(points)} "
                          "point(s), omitted from TPS plot", file=sys.stderr)
                if not points:
                    continue
                style = curve_style(label)
                ax.plot([p["tps_tok_s_per_request"] for p in points],
                        [p["throughput_tok_s_per_gpu"] for p in points],
                        label=name, **style)
                if args.annotate_batches:
                    for p in points:
                        ax.annotate(
                            f"B={p['batch_size']}",
                            (p["tps_tok_s_per_request"], p["throughput_tok_s_per_gpu"]),
                            xytext=(4, 4), textcoords="offset points", fontsize=7, color=style["color"],
                        )
        ax.set_title(dataset_title(dataset, args.csv_path))
        ax.set_xlabel("TPS (tokens/s/request)")
        ax.set_ylabel("Throughput (tokens/s/equivalent GPU)" if weights else "Throughput (tokens/s/GPU)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    drawn = any(ax.lines for ax in axes)
    if drawn:
        add_shared_legend(fig, axes, footer_inches=footer_inches)
        note = "TPS = 1 / mean TPOT."
        if args.windowed:
            window = "fixed-batch" if args.fixed_batch else "steady-concurrency"
            note = f"TPS = 1 / whole-run mean TPOT. Throughput uses the {window} window."
        fig.text(0.5, 0.12 / fig.get_figheight(), note, ha="center", fontsize=9)
        save_figure(fig, args.output_dir, "throughput_per_gpu")
    else:
        plt.close(fig)
    fields = ["dataset", "label", "batch_size", "batch_size_source", "max_concurrency",
              "request_rate_rps", "num_gpus", "equivalent_gpus", "mean_tpot_s",
              "tps_tok_s_per_request", "throughput_tok_s", "throughput_tok_s_per_gpu", "goodput_tok_s"]
    if args.mode is not None:
        fields.append(args.mode)
    with (args.output_dir / "throughput_points.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    return drawn


def main(argv=None):
    args, datasets, labels = prepare_plots(argv, frontier_only=True)
    with plt.rc_context(PLOT_RC):
        if not plot_throughput_per_gpu(args, datasets, labels):
            raise SystemExit("no points have mean_tpot_s for the TPS axis")


if __name__ == "__main__":
    main()
