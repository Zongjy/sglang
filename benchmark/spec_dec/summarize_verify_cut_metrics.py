#!/usr/bin/env python3
"""Summarize exported verify_cut_metrics.json files; standard library only.

Example:
  python benchmark/spec_dec/summarize_verify_cut_metrics.py RESULTS_ROOT

Each DP rank stays separate: exported AUC/ECE cannot be pooled by averaging.
Paired comparisons use raw/calibrated scores from the same run and rank.
Positions are 1-based draft positions, excluding the anchor/bonus token.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import sys


METRICS = ("roc_auc", "ece", "log_loss")
COUNTS = ("observed", "accepted", "rejected", "invalid_scores")


def metric_row(metadata, source, position, stats):
    row = dict(metadata, source=source, position=position)
    for key in (*COUNTS, *METRICS, "auc_quantization_error_bound"):
        row[key] = stats.get(key)
    n = stats["observed"]
    bins = stats.get("reliability", [])
    row["mean_prediction"] = (
        sum(b["count"] * b["mean_prediction"] for b in bins if b["count"]) / n
        if n and bins
        else None
    )
    row["acceptance_rate"] = stats["accepted"] / n if n else None
    return row


def load_rows(path):
    data = json.loads(path.read_text())
    ranks = data.get("per_dp_rank", [data])
    case = path.parent
    match = re.match(r"c(\d+)(?:_|$)", case.name)
    if not match:
        raise ValueError(f"{path}: expected a c<concurrency>_* case directory")
    rows = []
    for rank_id, rank in enumerate(ranks):
        if rank is None:
            continue
        metadata = {
            "run_dir": str(case),
            "dataset": case.parent.parent.name,
            "method": case.parent.name,
            "concurrency": int(match[1]),
            "config": case.name,
            "dp_rank": rank_id,
            "includes_warmup": data.get("includes_warmup"),
            "decode_steps": rank.get("decode_steps"),
            "auc_bins": rank.get("auc_bins"),
            "ece_bins": rank.get("ece_bins"),
            "log_loss_clip": rank.get("log_loss_clip"),
            "population": rank.get("population"),
        }
        for source, stats in rank["sources"].items():
            rows.append(metric_row(metadata, source, "all", stats["overall"]))
            for position, values in enumerate(stats.get("per_position", []), 1):
                rows.append(metric_row(metadata, source, position, values))
    return rows


def paired_rows(rows):
    groups = {}
    for row in rows:
        key = row["run_dir"], row["dp_rank"], row["position"]
        groups.setdefault(key, {})[row["source"]] = row
    paired = []
    for sources in groups.values():
        if not {"raw", "calibrated"} <= sources.keys():
            continue
        raw, calibrated = sources["raw"], sources["calibrated"]
        if any(raw[k] != calibrated[k] for k in COUNTS) or raw["invalid_scores"]:
            print(
                f"Skipping non-comparable pair: {raw['run_dir']}, "
                f"rank={raw['dp_rank']}, position={raw['position']}",
                file=sys.stderr,
            )
            continue
        row = {
            key: raw[key]
            for key in (
                "run_dir", "dataset", "method", "concurrency", "config", "dp_rank",
                "position", "observed", "accepted", "rejected", "includes_warmup",
                "auc_bins", "ece_bins", "log_loss_clip", "population",
            )
        }
        for key in (*METRICS, "mean_prediction", "auc_quantization_error_bound"):
            row[f"raw_{key}"] = raw[key]
            row[f"calibrated_{key}"] = calibrated[key]
            if key in METRICS:
                row[f"delta_{key}"] = (
                    calibrated[key] - raw[key]
                    if raw[key] is not None and calibrated[key] is not None
                    else None
                )
        row["acceptance_rate"] = raw["acceptance_rate"]
        paired.append(row)
    return paired


def write_csv(path, rows, fallback_columns):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else fallback_columns)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "-" if value is None else f"{value:.5f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Result root, metrics directory, or verify_cut_metrics.json")
    parser.add_argument("--output-dir", type=Path, help="Default: ROOT/verify_cut_metrics_report")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    paths = [root] if root.is_file() else sorted(set(root.rglob("verify_cut_metrics.json")) |
                                                {p for p in root.rglob("cut_metrics.json")
                                                 if not p.with_name("verify_cut_metrics.json").exists()})
    if not paths:
        parser.error(f"No verify_cut_metrics.json found under {root}")
    try:
        rows = [row for path in paths for row in load_rows(path)]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if not rows:
        parser.error("No metric sources found")
    rows.sort(key=lambda r: (
        r["dataset"], r["concurrency"], r["method"], r["run_dir"], r["dp_rank"],
        0 if r["position"] == "all" else r["position"], r["source"],
    ))
    overall = [r for r in rows if r["position"] == "all"]
    positions = [r for r in rows if r["position"] != "all"]
    paired = paired_rows(rows)
    out = args.output_dir or (root.parent if root.is_file() else root) / "verify_cut_metrics_report"
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, entries in (
        ("summary.csv", overall),
        ("positions.csv", positions),
        ("paired.csv", paired),
    ):
        write_csv(out / name, entries, ["run_dir", "dp_rank", "position"])
        print(f"{out / name}: {len(entries)} rows")
    print("\nSame-run raw -> calibrated (AUC higher is better; ECE/log-loss lower):")
    print(f"{'dataset':<12} {'C':>4} {'rank':>4} {'N':>8} "
          f"{'AUC':>20} {'ECE':>20} {'log-loss':>20}")
    for row in paired:
        if row["position"] != "all":
            continue
        values = [
            f"{fmt(row[f'raw_{key}'])} -> {fmt(row[f'calibrated_{key}'])}"
            for key in METRICS
        ]
        print(f"{row['dataset']:<12} {row['concurrency']:>4} "
              f"{row['dp_rank']:>4} {row['observed']:>8} "
              + " ".join(f"{value:>20}" for value in values))
    if not paired:
        print("No comparable raw/calibrated pairs; see summary.csv for individual sources.")
    invalid = sum(r["invalid_scores"] or 0 for r in overall)
    print(f"\nRead {len(paths)} files; invalid score observations across sources: {invalid}.")
    print("AUC is the exported histogram approximation; bounds are included in CSV.")
    print("Metrics cover observed conditional labels, not trimmed/unreached drafts.")
    print("Warmup inclusion is preserved; aggregate exports cannot remove warmup.")
    print("DP ranks/runs are not pooled; CSV deltas are calibrated minus raw.")


if __name__ == "__main__":
    main()
