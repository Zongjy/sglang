#!/usr/bin/env python3
"""Plot the offline decode-phase breakdown (draft vs target) from breakdown.csv.

Produces, per draft method, a side-by-side figure matching the paper layout:
  (a) absolute latency — stacked bars per batch size, total labeled on top;
  (b) latency breakdown — 100% horizontal stacked bars with phase shares.

Usage: python plot_breakdown.py [path/to/breakdown.csv] [--busy]
  --busy plots the kernel busy-sum columns instead of the GPU envelope.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DRAFT_COLOR = "#6a51a3"   # purple, matches the paper's draft shade
TARGET_COLOR = "#e8c26a"  # sand, matches the paper's target shade
STYLES = {"draft": DRAFT_COLOR, "target": TARGET_COLOR}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default=Path(__file__).resolve().parent / "results" / "breakdown" / "breakdown.csv",
        type=Path,
    )
    parser.add_argument("--busy", action="store_true",
                        help="Use busy-sum columns (draft_busy_ms/target_busy_ms).")
    return parser.parse_args()


def load_rows(csv_path: Path) -> dict:
    by_draft = defaultdict(dict)  # draft -> bsz -> row
    for row in csv.DictReader(csv_path.open(newline="")):
        by_draft[row["draft"]][int(row["bsz"])] = row
    if not by_draft:
        raise SystemExit(f"no rows found in {csv_path}")
    return by_draft


def plot_one(draft: str, by_bsz: dict, out_path: Path, busy: bool) -> None:
    draft_key = "draft_busy_ms" if busy else "draft_ms"
    target_key = "target_busy_ms" if busy else "target_ms"
    sizes = sorted(by_bsz)
    draft_ms = [float(by_bsz[b][draft_key]) for b in sizes]
    target_ms = [float(by_bsz[b][target_key]) for b in sizes]
    totals = [d + t for d, t in zip(draft_ms, target_ms)]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.5, 5.0), dpi=300,
        gridspec_kw={"width_ratios": [1.9, 1.6]},
    )

    # (a) absolute latency, stacked bars
    x = range(len(sizes))
    ax_a.bar(x, draft_ms, color=DRAFT_COLOR, label="Draft", width=0.7)
    ax_a.bar(x, target_ms, bottom=draft_ms, color=TARGET_COLOR, label="Target", width=0.7)
    for xi, total in zip(x, totals):
        ax_a.annotate(f"{total:.1f}", (xi, total), textcoords="offset points",
                      xytext=(0, 3), ha="center", fontsize="small")
    ax_a.set_xticks(list(x))
    ax_a.set_xticklabels([str(b) for b in sizes])
    ax_a.set_xlabel("Batch Size")
    ax_a.set_ylabel("Latency (ms)")
    ax_a.set_ylim(0, max(totals) * 1.15)
    ax_a.grid(True, axis="y", alpha=0.3)
    ax_a.legend()
    ax_a.set_title("(a) Absolute latency", y=-0.25, fontsize="medium")

    # (b) relative latency, 100% stacked horizontal bars
    y = range(len(sizes))
    draft_pct = [100.0 * d / t for d, t in zip(draft_ms, totals)]
    target_pct = [100.0 * t / tt for t, tt in zip(target_ms, totals)]
    ax_b.barh(y, draft_pct, color=DRAFT_COLOR, label="Draft", height=0.7)
    ax_b.barh(y, target_pct, left=draft_pct, color=TARGET_COLOR, label="Target", height=0.7)
    for yi, (dp, tp) in enumerate(zip(draft_pct, target_pct)):
        ax_b.text(dp / 2, yi, f"{dp:.0f}%", ha="center", va="center", color="white")
        ax_b.text(dp + tp / 2, yi, f"{tp:.0f}%", ha="center", va="center")
    ax_b.set_yticks(list(y))
    ax_b.set_yticklabels([str(b) for b in sizes])
    ax_b.set_ylabel("Batch Size")
    ax_b.set_xlabel("Latency Percentage (%)")
    ax_b.set_xlim(0, 100)
    ax_b.invert_yaxis()
    ax_b.grid(True, axis="x", alpha=0.3)
    ax_b.legend(loc="upper right", bbox_to_anchor=(1.0, 1.12), ncols=2)
    ax_b.set_title("(b) Latency breakdown", y=-0.25, fontsize="medium")

    k = next(iter(by_bsz.values())).get("k")
    title = f"{draft} (k={k})" if k else draft
    fig.suptitle(f"Decode latency breakdown — {title}", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main() -> None:
    args = parse_args()
    by_draft = load_rows(args.csv)
    out_dir = args.csv.resolve().parent
    for draft, by_bsz in sorted(by_draft.items()):
        plot_one(draft, by_bsz, out_dir / f"breakdown_{draft}.pdf", args.busy)


if __name__ == "__main__":
    main()
