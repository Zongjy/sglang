#!/usr/bin/env python3
"""Plot MB-4: (a) Online (R, K) search overhead scaling; (b) Cross-Batch PSD C=256 comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from plot_style import PALETTE, apply_paper_style, save_fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MB-4 search overhead and PSD comparison")
    parser.add_argument("--overhead-csv", type=Path, required=True)
    parser.add_argument("--psd-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    apply_paper_style()
    ov_rows = list(csv.DictReader(args.overhead_csv.open()))
    has_psd = args.psd_csv is not None and args.psd_csv.exists()
    psd_rows = list(csv.DictReader(args.psd_csv.open())) if has_psd else []

    if has_psd and psd_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), constrained_layout=True)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(3.6, 2.35), constrained_layout=True)
        ax2 = None

    # (a) Online search latency scaling
    bs = np.array([int(r["batch_size"]) for r in ov_rows])
    s1_ms = np.array([float(r["stage1_plan_cpu_ms"]) for r in ov_rows])
    vec_ms = np.array([float(r["select_rk_vec_ms"]) for r in ov_rows])
    naive_ms = np.array([float(r["select_rk_naive_ms"]) for r in ov_rows])

    ax1.plot(bs, naive_ms, marker="s", markersize=4, linestyle="--", color=PALETTE["onestage"], label="Naive Per-K Loop")
    ax1.plot(bs, vec_ms, marker="o", markersize=4, linestyle="-", color=PALETTE["v2"], label="Vectorized Swap-Gain (Ours)")
    ax1.plot(bs, s1_ms, marker="^", markersize=4, linestyle=":", color=PALETTE["dcut"], label="Stage-1 CPU Plan")
    ax1.set_yscale("log")
    ax1.set_ylim(0.032, 32.0)
    ax1.set_xticks(bs)
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Scheduling Time (ms, log)")
    ax1.set_title("(a) Online (R, K) Scheduler Overhead")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax1.annotate(
        f"{vec_ms[-1]:.2f} ms ({naive_ms[-1]/vec_ms[-1]:.1f}x faster)",
        xy=(bs[-1], vec_ms[-1]),
        xytext=(bs[-1] - 115, vec_ms[-1] * 0.42),
        fontsize=6.6,
        fontweight="bold",
        color="#2E7D32",
        arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=0.8),
    )

    # (b) Cross-Batch PSD comparison at C=256 (2x4090 + 1xA10)
    if ax2 is not None:
        methods = [
            ("AR", "AR", PALETTE["ar"]),
            ("PSD+VC+async", "PSD+VC+async", PALETTE["dcut"]),
            ("PSD+V3_Probe (GPU05)", "PSD+V3-Probe", PALETTE["v3"]),
            ("PSD+V2_Online (GPU05)", "PSD+V2-Online (Ours)", PALETTE["v2"]),
        ]
        present = [(m, lbl, col) for m, lbl, col in methods if any(r["method"] == m and int(r["concurrency"]) == 256 for r in psd_rows)]
        x = np.arange(2)
        w = 0.72 / max(1, len(present))
        offs = (np.arange(len(present)) - (len(present) - 1) / 2.0) * w
        for i, (m, lbl, col) in enumerate(present):
            vals = []
            for ds in ("gsm8k", "sharegpt"):
                hit = [r for r in psd_rows if r["method"] == m and r["dataset"] == ds and int(r["concurrency"]) == 256]
                vals.append(float(hit[0]["throughput_tok_s"]) if hit else 0.0)
            bars = ax2.bar(x + offs[i], vals, width=w * 0.9, label=lbl, color=col, edgecolor="black", linewidth=0.5)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax2.text(b.get_x() + b.get_width() / 2, v + 110, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0)
        ax2.set_xticks(x)
        ax2.set_xticklabels(["GSM8K (C=256)", "ShareGPT (C=256)"])
        ax2.set_ylabel("Throughput (tok/s)")
        ax2.set_ylim(0, 8000)
        ax2.set_title("(b) Cross-Batch PSD (2x4090 + A10)")
        ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.3, columnspacing=0.9)

    save_fig(fig, args.out_dir, "fig_mb4_overhead_and_psd")


if __name__ == "__main__":
    main()
