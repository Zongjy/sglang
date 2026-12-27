#!/usr/bin/env python3
"""Plot MB-1 (Backbone vs LM-Head breakdown) and MB-2 (LM-Head GPU Wave plateau curve)."""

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
    parser = argparse.ArgumentParser(description="Plot MB-1 draft breakdown and MB-2 LM-Head wave curve")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    apply_paper_style()

    wave_csv = args.data_dir / "mb2_head_wave.csv"
    bd_csv = args.data_dir / "mb1_draft_breakdown.csv"

    wave_rows = list(csv.DictReader(wave_csv.open()))
    has_bd = bd_csv.exists()
    bd_rows = list(csv.DictReader(bd_csv.open())) if has_bd else []

    if has_bd and bd_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), constrained_layout=True)

        # (a) Backbone vs LM-Head+Conf stacked bar
        bs_vals = [int(r["batch_size"]) for r in bd_rows]
        bb = np.array([float(r["backbone_other_ms"]) for r in bd_rows])
        hd = np.array([float(r["head_fused_ms"]) for r in bd_rows])
        shares = [float(r["head_share_pct"]) for r in bd_rows]
        x = np.arange(len(bs_vals))

        ax1.bar(x, bb, width=0.58, label="Backbone + KV", color=PALETTE["backbone"], edgecolor="black", linewidth=0.5)
        ax1.bar(x, hd, width=0.58, bottom=bb, label="LM-Head + Conf (fused)", color=PALETTE["head"], edgecolor="black", linewidth=0.5, hatch="//")
        for xi, tot, sh in zip(x, bb + hd, shares):
            if tot > 8.0:
                ax1.text(xi, tot + max(bb + hd) * 0.025, f"{sh:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#B23A1C")

        ax1.set_xticks(x)
        ax1.set_xticklabels([str(b) for b in bs_vals])
        ax1.set_xlabel("Draft Microbatch Size")
        ax1.set_ylabel("Draft Step Latency (ms)")
        ax1.set_ylim(0, max(bb + hd) * 1.18)
        ax1.set_title("(a) DFlash Draft Time Breakdown (LM-Head %)")
        ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(3.6, 2.35), constrained_layout=True)

    # (b) LM-Head latency vs rows (Fused vs Torch) + extracted GPU-wave plateaus
    r_vals = np.array([int(r["rows"]) for r in wave_rows])
    f_ms = np.array([float(r["head_fused_ms"]) for r in wave_rows])
    t_ms = np.array([float(r["head_torch_ms"]) for r in wave_rows])
    is_plat = np.array([int(r["is_plateau"]) == 1 for r in wave_rows])

    ax2.plot(r_vals, t_ms, linestyle="--", linewidth=1.2, color=PALETTE["onestage"], label="PyTorch (fp32 + logsumexp)")
    ax2.plot(r_vals, f_ms, linestyle="-", linewidth=1.4, color=PALETTE["dcut"], label="Fused Triton (1-pass bf16)")
    ax2.scatter(
        r_vals[is_plat], f_ms[is_plat],
        s=26, color=PALETTE["v2"], edgecolor="black", linewidth=0.6, zorder=5,
        label=f"Selected Wave Plateaus ({int(is_plat.sum())})",
    )
    ax2.set_xlabel("Projected LM-Head Rows")
    ax2.set_ylabel("LM-Head Latency (ms)")
    ax2.set_title("(b) LM-Head Scaling & Non-Dominated Plateaus" if has_bd else "LM-Head Scaling & Wave Plateaus")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    save_fig(fig, args.out_dir, "fig_mb1_draft_breakdown_and_wave")


if __name__ == "__main__":
    main()
