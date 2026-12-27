#!/usr/bin/env python3
"""Plot Section 5 Microbenchmark: Single-Pass Fused Confidence-Extraction Head.

Produces a 2-panel SIGMOD figure:
  (a) LM-Head + Confidence latency vs. projected rows (PyTorch vs Fused Triton vs Plain argmax floor)
  (b) Generality across vocab sizes (32K-256K), sampling temperature (T>0), and DFlash2 (Top-K + LSE)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from plot_style import PALETTE, apply_paper_style, save_fig


def _short_gpu(name: str) -> str:
    if "4090" in name:
        return "RTX 4090"
    if "A10" in name:
        return "NVIDIA A10"
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot fused confidence-extraction head microbenchmark")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, default="fig_fused_head_microbench")
    args = parser.parse_args()

    apply_paper_style()

    scale_rows = list(csv.DictReader((args.data_dir / "rows_scaling.csv").open()))
    gen_rows = list(csv.DictReader((args.data_dir / "generality.csv").open()))
    gpu_tag = _short_gpu(scale_rows[0]["gpu"]) if scale_rows else ""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5), constrained_layout=True)

    # ------------------------------------------------------------------
    # (a) Row-count scaling: PyTorch vs Fused Triton vs Plain argmax floor
    # ------------------------------------------------------------------
    r = np.array([int(x["rows"]) for x in scale_rows])
    t_arg = np.array([float(x["plain_argmax_ms"]) for x in scale_rows])
    t_torch = np.array([float(x["torch_conf_ms"]) for x in scale_rows])
    t_fused = np.array([float(x["fused_conf_ms"]) for x in scale_rows])

    ax1.fill_between(r, t_arg, t_torch, color=PALETTE["onestage"], alpha=0.10, label="_nolegend_")
    ax1.plot(r, t_torch, linestyle="--", linewidth=1.4, color=PALETTE["onestage"], label="PyTorch LM-Head + Conf")
    ax1.plot(r, t_fused, linestyle="-", linewidth=1.6, color=PALETTE["v2"], label="Fused Triton (Ours)")
    ax1.plot(r, t_arg, linestyle=":", linewidth=1.4, color="#444444", label="Plain argmax (No Conf Floor)")

    # Annotate gap at max rows (placed cleanly in the open lower-right area)
    max_r = r[-1]
    pct_red = 100.0 * (1.0 - t_fused[-1] / t_torch[-1])
    rem_tax = max(0.0, 100.0 * (t_fused[-1] - t_arg[-1]) / max(t_arg[-1], 1e-6))
    ax1.annotate(
        "",
        xy=(max_r, t_fused[-1]),
        xytext=(max_r, t_torch[-1]),
        arrowprops=dict(arrowstyle="<->", color="#2E7D32", lw=1.1),
    )
    ax1.annotate(
        f"-{pct_red:.0f}% ({t_torch[-1]:.1f} to {t_fused[-1]:.1f} ms)\n+{rem_tax:.1f}% vs. argmax",
        xy=(max_r * 0.98, (t_torch[-1] + t_fused[-1]) / 2.0),
        xytext=(max_r * 0.44, t_torch[-1] * 0.14),
        fontsize=6.3,
        fontweight="bold",
        color="#2E7D32",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#2E7D32", linewidth=0.6, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=0.85, connectionstyle="arc3,rad=0.18"),
    )

    ax1.set_xlabel("Projected LM-Head Rows")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_ylim(0, t_torch[-1] * 1.15)
    ax1.set_title(f"(a) Scaling vs. Rows ({gpu_tag}, V=152K)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # ------------------------------------------------------------------
    # (b) Generality across Vocab Sizes, T>0, and DFlash2 Top-K+LSE
    # ------------------------------------------------------------------
    x_labels_map = {
        "v32k_t0": "Llama-2\n32K",
        "v128k_t0": "Llama-3\n128K",
        "v152k_t0": "Qwen3\n152K T=0",
        "v152k_temp": "Qwen3\n152K T>0",
        "v152k_dflash2": "DFlash2\nTopK+LSE",
        "v256k_t0": "Gemma3\n256K",
    }
    x = np.arange(len(gen_rows))
    w = 0.34
    ref_v = np.array([float(g["ref_no_conf_ms"]) for g in gen_rows])
    tor_v = np.array([float(g["torch_conf_ms"]) for g in gen_rows])
    fus_v = np.array([float(g["fused_conf_ms"]) for g in gen_rows])
    spds = [float(g["speedup_fused_vs_torch"]) for g in gen_rows]
    xlabels = [x_labels_map.get(g["case_id"], g["label"]) for g in gen_rows]

    ax2.bar(x - w / 2, tor_v, width=w * 0.92, label="PyTorch + Conf", color=PALETTE["onestage"], hatch="//", edgecolor="black", linewidth=0.5)
    ax2.bar(x + w / 2, fus_v, width=w * 0.92, label="Fused Triton (Ours)", color=PALETTE["v2"], edgecolor="black", linewidth=0.5)
    # Mark plain-argmax / topk-only no-confidence floor as horizontal tick on top of fused bar
    for xi, rv in zip(x, ref_v):
        ax2.hlines(rv, xi - w * 0.92, xi + w * 0.92, colors="#222222", linestyles=":", linewidth=1.2, zorder=6)
    ax2.plot([], [], linestyle=":", color="#222222", linewidth=1.2, label="No-Conf Floor")

    ymax = max(tor_v) * 1.24
    for xi, tv, spd in zip(x, tor_v, spds):
        ax2.text(
            xi, tv + ymax * 0.02, f"{spd:.2f}x",
            ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#2E7D32",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=6.2)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_ylim(0, ymax)
    ax2.set_title(f"(b) Vocab, Temp & Drafter Generality ({gen_rows[0]['rows']} rows)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    save_fig(fig, args.out_dir, args.stem)


if __name__ == "__main__":
    main()
