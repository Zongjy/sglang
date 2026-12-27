#!/usr/bin/env python3
"""Plot MB-3 Serial Adaptive Pruning ablations:
  1. fig_mb3_ablation_evolution : Throughput (bars) + MAT (markers) across D-Cut -> One-Stage -> V1 -> V2
  2. fig_mb3_token_fate         : 15-token draft budget breakdown (ForeSpark Fig. 14 style)
  3. fig_mb3_sensitivity        : Mean vs Boundary, Prob+Tau vs AvgLen, Free-slot packing
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from plot_style import HATCHES, PALETTE, apply_paper_style, save_fig


def _pick_group(groups_present: set[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in groups_present:
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MB-3 serial ablation figures")
    parser.add_argument("--csv", type=Path, required=True, help="Path to mb3_serial_master.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    apply_paper_style()
    rows = list(csv.DictReader(args.csv.open()))
    groups_present = {r["group"] for r in rows}

    # Auto-map either initial ablation names (G1_dcut..V2_final_default) or clean paper_mb3 names (01_dcut..06_v2_full)
    g_dcut = _pick_group(groups_present, ["01_dcut", "G1_dcut"])
    g_one = _pick_group(groups_present, ["03_onestage_t4", "G2_onestage"])
    g_v1 = _pick_group(groups_present, ["04_v1_intuitive", "G3_v1_intuitive"])
    g_v2 = _pick_group(groups_present, ["06_v2_full", "V2_final_default", "G4c_v2_len", "G4_v2_online"])

    core_specs = [
        (g_dcut, "D-Cut (Full Head)", "dcut"),
        (g_one, "One-Stage (Avg-4)", "onestage"),
        (g_v1, "Two-Stage (Intuitive)", "v1"),
        (g_v2, "Ours (V2-Online)", "v2"),
    ]
    core_specs = [(g, lbl, ck) for g, lbl, ck in core_specs if g is not None]

    def lookup(g: str, ds: str, c: int) -> dict | None:
        for r in rows:
            if r["group"] == g and r["dataset"] == ds and int(r["concurrency"]) == c:
                return r
        return None

    # ------------------------------------------------------------------
    # Figure 1: Throughput + MAT evolution across GSM8K and ShareGPT (C=64, 128, 256)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), constrained_layout=True)
    concs = [64, 128, 256]
    width = 0.19

    for ax, ds, title in zip(axes, ["gsm8k", "sharegpt"], ["(a) GSM8K (High MAT)", "(b) ShareGPT (Low MAT)"]):
        ax_mat = ax.twinx()
        ax_mat.spines["top"].set_visible(False)
        ax_mat.grid(False)

        x = np.arange(len(concs))
        n_m = len(core_specs)
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

        max_tps = 0.0
        for idx, (g, lbl, ck) in enumerate(core_specs):
            tps = [float(lookup(g, ds, c)["throughput_tok_s"]) if lookup(g, ds, c) else 0.0 for c in concs]
            mats = [float(lookup(g, ds, c)["mat"]) if lookup(g, ds, c) else 0.0 for c in concs]
            max_tps = max(max_tps, max(tps))
            bars = ax.bar(
                x + offsets[idx], tps, width=width * 0.92,
                label=lbl, color=PALETTE[ck], hatch=HATCHES[ck],
                edgecolor="black", linewidth=0.5,
            )
            ax_mat.plot(
                x + offsets[idx], mats,
                marker="o", markersize=3.8, linestyle="None",
                color="white", markeredgecolor="black", markeredgewidth=0.9, zorder=6,
            )
            for xi, mt in zip(x + offsets[idx], mats):
                if mt > 0:
                    below = (idx == n_m - 1)
                    dy = (-0.19 if ds == "gsm8k" else -0.12) if below else (0.18 if ds == "gsm8k" else 0.11)
                    ax_mat.text(
                        xi,
                        mt + dy,
                        f"{mt:.2f}",
                        ha="center",
                        va="top" if below else "bottom",
                        fontsize=5.5,
                        color="#111111",
                        bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="none", alpha=0.88),
                        zorder=7,
                    )

            # Annotate speedup of Ours over D-Cut on C=256
            if ck == "v2" and g_dcut:
                d_ref = lookup(g_dcut, ds, 256)
                v_ref = lookup(g, ds, 256)
                if d_ref and v_ref:
                    gain = 100.0 * (float(v_ref["throughput_tok_s"]) / float(d_ref["throughput_tok_s"]) - 1.0)
                    ax.text(
                        x[-1] + offsets[idx], float(v_ref["throughput_tok_s"]) + max_tps * 0.025,
                        f"+{gain:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#2E7D32",
                        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.80),
                        zorder=8,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([f"C={c}" for c in concs])
        ax.set_ylabel("Throughput (tok/s)")
        ax.set_ylim(0, max_tps * 1.24)
        ax_mat.set_ylabel("MAT (dots)", color="#333333")
        ax_mat.set_ylim(0, 7.6 if ds == "gsm8k" else 4.3)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=len(core_specs), frameon=False)
    save_fig(fig, args.out_dir, "fig_mb3_ablation_evolution")

    # ------------------------------------------------------------------
    # Figure 2: 15-token draft fate breakdown at C=256 (ForeSpark Fig. 14 style)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), constrained_layout=True, sharey=True)
    fate_specs = [(g, lbl) for g, lbl, _ in core_specs if g is not None]
    for ax, ds, title in zip(axes, ["gsm8k", "sharegpt"], ["(a) GSM8K (C=256)", "(b) ShareGPT (C=256)"]):
        x = np.arange(len(fate_specs))
        s1_ver, s2_hit, eval_drop, pruned = [], [], [], []
        for g, _ in fate_specs:
            r = lookup(g, ds, 256)
            if not r:
                s1_ver.append(0); s2_hit.append(0); eval_drop.append(0); pruned.append(15)
                continue
            avg_p = float(r["avg_p_eval"])
            avg_r = float(r["avg_r"])
            avg_v = float(r["avg_v"])
            hit_r = avg_r * float(r["repair_hit_rate"])
            v_from_s1 = max(0.0, min(avg_p, avg_v - hit_r))
            tot_eval = min(15.0, avg_p + avg_r)
            drop = max(0.0, tot_eval - v_from_s1 - hit_r)
            sav = max(0.0, 15.0 - tot_eval)
            s1_ver.append(v_from_s1)
            s2_hit.append(hit_r)
            eval_drop.append(drop)
            pruned.append(sav)

        s1_ver, s2_hit, eval_drop, pruned = map(np.array, (s1_ver, s2_hit, eval_drop, pruned))
        ax.bar(x, s1_ver, width=0.52, label="Stage-1 Verified", color=PALETTE["dcut"], edgecolor="black", linewidth=0.5)
        ax.bar(x, s2_hit, width=0.52, bottom=s1_ver, label="Stage-2 Verified (Hit)", color=PALETTE["v1"], edgecolor="black", linewidth=0.5)
        ax.bar(x, eval_drop, width=0.52, bottom=s1_ver + s2_hit, label="Evaluated, Unverified", color=PALETTE["dropped"], edgecolor="black", linewidth=0.5, hatch="//")
        ax.bar(x, pruned, width=0.52, bottom=s1_ver + s2_hit + eval_drop, label="Pruned (Saved LM-Head)", color=PALETTE["pruned"], edgecolor="#55A868", linewidth=0.7, linestyle="--")

        for xi, sav in zip(x, pruned):
            if sav >= 2.0:
                ax.text(xi, 15.0 - sav / 2.0, f"-{100*sav/15:.0f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#2E7D32")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl.replace(" ", "\n") for _, lbl in fate_specs], fontsize=6.8)
        ax.set_ylim(0, 16.5)
        ax.set_title(title)
    axes[0].set_ylabel("Draft Tokens / Request (N=15)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False)
    save_fig(fig, args.out_dir, "fig_mb3_token_fate")

    # ------------------------------------------------------------------
    # Figure 3: Design Factor Sensitivity (Mean vs Boundary, Prob vs Len, Free-Slot Packing)
    # ------------------------------------------------------------------
    sens_cands = [
        ("G4_v2_online", "Prob+Mean"),
        ("G4b_v2_boundary", "Prob+Boundary"),
        ("G4c_v2_len", "Len+Mean (NoPack)"),
        ("05_v2_nopack", "Len+Mean (NoPack)"),
        ("V2_final_default", "Len+Mean+Pack (Ours)"),
        ("06_v2_full", "Len+Mean+Pack (Ours)"),
        ("07_v2_boundary", "Len+Boundary+Pack"),
    ]
    sens_active = [(g, lbl) for g, lbl in sens_cands if g in groups_present]
    if len(sens_active) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.25), constrained_layout=True)
        for ax, ds, title in zip(axes, ["gsm8k", "sharegpt"], ["(a) GSM8K Sensitivity", "(b) ShareGPT Sensitivity"]):
            x = np.arange(2)  # C=128, C=256
            w = 0.72 / len(sens_active)
            offs = (np.arange(len(sens_active)) - (len(sens_active) - 1) / 2.0) * w
            cols = ["#4C72B0", "#8172B3", "#DD8452", "#55A868", "#64B5CD"]
            max_v = 0.0
            for i, (g, lbl) in enumerate(sens_active):
                vals = [float(lookup(g, ds, c)["throughput_tok_s"]) if lookup(g, ds, c) else 0.0 for c in (128, 256)]
                max_v = max(max_v, max(vals))
                bars = ax.bar(x + offs[i], vals, width=w * 0.9, label=lbl, color=cols[i % len(cols)], edgecolor="black", linewidth=0.5)
                for b, v in zip(bars, vals):
                    if v > 0:
                        ax.text(b.get_x() + b.get_width() / 2, v + max_v * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8)
            ax.set_xticks(x)
            ax.set_xticklabels(["C=128", "C=256"])
            ax.set_ylabel("Throughput (tok/s)")
            ax.set_ylim(0, max_v * 1.15)
            ax.set_title(title)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=min(4, len(sens_active)), frameon=False)
        save_fig(fig, args.out_dir, "fig_mb3_sensitivity")


if __name__ == "__main__":
    main()
