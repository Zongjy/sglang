"""Shared SIGMOD/OSDI publication plotting style and helpers."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "dcut": "#4C72B0",        # muted blue
    "onestage": "#C44E52",    # muted red
    "v1": "#DD8452",          # muted orange
    "v2": "#55A868",          # muted green
    "v2_alt": "#8172B3",      # muted purple
    "v3": "#64B5CD",          # cyan
    "ar": "#7F7F7F",          # neutral gray
    "backbone": "#8DA0CB",    # soft blue-gray
    "head": "#FC8D62",        # warm coral
    "torch": "#E78AC3",       # magenta
    "pruned": "#E8F5E9",      # very light green
    "dropped": "#D9D9D9",     # light gray
}

HATCHES = {
    "dcut": "",
    "onestage": "//",
    "v1": "\\\\",
    "v2": "",
    "v2_alt": "xx",
}


def apply_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.pdf')} and .png")
