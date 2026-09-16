#!/usr/bin/env python3
"""Plot λ, η, β, and predicted overlap gain vs batch size.

Reads ``lambda_eta.csv`` from measure_lambda_eta.py (status=ok rows only).

  λ(B)         = 2 T_verify(B/2) / T_verify(B)     same (mode, draft, sm_v)
  η_inter(B)   = T_verify(full_tp1, B) / T_verify(full_tp2, B)
  η_intra(B,N) = T_verify(greenctx N, B) / T_verify(full_tp1, B)
  β(B)         = T_draft / T_verify
  pred_gain    = (1+β) / (λ η)   — overlap vs sequential, same GPU budget
                 intra uses η_intra and λ from the greenctx series
                 inter uses η_inter and λ from the full_tp1 series
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DRAFT_COLORS = {
    "standalone": "#4c78a8",
    "eagle3": "#f58518",
    "dflash": "#54a24b",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "csv",
        nargs="?",
        default=Path(__file__).resolve().parent / "results_lambda_eta" / "lambda_eta.csv",
        type=Path,
    )
    return parser.parse_args()


def load_ok(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status", "ok") != "ok":
                continue
            rows.append({
                "mode": row["mode"],
                "draft": row["draft"],
                "bsz": int(row["bsz"]),
                "tp": int(row["tp"]),
                "sm_v": int(row["sm_v"] or 0),
                "draft_ms": float(row["draft_ms"]),
                "target_ms": float(row["target_ms"]),
            })
    if not rows:
        raise SystemExit(f"no ok rows in {csv_path}")
    return rows


def index_rows(rows: list[dict]):
    """(mode, draft, sm_v, bsz) -> row."""
    by = {}
    for row in rows:
        by[(row["mode"], row["draft"], row["sm_v"], row["bsz"])] = row
    return by


def lambda_series(by: dict) -> dict[tuple, list[tuple[int, float]]]:
    """(mode, draft, sm_v) -> sorted [(B, λ)]."""
    out = defaultdict(list)
    keys = set((m, d, sm, b) for m, d, sm, b in by)
    for mode, draft, sm, bsz in keys:
        half = bsz // 2
        if bsz % 2 or (mode, draft, sm, half) not in by:
            continue
        t_b = by[(mode, draft, sm, bsz)]["target_ms"]
        t_h = by[(mode, draft, sm, half)]["target_ms"]
        if t_b <= 0:
            continue
        out[(mode, draft, sm)].append((bsz, 2.0 * t_h / t_b))
    for series in out.values():
        series.sort()
    return out


def eta_inter_series(by: dict) -> dict[str, list[tuple[int, float]]]:
    """draft -> [(B, η_inter)]."""
    out = defaultdict(list)
    drafts = {d for (_, d, _, _) in by}
    sizes = {b for (m, _, _, b) in by if m == "full_tp1"}
    for draft in drafts:
        for bsz in sorted(sizes):
            a = by.get(("full_tp1", draft, 0, bsz))
            c = by.get(("full_tp2", draft, 0, bsz))
            if a is None or c is None or c["target_ms"] <= 0:
                continue
            out[draft].append((bsz, a["target_ms"] / c["target_ms"]))
    return out


def eta_intra_series(by: dict) -> dict[tuple, list[tuple[int, float]]]:
    """(draft, sm_v) -> [(B, η_intra)]."""
    out = defaultdict(list)
    for (mode, draft, sm, bsz), row in by.items():
        if mode != "greenctx" or sm <= 0:
            continue
        base = by.get(("full_tp1", draft, 0, bsz))
        if base is None or base["target_ms"] <= 0:
            continue
        out[(draft, sm)].append((bsz, row["target_ms"] / base["target_ms"]))
    for series in out.values():
        series.sort()
    return out


def beta_series(rows: list[dict]) -> dict[tuple, list[tuple[int, float]]]:
    """(mode, draft, sm_v) -> [(B, β)]."""
    out = defaultdict(list)
    for row in rows:
        if row["target_ms"] <= 0:
            continue
        key = (row["mode"], row["draft"], row["sm_v"])
        out[key].append((row["bsz"], row["draft_ms"] / row["target_ms"]))
    for series in out.values():
        series.sort()
    return out


def pred_gain_inter(by: dict) -> dict[str, list[tuple[int, float]]]:
    """draft -> [(B, (1+β)/(λ η_inter))]; λ and β from full_tp1."""
    out = defaultdict(list)
    drafts = {d for (_, d, _, _) in by}
    sizes = {b for (m, _, _, b) in by if m == "full_tp1"}
    for draft in drafts:
        for bsz in sorted(sizes):
            full = by.get(("full_tp1", draft, 0, bsz))
            half = by.get(("full_tp1", draft, 0, bsz // 2)) if bsz % 2 == 0 else None
            tp2 = by.get(("full_tp2", draft, 0, bsz))
            if full is None or half is None or tp2 is None:
                continue
            if full["target_ms"] <= 0 or tp2["target_ms"] <= 0:
                continue
            lam = 2.0 * half["target_ms"] / full["target_ms"]
            eta = full["target_ms"] / tp2["target_ms"]
            beta = full["draft_ms"] / full["target_ms"]
            if lam * eta <= 0:
                continue
            out[draft].append((bsz, (1.0 + beta) / (lam * eta)))
    return out


def pred_gain_intra(by: dict) -> dict[tuple, list[tuple[int, float]]]:
    """(draft, sm_v) -> [(B, (1+β)/(λ η_intra))]; λ,β from that greenctx series."""
    out = defaultdict(list)
    for (mode, draft, sm, bsz), row in by.items():
        if mode != "greenctx" or sm <= 0 or bsz % 2:
            continue
        half = by.get(("greenctx", draft, sm, bsz // 2))
        base = by.get(("full_tp1", draft, 0, bsz))
        if half is None or base is None or row["target_ms"] <= 0 or base["target_ms"] <= 0:
            continue
        lam = 2.0 * half["target_ms"] / row["target_ms"]
        eta = row["target_ms"] / base["target_ms"]
        beta = row["draft_ms"] / row["target_ms"]
        if lam * eta <= 0:
            continue
        out[(draft, sm)].append((bsz, (1.0 + beta) / (lam * eta)))
    for series in out.values():
        series.sort()
    return out


def _color(draft: str) -> str:
    return DRAFT_COLORS.get(draft, "#b279a2")


def _plot_xy(ax, xs, ys, *, label, color, ls="-"):
    ax.plot(xs, ys, marker="o", label=label, color=color, linestyle=ls)


def plot_all(rows: list[dict], out_dir: Path) -> None:
    by = index_rows(rows)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), dpi=150)
    ax_l, ax_ei, ax_ea = axes[0]
    ax_b, ax_gi, ax_ga = axes[1]

    for (mode, draft, sm), series in sorted(lambda_series(by).items()):
        label = f"{draft}/{mode}" + (f" sm={sm}" if sm else "")
        ls = "--" if mode == "greenctx" else "-"
        _plot_xy(
            ax_l, [p[0] for p in series], [p[1] for p in series],
            label=label, color=_color(draft), ls=ls,
        )
    ax_l.axhline(1.0, color="0.6", lw=0.8)
    ax_l.set_title(r"$\lambda(B)=2T_v(B/2)/T_v(B)$")
    ax_l.set_xlabel("Batch size")
    ax_l.set_ylabel(r"$\lambda$")
    ax_l.grid(True, alpha=0.3)
    ax_l.legend(fontsize="x-small")

    for draft, series in sorted(eta_inter_series(by).items()):
        _plot_xy(
            ax_ei, [p[0] for p in series], [p[1] for p in series],
            label=draft, color=_color(draft),
        )
    ax_ei.axhline(1.0, color="0.6", lw=0.8)
    ax_ei.set_title(r"$\eta_{inter}=T_{tp1}/T_{tp2}$")
    ax_ei.set_xlabel("Batch size")
    ax_ei.set_ylabel(r"$\eta$")
    ax_ei.grid(True, alpha=0.3)
    ax_ei.legend(fontsize="x-small")

    for (draft, sm), series in sorted(eta_intra_series(by).items()):
        _plot_xy(
            ax_ea, [p[0] for p in series], [p[1] for p in series],
            label=f"{draft} sm={sm}", color=_color(draft),
            ls=":" if sm < 96 else "-",
        )
    ax_ea.axhline(1.0, color="0.6", lw=0.8)
    ax_ea.set_title(r"$\eta_{intra}=T(sm_v)/T_{full}$")
    ax_ea.set_xlabel("Batch size")
    ax_ea.set_ylabel(r"$\eta$")
    ax_ea.grid(True, alpha=0.3)
    ax_ea.legend(fontsize="x-small")

    for (mode, draft, sm), series in sorted(beta_series(rows).items()):
        if mode == "greenctx":
            continue
        _plot_xy(
            ax_b, [p[0] for p in series], [p[1] for p in series],
            label=f"{draft}/{mode}", color=_color(draft),
            ls="--" if mode == "full_tp2" else "-",
        )
    ax_b.set_title(r"$\beta=T_{draft}/T_{verify}$")
    ax_b.set_xlabel("Batch size")
    ax_b.set_ylabel(r"$\beta$")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(fontsize="x-small")

    for draft, series in sorted(pred_gain_inter(by).items()):
        _plot_xy(
            ax_gi, [p[0] for p in series], [p[1] for p in series],
            label=draft, color=_color(draft),
        )
    ax_gi.axhline(1.0, color="0.6", lw=0.8)
    ax_gi.set_title(r"inter pred. $(1+\beta)/(\lambda\eta)$")
    ax_gi.set_xlabel("Batch size")
    ax_gi.set_ylabel("gain vs seq.")
    ax_gi.grid(True, alpha=0.3)
    ax_gi.legend(fontsize="x-small")

    for (draft, sm), series in sorted(pred_gain_intra(by).items()):
        _plot_xy(
            ax_ga, [p[0] for p in series], [p[1] for p in series],
            label=f"{draft} sm={sm}", color=_color(draft),
            ls=":" if sm < 96 else "-",
        )
    ax_ga.axhline(1.0, color="0.6", lw=0.8)
    ax_ga.set_title(r"intra pred. $(1+\beta)/(\lambda\eta)$")
    ax_ga.set_xlabel("Batch size")
    ax_ga.set_ylabel("gain vs seq.")
    ax_ga.grid(True, alpha=0.3)
    ax_ga.legend(fontsize="x-small")

    fig.tight_layout()
    out_path = out_dir / "lambda_eta.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main() -> None:
    args = parse_args()
    rows = load_ok(args.csv)
    plot_all(rows, args.csv.resolve().parent)


if __name__ == "__main__":
    main()
