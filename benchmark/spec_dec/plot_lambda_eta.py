#!/usr/bin/env python3
"""Plot λ, η_intra, β, and the predicted overlap gain vs batch size.

Reads ``lambda_eta.csv`` from measure_lambda_eta.py (status=ok rows only).

  λ(B)         = 2 T_verify(B/2) / T_verify(B)   same (mode, draft, sm_v)
  η_intra(B,N) = T_verify(greenctx N, B) / T_verify(full, B)
  β(B)         = T_draft / T_verify
  pred_gain    = (1+β) / (λ η_intra)   — overlap vs sequential, same GPU
                 budget: λ and β come from the greenctx series itself.

λ and η_intra are ratios of two same-budget timings, so both are ≥ 1 by
construction; a measured value below 1 is a contradiction (DVFS drift, or a
phase window that averaged two batch sizes) and is drawn as a red × and
listed on stdout. Rows the sweep flagged ``partial`` (bsz_eff < bsz) are
dropped here rather than plotted.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DRAFT_COLORS = {
    "standalone": "#4c78a8",
    "eagle3": "#f58518",
    "dflash": "#54a24b",
}

MODES = {"full", "greenctx"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "csv",
        nargs="?",
        default=Path(__file__).resolve().parent / "results" / "lambda_eta" / "lambda_eta.csv",
        type=Path,
    )
    parser.add_argument(
        "--tol", type=float, default=0.01,
        help="How far below 1 a λ/η point may sit before it counts as "
             "non-physical rather than run-to-run noise (default 0.01).",
    )
    return parser.parse_args()


def load_ok(csv_path: Path) -> tuple[list[dict], list[str]]:
    rows = []
    dropped: dict[str, int] = defaultdict(int)
    blended: list[str] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            status = row.get("status", "ok") or "ok"
            if status != "ok":
                dropped[status] += 1
                continue
            # Loud rather than silent: a mode this script does not know would
            # make the η and pred-gain panels come out empty, which reads as
            # "no data" instead of "wrong file".
            if row["mode"] not in MODES:
                raise SystemExit(
                    f"{csv_path}: unrecognised mode {row['mode']!r} "
                    f"(expected one of {sorted(MODES)}). A CSV from before the "
                    f"full_tp1 -> full rename needs its rows relabelled first."
                )
            # Defensive: a row can say ok in a CSV written before the bsz_eff
            # guard existed while having been admitted in two waves; keep
            # that out of the ratios either way.
            raw_eff = row.get("bsz_eff", "")
            if raw_eff and int(raw_eff) < int(row["bsz"]):
                dropped["partial"] += 1
                continue
            # bsz_eff is the dominant batch size, so a row can pass it while a
            # minority of the window ran at a smaller size (a request finishing
            # early). Keep such a row — it is a few percent of the mean — but
            # say so, since these are exactly the points that came out below 1.
            window = row.get("window_bs", "")
            extra = [
                part for part in window.split()
                if part and int(part.split(":")[0]) != int(row["bsz"])
            ]
            if extra:
                blended.append(
                    f"{row['mode']}/{row['draft']} sm={row['sm_v']} "
                    f"B={row['bsz']}  window_bs={window}"
                )
            rows.append({
                "mode": row["mode"],
                "draft": row["draft"],
                "bsz": int(row["bsz"]),
                "tp": int(row["tp"]),
                "sm_v": int(row["sm_v"] or 0),
                "draft_ms": float(row["draft_ms"]),
                "target_ms": float(row["target_ms"]),
            })
    if dropped:
        print(
            "dropped rows: "
            + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())),
            file=sys.stderr,
        )
    if not rows:
        raise SystemExit(f"no ok rows in {csv_path}")
    return rows, blended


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


def eta_intra_series(by: dict) -> dict[tuple, list[tuple[int, float]]]:
    """(draft, sm_v) -> [(B, η_intra)]."""
    out = defaultdict(list)
    for (mode, draft, sm, bsz), row in by.items():
        if mode != "greenctx" or sm <= 0:
            continue
        base = by.get(("full", draft, 0, bsz))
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


def pred_gain_intra(by: dict) -> dict[tuple, list[tuple[int, float]]]:
    """(draft, sm_v) -> [(B, (1+β)/(λ η_intra))]; λ,β from that greenctx series."""
    out = defaultdict(list)
    for (mode, draft, sm, bsz), row in by.items():
        if mode != "greenctx" or sm <= 0 or bsz % 2:
            continue
        half = by.get(("greenctx", draft, sm, bsz // 2))
        base = by.get(("full", draft, 0, bsz))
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


def _plot_xy(ax, series, *, label, color, ls="-", floor=None, tol=0.0):
    """Plot one series; red × points below ``floor - tol``; return both groups.

    Returns ``(violations, marginal)``: a point in ``[floor - tol, floor)`` is
    physically impossible but within run-to-run noise, so it is reported
    without being marked on the figure.
    """
    xs = [p[0] for p in series]
    ys = [p[1] for p in series]
    ax.plot(xs, ys, marker="o", label=label, color=color, linestyle=ls)
    if floor is None:
        return [], []
    bad = [p for p in series if p[1] < floor - tol]
    marginal = [p for p in series if floor - tol <= p[1] < floor]
    if bad:
        ax.plot([p[0] for p in bad], [p[1] for p in bad], "x",
                color="red", ms=8, mew=1.6, linestyle="none", zorder=5)
    return bad, marginal


def plot_all(rows: list[dict], out_dir: Path, tol: float = 0.01):
    by = index_rows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), dpi=150)
    ax_l, ax_ea = axes[0]
    ax_b, ax_ga = axes[1]
    violations: list[str] = []
    marginal: list[str] = []

    for (mode, draft, sm), series in sorted(lambda_series(by).items()):
        label = f"{draft}/{mode}" + (f" sm={sm}" if sm else "")
        ls = "--" if mode == "greenctx" else "-"
        bad, near = _plot_xy(
            ax_l, series, label=label, color=_color(draft), ls=ls,
            floor=1.0, tol=tol,
        )
        violations += [f"λ<1  {label}  B={b}  λ={v:.3f}" for b, v in bad]
        marginal += [f"λ~1  {label}  B={b}  λ={v:.3f}" for b, v in near]
    ax_l.axhline(1.0, color="0.6", lw=0.8)
    ax_l.set_title(r"$\lambda(B)=2T_v(B/2)/T_v(B)$")
    ax_l.set_xlabel("Batch size")
    ax_l.set_ylabel(r"$\lambda$")
    ax_l.grid(True, alpha=0.3)
    ax_l.legend(fontsize="x-small")

    for (draft, sm), series in sorted(eta_intra_series(by).items()):
        label = f"{draft} sm={sm}"
        bad, near = _plot_xy(
            ax_ea, series, label=label, color=_color(draft),
            ls=":" if sm < 96 else "-", floor=1.0, tol=tol,
        )
        violations += [f"η<1  {label}  B={b}  η={v:.3f}" for b, v in bad]
        marginal += [f"η~1  {label}  B={b}  η={v:.3f}" for b, v in near]
    ax_ea.axhline(1.0, color="0.6", lw=0.8)
    ax_ea.set_title(r"$\eta_{intra}=T_v(greenctx\,N)/T_v(full)$")
    ax_ea.set_xlabel("Batch size")
    ax_ea.set_ylabel(r"$\eta$")
    ax_ea.grid(True, alpha=0.3)
    ax_ea.legend(fontsize="x-small")

    for (mode, draft, sm), series in sorted(beta_series(rows).items()):
        if mode == "greenctx":
            continue
        _plot_xy(
            ax_b, series, label=f"{draft}/{mode}", color=_color(draft),
        )
    ax_b.set_title(r"$\beta=T_{draft}/T_{verify}$")
    ax_b.set_xlabel("Batch size")
    ax_b.set_ylabel(r"$\beta$")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(fontsize="x-small")

    for (draft, sm), series in sorted(pred_gain_intra(by).items()):
        _plot_xy(
            ax_ga, series, label=f"{draft} sm={sm}", color=_color(draft),
            ls=":" if sm < 96 else "-",
        )
    ax_ga.axhline(1.0, color="0.6", lw=0.8)
    ax_ga.set_title(r"pred. gain $(1+\beta)/(\lambda\eta_{intra})$")
    ax_ga.set_xlabel("Batch size")
    ax_ga.set_ylabel("gain vs sequential")
    ax_ga.grid(True, alpha=0.3)
    ax_ga.legend(fontsize="x-small")

    fig.tight_layout()
    out_path = out_dir / "lambda_eta.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")
    return violations, marginal


def main() -> None:
    args = parse_args()
    rows, blended = load_ok(args.csv)
    if blended:
        print(
            f"\n{len(blended)} rows whose window was not entirely at the batch "
            f"size they claim (kept, but a few percent of the mean is a smaller "
            f"batch):",
            file=sys.stderr,
        )
        for line in blended:
            print(f"  {line}", file=sys.stderr)
    violations, marginal = plot_all(rows, args.csv.resolve().parent, args.tol)
    if violations:
        print(
            f"\n{len(violations)} non-physical points (drawn as red ×) — λ and "
            f"η are ≥ 1 by construction, so these need a re-run, not a rescale:",
            file=sys.stderr,
        )
        for line in violations:
            print(f"  {line}", file=sys.stderr)
    if marginal:
        print(
            f"\n{len(marginal)} points below 1 but within --tol={args.tol} "
            f"(run-to-run noise, not flagged):",
            file=sys.stderr,
        )
        for line in marginal:
            print(f"  {line}", file=sys.stderr)


if __name__ == "__main__":
    main()
