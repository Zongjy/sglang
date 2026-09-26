#!/usr/bin/env python3
"""Plot SPECTRE throughput, TPOT p99, and TTFT p50 curves."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results") / "summary.csv"
OUT_DIR = CSV_PATH.resolve().parent
STYLES = {
    "ar": dict(color="gray", linestyle="--", marker="x"),
    "standalone": dict(color="tab:blue", linestyle="-", marker="o"),
    "eagle3": dict(color="tab:orange", linestyle="-", marker="s"),
    "dflash": dict(color="tab:green", linestyle="-", marker="^"),
    "dflash_dcut_auto": dict(color="tab:red", linestyle="-", marker="D"),
    "psd_tbo": dict(color="tab:purple", linestyle="-", marker="^"),
    "psd_tbo_dcut_auto": dict(color="tab:brown", linestyle="-", marker="D"),
}
DCUT_MARKERS = ("o", "s", "D", "v", "P")


def style_for(label, dcut_index):
    if label in STYLES:
        return STYLES[label]
    if label in dcut_index:
        i = dcut_index[label]
        return dict(color=f"C{i % 10}", linestyle="-", marker=DCUT_MARKERS[i % len(DCUT_MARKERS)])
    raise SystemExit(f"unknown plot label: {label}")


def main():
    groups = defaultdict(list)
    with CSV_PATH.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("label") or row.get("completed") != row.get("num_requests"):
                continue
            try:
                parsed = {k: float(v) for k, v in row.items() if k and k != "label" and v not in (None, "")}
            except ValueError:
                continue
            parsed["label"] = row["label"]; groups[row["label"]].append(parsed)
    for rows in groups.values(): rows.sort(key=lambda x: x["max_concurrency"])
    if not groups: raise SystemExit(f"no complete rows found in {CSV_PATH}")
    dcut_index = {label: i for i, label in enumerate(sorted(l for l in groups if l not in STYLES and (l.startswith("dflash_dcut_") or l.startswith("dflash_draftreq") or l.startswith("psd_tbo_dcut_r"))))}
    for col, ylabel, name, scale in (("output_throughput_tok_s", "Throughput (tok/s)", "throughput.pdf", 1), ("tpot_p99_s", "TPOT p99 (ms)", "tpot.pdf", 1000), ("ttft_p50_s", "TTFT p50 (ms)", "ttft.pdf", 1000)):
        fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
        for label, rows in groups.items():
            ax.plot([r["max_concurrency"] for r in rows], [r[col] * scale for r in rows], label=label, linewidth=2, markersize=7, **style_for(label, dcut_index))
        ticks = sorted({r["max_concurrency"] for rows in groups.values() for r in rows})
        ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([str(int(x)) for x in ticks]); ax.minorticks_off(); ax.set_xlabel("Concurrency"); ax.set_ylabel(ylabel); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(OUT_DIR / name); plt.close(fig)
        print(f"saved {OUT_DIR / name}")

if __name__ == "__main__": main()
