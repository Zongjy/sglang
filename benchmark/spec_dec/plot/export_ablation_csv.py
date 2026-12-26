#!/usr/bin/env python3
"""Standardized CSV exporter for Serial MB-3 ablation runs and Cross-Batch PSD runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SERIAL_FIELDS = [
    "group", "dataset", "concurrency", "num_requests",
    "throughput_tok_s", "e2e_tok_s", "mat", "vkeep",
    "avg_p_raw", "avg_p_eval", "avg_r", "avg_v",
    "skip_rate", "repair_hit_rate", "head_ms", "dense_head_ms",
    "s1_cap_per_step", "s2_cap_per_step", "s1_raw_per_step", "s2_raw_per_step",
]

PSD_FIELDS = [
    "method", "dataset", "concurrency", "num_requests",
    "throughput_tok_s", "e2e_tok_s", "mat", "vkeep", "tpot_p90_ms",
    "eval_pct", "repair_pct", "draft_rpc_ms_per_step", "verify_wall_ms_per_step",
]


def export_serial(serial_root: Path, out_csv: Path) -> int:
    rows_out = []
    for gdir in sorted(serial_root.iterdir()):
        if not gdir.is_dir():
            continue
        sfile = gdir / "summary.csv"
        if not sfile.exists():
            continue
        if gdir.name.startswith("PSD_"):
            continue
        for r in csv.DictReader(sfile.open()):
            ds = r["dataset"]
            c = int(r["max_concurrency"])
            nreq = int(r["num_requests"])
            mfile = gdir / f"r1/{ds}/dflash+verify-cut+draft-cut/c{c}_qpsinf_n{nreq}/verify_cut_metrics.json"
            ab = {}
            if mfile.exists():
                d = json.load(mfile.open())
                ab = d.get("per_dp_rank", [{}])[0].get("ablation_stats", {})
            steps = max(1, int(ab.get("steps", 1)))
            rows_out.append(dict(
                group=gdir.name,
                dataset=ds,
                concurrency=c,
                num_requests=nreq,
                throughput_tok_s=f"{float(r['output_throughput_tok_s']):.2f}",
                e2e_tok_s=f"{float(r.get('e2e_output_throughput_tok_s') or 0):.2f}",
                mat=f"{float(r.get('mean_accept_length') or 0):.4f}",
                vkeep=f"{float(r.get('mean_verify_cut_keep_ratio') or 0):.4f}",
                avg_p_raw=f"{float(ab.get('avg_p_raw_per_req', ab.get('avg_p_per_req', 0))):.4f}",
                avg_p_eval=f"{float(ab.get('avg_p_per_req', 0)):.4f}",
                avg_r=f"{float(ab.get('avg_r_per_req', 0)):.4f}",
                avg_v=f"{float(ab.get('avg_v_per_req', 0)):.4f}",
                skip_rate=f"{float(ab.get('stage2_skip_rate', 0)):.4f}",
                repair_hit_rate=f"{float(ab.get('repair_hit_rate', 0)):.4f}",
                head_ms=f"{float(ab.get('avg_est_head_ms', 0)):.4f}",
                dense_head_ms=f"{float(ab.get('avg_dense_head_ms', 0)):.4f}",
                s1_cap_per_step=f"{float(ab.get('stage1_cap_rows', 0)) / steps:.2f}",
                s2_cap_per_step=f"{float(ab.get('stage2_cap_rows', 0)) / steps:.2f}",
                s1_raw_per_step=f"{float(ab.get('stage1_rows', 0)) / steps:.2f}",
                s2_raw_per_step=f"{float(ab.get('stage2_rows', 0)) / steps:.2f}",
            ))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SERIAL_FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    print(f"Wrote {out_csv} ({len(rows_out)} rows)")
    return len(rows_out)


def _read_psd_rows(root: Path, label_map: dict[str, str]) -> list[dict]:
    sfile = root / "summary.csv"
    if not sfile.exists():
        return []
    out = []
    for r in csv.DictReader(sfile.open()):
        lbl = r["label"]
        if lbl not in label_map:
            continue
        ds = r["dataset"]
        if ds not in ("gsm8k", "sharegpt"):
            continue
        c = int(r["max_concurrency"])
        nreq = int(r["num_requests"])
        avail = float(r.get("draft_cut_available_rows") or 0)
        ev = float(r.get("draft_cut_evaluated_rows") or 0)
        rep = float(r.get("draft_cut_repair_rows") or 0)
        diag_p = root / f"r1/{ds}/{lbl}/c{c}_qpsinf_n{nreq}/engine_diagnostics.json"
        dr_ms = vw_ms = 0.0
        if diag_p.exists():
            d = json.load(diag_p.open())
            steps = max(
                1,
                int(
                    d.get("steps")
                    or d.get("decode_steps")
                    or d.get("draft_cut_counts", {}).get("steps", 1)
                ),
            )
            dr_ms = float(d.get("draft_rpc_ms", 0) or 0) / steps
            vw_ms = float(d.get("verify_wall_ms", 0) or 0) / steps
        out.append(dict(
            method=label_map[lbl],
            dataset=ds,
            concurrency=c,
            num_requests=nreq,
            throughput_tok_s=f"{float(r['output_throughput_tok_s']):.2f}",
            e2e_tok_s=f"{float(r.get('e2e_output_throughput_tok_s') or 0):.2f}",
            mat=f"{float(r.get('mean_accept_length') or 0):.4f}",
            vkeep=f"{float(r.get('mean_verify_cut_keep_ratio') or 0):.4f}",
            tpot_p90_ms=f"{float(r.get('tpot_p90_ms') or 0):.2f}",
            eval_pct=f"{(100.0 * ev / avail if avail > 0 else 0.0):.2f}",
            repair_pct=f"{(100.0 * rep / avail if avail > 0 else 0.0):.2f}",
            draft_rpc_ms_per_step=f"{dr_ms:.2f}",
            verify_wall_ms_per_step=f"{vw_ms:.2f}",
        ))
    return out


def export_psd(
    old_root: Path | None,
    v3_root: Path | None,
    v2_root: Path | None,
    out_csv: Path,
) -> int:
    rows_out: list[dict] = []
    if old_root and old_root.exists():
        rows_out.extend(_read_psd_rows(old_root, {
            "AR": "AR",
            "dflash+tbo+verify-cut+async_overlap": "PSD+VC+async",
            "dflash+tbo+verify-cut+draft-cut+async_overlap": "PSD+V3_Probe (GPU02)",
        }))
    if v3_root and v3_root.exists():
        rows_out.extend(_read_psd_rows(v3_root, {
            "dflash+tbo+verify-cut+draft-cut+async_overlap": "PSD+V3_Probe (GPU05)",
        }))
    if v2_root and v2_root.exists():
        rows_out.extend(_read_psd_rows(v2_root, {
            "dflash+tbo+verify-cut+draft-cut+async_overlap": "PSD+V2_Online (GPU05)",
        }))
    if not rows_out:
        return 0
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PSD_FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    print(f"Wrote {out_csv} ({len(rows_out)} rows)")
    return len(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export standardized CSVs for paper plotting")
    parser.add_argument("--serial-root", type=Path, required=True)
    parser.add_argument("--old-psd-root", type=Path, default=None)
    parser.add_argument("--v3-psd-root", type=Path, default=None)
    parser.add_argument("--new-psd-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    export_serial(args.serial_root, args.out_dir / "mb3_serial_master.csv")
    export_psd(args.old_psd_root, args.v3_psd_root, args.new_psd_root, args.out_dir / "mb4_psd_master.csv")


if __name__ == "__main__":
    main()
