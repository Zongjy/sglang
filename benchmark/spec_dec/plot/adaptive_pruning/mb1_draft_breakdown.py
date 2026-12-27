#!/usr/bin/env python3
"""MB-1 & MB-2 Microbenchmark: LM-Head GPU Wave latency curve + Draft Backbone/Head breakdown.

Measures exact CUDA-event latency of:
  - Fused LM-Head + Confidence (`F.linear` + `greedy_tokens_and_confidence`, chunk=256)
  - Naive PyTorch LM-Head + Confidence (`F.linear` + `float()` + `max` + `logsumexp`, chunk=128)
across row counts up to `--max-rows`, extracts GPU-wave non-dominated plateaus, and
optionally joins with a profiled DFlash cost JSON to compute Backbone vs LM-Head breakdown.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess

import torch
import torch.nn.functional as F

from sglang.srt.speculative.draft_distribution_confidence import (
    greedy_tokens_and_confidence,
)
from sglang.srt.speculative.psd_tbo.draft_cut import extract_head_plateaus


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _time_head(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    chunk: int,
    fused: bool,
    warmup: int = 5,
    iters: int = 15,
) -> float:
    def run_once():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            if fused:
                greedy_tokens_and_confidence(logits)
            else:
                lf = logits.float()
                m, _ = lf.max(-1)
                (m - torch.logsumexp(lf, -1)).exp()

    stream = torch.cuda.current_stream(hidden.device)
    for _ in range(warmup):
        run_once()
    stream.synchronize()

    samples = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        run_once()
        e1.record(stream)
        e1.synchronize()
        samples.append(e0.elapsed_time(e1))
    return float(statistics.median(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description="MB-1 & MB-2: LM-Head wave curve & Draft breakdown")
    parser.add_argument("--vocab-size", type=int, default=151936, help="Qwen3 vocab size")
    parser.add_argument("--hidden-size", type=int, default=4096, help="Qwen3-8B hidden size")
    parser.add_argument("--depth", type=int, default=15, help="Draft depth (block_size - 1)")
    parser.add_argument("--max-rows", type=int, default=1920, help="Max LM-Head rows to sweep")
    parser.add_argument("--step", type=int, default=32, help="Row step quantum")
    parser.add_argument("--fused-chunk", type=int, default=256)
    parser.add_argument("--torch-chunk", type=int, default=128)
    parser.add_argument("--plateau-tol", type=float, default=0.05)
    parser.add_argument("--cost-profile", type=Path, default=None, help="Optional DFlash cost JSON for Backbone vs Head breakdown")
    parser.add_argument("--context", type=int, default=512, help="Context length to extract from cost profile")
    parser.add_argument("--committed", type=int, default=4, help="Committed length to extract from cost profile")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    weight = torch.randn(
        (args.vocab_size, args.hidden_size), dtype=torch.bfloat16, device=device
    ) * 0.02
    max_hidden = torch.randn(
        (args.max_rows, args.hidden_size), dtype=torch.bfloat16, device=device
    ) * 0.1

    # Sweep dense multiples of step + exact bs*depth points
    row_grid = sorted(
        {16}
        | set(range(args.step, args.max_rows + 1, args.step))
        | {bs * args.depth for bs in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256) if bs * args.depth <= args.max_rows}
    )

    fused_map: dict[int, float] = {}
    torch_map: dict[int, float] = {}
    for rows in row_grid:
        h = max_hidden[:rows]
        fused_map[rows] = _time_head(h, weight, chunk=min(rows, args.fused_chunk), fused=True)
        torch_map[rows] = _time_head(h, weight, chunk=min(rows, args.torch_chunk), fused=False)

    # Extract non-dominated GPU wave plateaus over step-quantum buckets
    quantum_map = {r: ms for r, ms in fused_map.items() if r % args.step == 0}
    plateaus = extract_head_plateaus(
        quantum_map, max_rows=args.max_rows, rel_tol=args.plateau_tol, max_points=8
    )
    plateau_rows = {int(r) for r, _ in plateaus}

    wave_csv = args.out_dir / "mb2_head_wave.csv"
    with wave_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rows", "head_fused_ms", "head_torch_ms", "speedup_fused_vs_torch", "is_plateau", "gpu"])
        for r in row_grid:
            fm, tm = fused_map[r], torch_map[r]
            w.writerow([r, f"{fm:.4f}", f"{tm:.4f}", f"{tm / max(fm, 1e-6):.4f}", int(r in plateau_rows), gpu_name])
    print(f"Wrote {wave_csv} ({len(row_grid)} points, {len(plateau_rows)} plateaus: {sorted(plateau_rows)})")

    if args.cost_profile is not None and args.cost_profile.exists():
        prof = json.loads(args.cost_profile.read_text())
        draft_rows = prof.get("draft", [])
        bs_list = sorted({int(r["batch_size"]) for r in draft_rows})
        bd_csv = args.out_dir / "mb1_draft_breakdown.csv"
        with bd_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "batch_size", "context", "rows", "total_draft_ms",
                "head_fused_ms", "head_torch_ms", "backbone_other_ms", "head_share_pct", "gpu",
            ])
            for bs in bs_list:
                rows_n = bs * args.depth
                if rows_n not in fused_map:
                    continue
                matches = [
                    r for r in draft_rows
                    if int(r["batch_size"]) == bs
                    and int(r["context"]) == args.context
                    and int(r["length"]) == args.committed
                ]
                if not matches:
                    matches = [
                        r for r in draft_rows
                        if int(r["batch_size"]) == bs and int(r["context"]) == args.context
                    ]
                if not matches:
                    continue
                total_ms = float(matches[0]["milliseconds"])
                h_fused = fused_map[rows_n]
                h_torch = torch_map[rows_n]
                bb_ms = max(0.0, total_ms - h_fused)
                share = 100.0 * h_fused / max(total_ms, 1e-6)
                w.writerow([
                    bs, args.context, rows_n, f"{total_ms:.4f}",
                    f"{h_fused:.4f}", f"{h_torch:.4f}", f"{bb_ms:.4f}", f"{share:.2f}", gpu_name,
                ])
        print(f"Wrote {bd_csv}")

    meta = dict(
        git_head=_git_head(),
        gpu=gpu_name,
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        max_rows=args.max_rows,
        fused_chunk=args.fused_chunk,
        torch_chunk=args.torch_chunk,
        plateaus=[(int(r), round(ms, 4)) for r, ms in plateaus],
    )
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
