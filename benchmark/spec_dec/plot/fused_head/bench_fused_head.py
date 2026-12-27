#!/usr/bin/env python3
"""Section 5 Microbenchmark: Single-Pass Fused Confidence-Extraction Head.

Measures CUDA-event latency of:
  1. Row-count scaling (Qwen3-8B H=4096, V=151936):
       - Plain argmax (No Confidence: Standard DFlash / MineDraft lower bound)
       - PyTorch LM-Head + Confidence (fp32 cast + max + logsumexp: D-Cut baseline)
       - Ours: Single-Pass Fused Triton LM-Head + Confidence (1-pass bf16 reduction)
     using the EXACT same chunk size across all three for a strictly fair comparison.
  2. Generality across vocabulary sizes & drafter/sampling modes at high concurrency:
       - V=32K (Llama-2), V=128K (Llama-3.1), V=152K (Qwen3, T=0),
         V=152K (Qwen3, T>0 tempered), V=152K (DFlash2 Top-K + LSE),
         V=256K (Gemma-3 / Qwen3.5).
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
    max_probability,
)
from sglang.kernels.ops.speculative.dflash import online_lse_triton


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _time_fn(fn, *, device: torch.device, warmup: int = 6, iters: int = 20) -> float:
    stream = torch.cuda.current_stream(device)
    for _ in range(warmup):
        fn()
    stream.synchronize()

    samples = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        fn()
        e1.record(stream)
        e1.synchronize()
        samples.append(e0.elapsed_time(e1))
    return float(statistics.median(samples))


def _bench_t0_triple(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    chunk: int,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    """Return (plain_argmax_ms, torch_conf_ms, fused_conf_ms) with identical chunking."""
    device = hidden.device

    def run_argmax():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            logits.argmax(dim=-1)

    def run_torch():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            lf = logits.float()
            m, _ = lf.max(-1)
            (m - torch.logsumexp(lf, -1)).exp()

    def run_fused():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            greedy_tokens_and_confidence(logits)

    t_arg = _time_fn(run_argmax, device=device, warmup=warmup, iters=iters)
    t_torch = _time_fn(run_torch, device=device, warmup=warmup, iters=iters)
    t_fused = _time_fn(run_fused, device=device, warmup=warmup, iters=iters)
    return t_arg, t_torch, t_fused


def _bench_tempered(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    chunk: int,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    """Mixed/non-zero temperature (T=0.7) distribution-only confidence."""
    device = hidden.device
    rows = hidden.shape[0]
    temps = torch.full((rows,), 0.7, dtype=torch.float32, device=device)
    greedy_mask = torch.zeros((rows,), dtype=torch.bool, device=device)

    def run_argmax():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            logits.argmax(dim=-1)

    def run_torch():
        off = 0
        for part in hidden.split(chunk):
            sz = part.shape[0]
            logits = F.linear(part, weight)
            lf = logits.float() / temps[off : off + sz, None]
            m = lf.amax(dim=-1)
            (m - torch.logsumexp(lf, dim=-1)).exp()
            off += sz

    def run_fused():
        off = 0
        for part in hidden.split(chunk):
            sz = part.shape[0]
            logits = F.linear(part, weight)
            max_probability(
                logits,
                gamma=1,
                temperatures=temps[off : off + sz],
                greedy_mask=greedy_mask[off : off + sz],
            )
            off += sz

    t_arg = _time_fn(run_argmax, device=device, warmup=warmup, iters=iters)
    t_torch = _time_fn(run_torch, device=device, warmup=warmup, iters=iters)
    t_fused = _time_fn(run_fused, device=device, warmup=warmup, iters=iters)
    return t_arg, t_torch, t_fused


def _bench_dflash2_topk_lse(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    chunk: int,
    top_k: int,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    """DFlash2 BoundedTopKHead: Top-K only (no LSE) vs PyTorch Top-K+LSE vs Fused online_lse_triton."""
    device = hidden.device
    try:
        from flashinfer import top_k as fi_top_k
    except Exception:
        fi_top_k = None

    def _do_topk(logits: torch.Tensor):
        if fi_top_k is not None:
            return fi_top_k(logits, top_k)
        return torch.topk(logits, top_k, dim=-1)

    def run_ref_topk_only():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            _do_topk(logits)

    def run_torch():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            _do_topk(logits)
            torch.logsumexp(logits.float(), dim=-1)

    def run_fused():
        for part in hidden.split(chunk):
            logits = F.linear(part, weight)
            _do_topk(logits)
            online_lse_triton(logits)

    t_ref = _time_fn(run_ref_topk_only, device=device, warmup=warmup, iters=iters)
    t_torch = _time_fn(run_torch, device=device, warmup=warmup, iters=iters)
    t_fused = _time_fn(run_fused, device=device, warmup=warmup, iters=iters)
    return t_ref, t_torch, t_fused


def main() -> None:
    parser = argparse.ArgumentParser(description="Fused Confidence-Extraction Head Microbenchmark")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--max-rows", type=int, default=1920, help="1920 for A10 (B=128x15), 3840 for 4090 (B=256x15)")
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=256, help="Shared row chunk size for strictly fair comparison")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    # ------------------------------------------------------------------
    # Part A: Row scaling on Qwen3-8B vocab (V=151936, H=4096)
    # ------------------------------------------------------------------
    qwen_v = 151936
    weight_qwen = torch.randn((qwen_v, args.hidden_size), dtype=torch.bfloat16, device=device) * 0.02
    max_hidden = torch.randn((args.max_rows, args.hidden_size), dtype=torch.bfloat16, device=device) * 0.1

    row_grid = sorted(
        {15, 32, 64, 96, 128, 160, 192, 240, 256}
        | set(range(args.step, args.max_rows + 1, args.step))
        | {bs * 15 for bs in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256) if bs * 15 <= args.max_rows}
    )

    scale_csv = args.out_dir / "rows_scaling.csv"
    with scale_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "rows", "plain_argmax_ms", "torch_conf_ms", "fused_conf_ms",
            "torch_tax_pct", "fused_tax_pct", "speedup_fused_vs_torch", "tax_eliminated_pct", "gpu",
        ])
        for r in row_grid:
            t_arg, t_torch, t_fused = _bench_t0_triple(
                max_hidden[:r], weight_qwen, chunk=min(r, args.chunk), warmup=args.warmup, iters=args.iters
            )
            torch_tax = max(0.0, t_torch - t_arg)
            fused_tax = max(0.0, t_fused - t_arg)
            elim = 100.0 * (1.0 - fused_tax / torch_tax) if torch_tax > 1e-6 else 100.0
            w.writerow([
                r, f"{t_arg:.4f}", f"{t_torch:.4f}", f"{t_fused:.4f}",
                f"{100.0 * torch_tax / max(t_arg, 1e-6):.2f}",
                f"{100.0 * fused_tax / max(t_arg, 1e-6):.2f}",
                f"{t_torch / max(t_fused, 1e-6):.4f}",
                f"{elim:.2f}",
                gpu_name,
            ])
    print(f"Wrote {scale_csv} ({len(row_grid)} row points)")

    # ------------------------------------------------------------------
    # Part B: Generality across vocab sizes, temperatures, and DFlash2
    # ------------------------------------------------------------------
    gen_rows = args.max_rows
    gen_hidden = max_hidden[:gen_rows]

    specs = [
        ("v32k_t0", "Llama-2\n(32K)", 32000, "t0"),
        ("v128k_t0", "Llama-3.1\n(128K)", 128256, "t0"),
        ("v152k_t0", "Qwen3\n(152K, T=0)", 151936, "t0"),
        ("v152k_temp", "Qwen3\n(152K, T>0)", 151936, "temp"),
        ("v152k_dflash2", "DFlash2\n(152K, TopK)", 151936, "dflash2"),
        ("v256k_t0", "Qwen3.5/Gemma\n(256K)", 256000, "t0"),
    ]

    weight_cache: dict[int, torch.Tensor] = {qwen_v: weight_qwen}
    gen_csv = args.out_dir / "generality.csv"
    with gen_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "case_id", "label", "vocab_size", "mode", "rows",
            "ref_no_conf_ms", "torch_conf_ms", "fused_conf_ms",
            "speedup_fused_vs_torch", "torch_tax_pct", "fused_tax_pct", "gpu",
        ])
        for cid, lbl, vocab, mode in specs:
            if vocab not in weight_cache:
                # Free prior non-Qwen cache weights to keep VRAM footprint tiny on A10
                for k in list(weight_cache.keys()):
                    if k != qwen_v:
                        del weight_cache[k]
                torch.cuda.empty_cache()
                weight_cache[vocab] = torch.randn(
                    (vocab, args.hidden_size), dtype=torch.bfloat16, device=device
                ) * 0.02
            W = weight_cache[vocab]
            if mode == "t0":
                t_ref, t_torch, t_fused = _bench_t0_triple(
                    gen_hidden, W, chunk=args.chunk, warmup=args.warmup, iters=args.iters
                )
            elif mode == "temp":
                t_ref, t_torch, t_fused = _bench_tempered(
                    gen_hidden, W, chunk=args.chunk, warmup=args.warmup, iters=args.iters
                )
            elif mode == "dflash2":
                t_ref, t_torch, t_fused = _bench_dflash2_topk_lse(
                    gen_hidden, W, chunk=args.chunk, top_k=16, warmup=args.warmup, iters=args.iters
                )
            else:
                raise ValueError(mode)

            spd = t_torch / max(t_fused, 1e-6)
            t_tax = 100.0 * max(0.0, t_torch - t_ref) / max(t_ref, 1e-6)
            f_tax = 100.0 * max(0.0, t_fused - t_ref) / max(t_ref, 1e-6)
            w.writerow([
                cid, lbl.replace("\n", " "), vocab, mode, gen_rows,
                f"{t_ref:.4f}", f"{t_torch:.4f}", f"{t_fused:.4f}",
                f"{spd:.4f}", f"{t_tax:.2f}", f"{f_tax:.2f}", gpu_name,
            ])
            print(
                f"  [{cid:13s}] ref={t_ref:6.2f}ms  torch={t_torch:6.2f}ms (+{t_tax:4.1f}%)  "
                f"fused={t_fused:6.2f}ms (+{f_tax:4.1f}%)  speedup={spd:.2f}x"
            )
    print(f"Wrote {gen_csv}")

    meta = dict(
        git_head=_git_head(),
        gpu=gpu_name,
        hidden_size=args.hidden_size,
        max_rows=args.max_rows,
        chunk=args.chunk,
        warmup=args.warmup,
        iters=args.iters,
    )
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
