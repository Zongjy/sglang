#!/usr/bin/env python3
"""MB-4 Microbenchmark: Online (R, K) scheduler latency scaling (Naive Python loop vs Vectorized GPU)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import torch

from sglang.srt.speculative.block_cut.online_rk import (
    compute_stage1_plan_from_avg_len,
    extract_repair_plateaus,
    select_online_rk_exact,
)


def _select_rk_naive_loop(
    a_vals: torch.Tensor,
    b_vals: torch.Tensor,
    bs: int,
    p_eval: int,
    u_cnt: int,
    r_candidates: list[tuple[int, int, float]],
    verify_grid: list[tuple[int, float, float]],
    head_p_ms: float,
    *,
    paired: bool = True,
    draft_base_ms: float = 20.0,
) -> tuple[int, int, int]:
    """Unvectorized per-k Python loop baseline (for speedup microbenchmark)."""
    device = a_vals.device
    n_total = p_eval + u_cnt
    a_valid = a_vals[:p_eval].clamp_min(0.0).float()
    b_valid = b_vals[:u_cnt].clamp_min(0.0).float()
    zero = torch.zeros(1, dtype=torch.float32, device=device)
    a_pref = torch.cat([zero, a_valid.cumsum(0)])
    b_pref = torch.cat([zero, b_valid.cumsum(0)])
    a_pad = torch.zeros(n_total, dtype=torch.float32, device=device)
    a_pad[:p_eval].copy_(a_valid)

    eff_r_t = torch.tensor([c[0] for c in r_candidates], dtype=torch.long, device=device)
    r_ms_t = torch.tensor([c[2] for c in r_candidates], dtype=torch.float32, device=device)
    v_ms_t = torch.tensor([v[1] for v in verify_grid], dtype=torch.float32, device=device)
    ov_t = torch.tensor([v[2] for v in verify_grid], dtype=torch.float32, device=device)
    max_eff_r = max((c[0] for c in r_candidates), default=0)
    arange_r = torch.arange(max_eff_r, dtype=torch.long, device=device)

    exp_mat = torch.empty((len(verify_grid), len(r_candidates)), dtype=torch.float32, device=device)
    for ki, (k, _, _) in enumerate(verify_grid):
        k_int = max(0, min(int(k), n_total))
        if k_int == 0:
            exp_mat[ki].fill_(float(bs))
            continue
        all_gain = float(bs) + a_pref[p_eval] + b_pref.index_select(0, eff_r_t)
        m_lim = min(max_eff_r, k_int)
        weak_idx = (k_int - 1) - arange_r[:m_lim]
        swaps = (b_valid[:m_lim] - a_pad.index_select(0, weak_idx)).clamp_min(0.0)
        swap_pref = torch.cat([zero, swaps.cumsum(0)])
        swap_gain = float(bs) + a_pref[min(k_int, p_eval)] + swap_pref.index_select(0, eff_r_t.clamp_max(m_lim))
        exp_mat[ki] = torch.where(k_int >= (p_eval + eff_r_t), all_gain, swap_gain)

    draft_ms_t = draft_base_ms + head_p_ms + r_ms_t
    cycle_ms = torch.maximum(v_ms_t[:, None], draft_ms_t[None, :] + ov_t[:, None]) if paired else (v_ms_t[:, None] + draft_ms_t[None, :])
    flat_best = int((exp_mat / cycle_ms).reshape(-1).argmax().item())
    bi, ri = flat_best // len(r_candidates), flat_best % len(r_candidates)
    return r_candidates[ri][0], r_candidates[ri][1], verify_grid[bi][0]


def main() -> None:
    parser = argparse.ArgumentParser(description="MB-4: Online (R, K) search latency microbenchmark")
    parser.add_argument("--batch-sizes", type=str, default="16,32,64,128,192,256")
    parser.add_argument("--depth", type=int, default=15)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]

    torch.manual_seed(0)
    rows_out = []
    for bs in batch_sizes:
        n = bs * args.depth
        caps = list(range(32, max(64, n + 1), 32))
        head_ms = {c: 0.7 + 0.015 * c for c in caps}
        avg_cpu = torch.full((bs,), 4.0)
        lim_cpu = torch.full((bs,), args.depth, dtype=torch.long)
        conf = torch.rand((bs, args.depth), device=device)

        cap_p, s1_cpu, _, p_eval = compute_stage1_plan_from_avg_len(
            avg_cpu, lim_cpu, caps, head_ms, depth=args.depth, dense_cap=n, dense_guard=False
        )
        s1_mask = s1_cpu.to(device)
        surv = torch.cumprod(conf, dim=1)
        a_vals = surv.masked_fill(~s1_mask, -1.0).flatten().sort(descending=True).values
        b_vals, _ = surv.masked_fill(s1_mask, -1.0).T.contiguous().flatten().sort(descending=True, stable=True)
        u_cnt = n - p_eval
        r_cands = extract_repair_plateaus(head_ms, caps, u_cnt, rel_tol=0.05, max_points=8)
        step_k = max(32, n // 24)
        v_grid = [(k, 25.0 + 0.03 * k, 1.0) for k in range(step_k, n + 1, step_k)]

        # Warmup
        for _ in range(5):
            compute_stage1_plan_from_avg_len(avg_cpu, lim_cpu, caps, head_ms, depth=args.depth, dense_cap=n, dense_guard=False)
            select_online_rk_exact(a_vals, b_vals, bs, p_eval, u_cnt, r_cands, v_grid, head_ms[cap_p], paired=True, draft_base_ms=20.0)
            _select_rk_naive_loop(a_vals, b_vals, bs, p_eval, u_cnt, r_cands, v_grid, head_ms[cap_p], paired=True, draft_base_ms=20.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            compute_stage1_plan_from_avg_len(avg_cpu, lim_cpu, caps, head_ms, depth=args.depth, dense_cap=n, dense_guard=False)
        t1 = time.perf_counter()

        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(args.iters):
            select_online_rk_exact(a_vals, b_vals, bs, p_eval, u_cnt, r_cands, v_grid, head_ms[cap_p], paired=True, draft_base_ms=20.0)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        for _ in range(args.iters):
            _select_rk_naive_loop(a_vals, b_vals, bs, p_eval, u_cnt, r_cands, v_grid, head_ms[cap_p], paired=True, draft_base_ms=20.0)
        torch.cuda.synchronize()
        t5 = time.perf_counter()

        s1_ms = (t1 - t0) * 1000.0 / args.iters
        vec_ms = (t3 - t2) * 1000.0 / args.iters
        naive_ms = (t5 - t4) * 1000.0 / args.iters
        rows_out.append([
            bs, len(v_grid), len(r_cands), f"{s1_ms:.4f}", f"{vec_ms:.4f}",
            f"{naive_ms:.4f}", f"{naive_ms / max(vec_ms, 1e-6):.2f}", gpu_name,
        ])
        print(f"bs={bs:>3} grid={len(v_grid)}x{len(r_cands)} s1_cpu={s1_ms:.3f}ms vec_gpu={vec_ms:.3f}ms naive_loop={naive_ms:.3f}ms ({naive_ms/vec_ms:.1f}x)")

    with args.out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch_size", "num_k", "num_r", "stage1_plan_cpu_ms", "select_rk_vec_ms", "select_rk_naive_ms", "speedup", "gpu"])
        w.writerows(rows_out)
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
