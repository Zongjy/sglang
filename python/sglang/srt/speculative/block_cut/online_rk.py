"""Unified training-free Online Two-Stage Draft-Cut (V2-Online) for Serial SD and Cross-Batch PSD.

Algorithm:
  Stage 1 (Pilot):
    - Per-request base length p_i = clip(ceil(avg_accepted_len_last_t), 1, limit_i).
    - Snap sum(p_i) up to the smallest captured LM-Head CUDA graph bucket cap_P.
    - Dense fallback guard: if cap_P >= dense_cap or head_ms[cap_P] + head_ms[min_R] >= head_ms[dense_cap],
      execute single-pass dense LM-Head instead.
    - Free-slot packing: fill any paid-for spare slots (min(cap_P, legal_total) - sum(p_i))
      using geometric retention priority p_est_i^(j+1) where p_est_i = avg_len_i / (avg_len_i + 1),
      guaranteed prefix-closed at 0.00 ms extra GPU latency.
  Stage 2 (Online Joint (R, K) Repair):
    - Impute uncomputed positions j >= p_i using Stage-1 mean confidence per request.
    - Compute survival scores S = cumprod(conf); sort Stage-1 real survival scores a_(1) >= ... >= a_(P)
      and uncomputed estimated survival scores b_(1) >= ... >= b_(U) (depth-major tie-break -> prefix-closed).
    - Evaluate exact closed-form swap-gain objective in a single vectorized GPU pass over
      (R in {0} U GPU-wave head plateaus, K in verify buckets):
        * Serial SD:       cycle_ms = v_ms(K) + draft_base_ms + head_ms(cap_P) + head_ms(R)
        * Cross-Batch PSD: cycle_ms = max(v_ms(K), draft_base_ms + head_ms(cap_P) + head_ms(R) + ov_delta(K))
    - If R* > 0, project top-R* uncomputed positions via captured LM-Head graph cap_R*; else skip Stage 2.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Callable, Optional

import torch
import torch.nn.functional as F

def extract_head_plateaus(head_ms_map, *, max_rows, rel_tol=0.08, max_points=8):
    """Extract non-dominated plateau tops from a profiled {rows: ms} LM-head map.

    Any smaller row count whose measured latency stays within `rel_tol` of a
    larger row count is Pareto-dominated (strictly less information at the same
    GPU wave latency) and merged into the plateau right endpoint.
    """
    pts = sorted(
        (int(r), float(ms))
        for r, ms in (head_ms_map or {}).items()
        if 0 < int(r) <= int(max_rows) and float(ms) > 0.0
    )
    if not pts:
        return []

    def _merge(tol):
        out = []
        anchor_ms = pts[0][1]
        best_r, best_ms = pts[0]
        for r, ms in pts[1:]:
            if ms <= anchor_ms * (1.0 + tol):
                best_r, best_ms = r, ms
            else:
                out.append((best_r, best_ms))
                anchor_ms = ms
                best_r, best_ms = r, ms
        out.append((best_r, best_ms))
        return out

    tol = float(rel_tol)
    plateaus = _merge(tol)
    while len(plateaus) > max_points and tol < 0.50:
        tol = min(0.50, tol * 1.35 + 0.02)
        plateaus = _merge(tol)
    if len(plateaus) > max_points:
        step = (len(plateaus) - 1) / max(1, max_points - 1)
        idxs = sorted({int(round(i * step)) for i in range(max_points)})
        plateaus = [plateaus[i] for i in idxs]
    return plateaus



def _snap_capacity(capacities: list[int], rows: int) -> Optional[int]:
    if not capacities or rows <= 0:
        return None
    idx = bisect_left(capacities, int(rows))
    if idx >= len(capacities):
        return None
    return int(capacities[idx])


def compute_stage1_plan_from_avg_len(
    avg_len: torch.Tensor,
    limits: torch.Tensor,
    capacities: list[int],
    head_ms: Optional[dict[int, float]],
    *,
    depth: int,
    dense_cap: Optional[int] = None,
    dense_head_ms: Optional[float] = None,
    pack_free_slots: bool = True,
    dense_guard: bool = True,
) -> tuple[int, Optional[torch.Tensor], int, int]:
    """Build Stage-1 bucket capacity and prefix-closed boolean mask from recent-t avg accepted lengths.

    Runs the tiny [bs, depth] arithmetic on CPU when inputs are on CPU (zero GPU sync!),
    or cleanly on the input device when inputs are already on GPU.
    """
    bs = int(limits.shape[0])
    device = limits.device
    if bs <= 0 or depth <= 0 or not capacities:
        return 0, None, 0, 0

    depths = torch.arange(depth, device=device)
    legal_mask = depths[None, :] < limits[:, None]
    legal_total = int(legal_mask.sum().item())
    if legal_total <= 0:
        return 0, None, 0, 0

    has_hist = avg_len >= 0.0
    if not bool(has_hist.any().item()):
        return 0, None, legal_total, legal_total

    known_mean = avg_len[has_hist].mean().clamp_min(0.0)
    eff_avg = torch.where(has_hist, avg_len.clamp_min(0.0), known_mean)

    base_len = torch.ceil(eff_avg).long().clamp_min(1)
    base_len = torch.minimum(base_len, limits.long())
    base_len = torch.where(limits > 0, base_len, torch.zeros_like(base_len))

    stage1_mask = depths[None, :] < base_len[:, None]
    p_raw = int(stage1_mask.sum().item())

    if p_raw <= 0 or p_raw >= legal_total:
        return 0, None, legal_total, legal_total

    cap_p = _snap_capacity(capacities, p_raw)
    if cap_p is None:
        return 0, None, legal_total, legal_total

    ref_dense_cap = int(dense_cap) if dense_cap is not None else (bs * depth)
    if cap_p >= ref_dense_cap:
        return 0, None, legal_total, legal_total

    if dense_guard and head_ms:
        p_ms = float(head_ms.get(cap_p, 0.0))
        min_r_cap = int(capacities[0])
        min_r_ms = float(head_ms.get(min_r_cap, 0.0))
        if dense_head_ms is not None and dense_head_ms > 0.0:
            d_ms = float(dense_head_ms)
        else:
            d_cap_key = _snap_capacity(sorted(head_ms), ref_dense_cap)
            d_ms = float(head_ms[d_cap_key]) if d_cap_key is not None else float(head_ms[max(head_ms)])
        if p_ms > 0.0 and min_r_ms > 0.0 and d_ms > 0.0 and (p_ms + min_r_ms) >= d_ms:
            return 0, None, legal_total, legal_total

    p_eval = p_raw
    if pack_free_slots:
        spare = min(cap_p, legal_total) - p_raw
        if spare > 0:
            p_est = (eff_avg / (eff_avg + 1.0)).clamp(1e-4, 0.999)
            col = (depths + 1).to(torch.float32)
            prio = p_est[:, None].pow(col[None, :])
            rem_mask = legal_mask & (~stage1_mask)
            prio = prio.masked_fill(~rem_mask, -1.0)
            vals, order = prio.T.contiguous().flatten().sort(descending=True, stable=True)
            take = (torch.arange(bs * depth, device=device) < spare) & (vals >= 0.0)
            extra_dm = torch.zeros_like(take).scatter_(0, order, take)
            extra_mask = extra_dm.view(depth, bs).T
            stage1_mask = stage1_mask | extra_mask
            p_eval = int(stage1_mask.sum().item())
            if p_eval >= legal_total:
                return 0, None, legal_total, legal_total

    return int(cap_p), stage1_mask.contiguous(), int(p_raw), int(p_eval)


def extract_repair_plateaus(
    head_ms: Optional[dict[int, float]],
    capacities: list[int],
    u_cnt: int,
    *,
    rel_tol: float = 0.05,
    max_points: int = 8,
) -> list[tuple[int, int, float]]:
    """Build candidate Stage-2 (eff_r, cap_r, head_r_ms) list from GPU-wave LM-Head plateaus."""
    r_candidates: list[tuple[int, int, float]] = [(0, 0, 0.0)]
    if u_cnt <= 0 or not capacities or not head_ms:
        return r_candidates

    max_u_cap = _snap_capacity(capacities, u_cnt)
    if max_u_cap is None:
        max_u_cap = int(capacities[-1])

    plats = extract_head_plateaus(
        head_ms, max_rows=max_u_cap, rel_tol=rel_tol, max_points=max_points
    )
    seen_eff = {0}
    for cap, ms in plats:
        cap_int = int(cap)
        eff_r = min(cap_int, int(u_cnt))
        if eff_r > 0 and eff_r not in seen_eff and cap_int in head_ms:
            seen_eff.add(eff_r)
            r_candidates.append((eff_r, cap_int, float(ms)))
    return r_candidates


def select_online_rk_exact(
    a_vals: torch.Tensor,
    b_vals: torch.Tensor,
    bs: int,
    p_eval: int,
    u_cnt: int,
    r_candidates: list[tuple[int, int, float]],
    verify_grid: list[tuple[int, float, float]],
    head_p_ms: float,
    *,
    paired: bool = False,
    draft_base_ms: float = 0.0,
    peer_verify_ms: Optional[float] = None,
    peer_draft_ms: Optional[float] = None,
) -> tuple[int, int, int]:
    """Fully vectorized exact closed-form swap-gain grid search over (R, K) (~0.15 ms on GPU)."""
    device = a_vals.device
    n_total = int(p_eval) + int(u_cnt)
    num_k = len(verify_grid)
    num_r = len(r_candidates)
    if num_k == 0 or num_r == 0 or n_total <= 0:
        return 0, 0, 0

    a_valid = a_vals[:p_eval].clamp_min(0.0).float()
    b_valid = b_vals[:u_cnt].clamp_min(0.0).float()

    zero1 = torch.zeros(1, dtype=torch.float32, device=device)
    a_pref = torch.cat([zero1, a_valid.cumsum(0)])
    b_pref = torch.cat([zero1, b_valid.cumsum(0)])

    a_pad = torch.zeros(n_total, dtype=torch.float32, device=device)
    if p_eval > 0:
        a_pad[:p_eval].copy_(a_valid)

    k_list = [max(0, min(int(k), n_total)) for k, _, _ in verify_grid]
    k_t = torch.tensor(k_list, dtype=torch.long, device=device)
    v_ms_t = torch.tensor([float(v) for _, v, _ in verify_grid], dtype=torch.float32, device=device)
    ov_t = torch.tensor([float(ov) for _, _, ov in verify_grid], dtype=torch.float32, device=device)

    eff_r_t = torch.tensor([int(c[0]) for c in r_candidates], dtype=torch.long, device=device)
    r_ms_t = torch.tensor([float(c[2]) for c in r_candidates], dtype=torch.float32, device=device)

    max_eff_r = max((int(c[0]) for c in r_candidates), default=0)
    bs_f = float(bs)

    # Branch 1: k >= p_eval + eff_r -> all p_eval + eff_r tokens enter top-k.
    all_gain = bs_f + a_pref[p_eval] + b_pref.index_select(0, eff_r_t)[None, :]

    # Branch 2: k < p_eval + eff_r -> single vectorized [num_k, max_eff_r] swap-gain table.
    base_a = a_pref.index_select(0, k_t.clamp_max(p_eval))[:, None]
    if max_eff_r > 0:
        m_idx = torch.arange(max_eff_r, dtype=torch.long, device=device)
        weak_idx = k_t[:, None] - 1 - m_idx[None, :]
        valid_m = weak_idx >= 0
        a_weak = a_pad[weak_idx.clamp(0, n_total - 1)]
        swaps = torch.where(
            valid_m, (b_valid[:max_eff_r][None, :] - a_weak).clamp_min(0.0), 0.0
        )
        zeros_col = torch.zeros((num_k, 1), dtype=torch.float32, device=device)
        swap_pref = torch.cat([zeros_col, swaps.cumsum(dim=1)], dim=1)
        r_clamped = torch.minimum(eff_r_t[None, :], k_t[:, None]).clamp_max(max_eff_r)
        swap_gain = bs_f + base_a + swap_pref.gather(1, r_clamped)
    else:
        swap_gain = bs_f + base_a.expand(num_k, num_r)

    full_branch = k_t[:, None] >= (p_eval + eff_r_t[None, :])
    exp_mat = torch.where(full_branch, all_gain, swap_gain)
    exp_mat = torch.where(k_t[:, None] == 0, torch.full_like(exp_mat, bs_f), exp_mat)

    draft_ms_t = float(draft_base_ms) + float(head_p_ms) + r_ms_t
    if paired:
        if peer_verify_ms is not None and peer_verify_ms > 0.0:
            cur_half = torch.maximum(
                torch.full_like(draft_ms_t, float(peer_verify_ms)),
                draft_ms_t,
            )[None, :]
            if peer_draft_ms is not None and peer_draft_ms > 0.0:
                next_draft = torch.full(
                    (1, num_r), float(peer_draft_ms), dtype=torch.float32, device=device
                )
            else:
                next_draft = draft_ms_t[None, :]
            next_half = torch.maximum(v_ms_t[:, None], next_draft + ov_t[:, None])
            cycle_ms = (0.5 * (cur_half + next_half)).clamp_min(1e-4)
            free_draft = (draft_ms_t[None, :] <= float(peer_verify_ms)).expand(num_k, num_r)
        else:
            cycle_ms = torch.maximum(
                v_ms_t[:, None], draft_ms_t[None, :] + ov_t[:, None]
            ).clamp_min(1e-4)
            free_draft = (draft_ms_t[None, :] + ov_t[:, None]) <= v_ms_t[:, None]
        tie = torch.where(free_draft, 1e-6 * eff_r_t[None, :].float(), -1e-6 * r_ms_t[None, :])
    else:
        cycle_ms = (v_ms_t[:, None] + draft_ms_t[None, :]).clamp_min(1e-4)
        tie = -1e-6 * r_ms_t[None, :]
    tps = exp_mat / cycle_ms + tie
    flat_best = int(tps.reshape(-1).argmax().item())
    best_ki = flat_best // num_r
    best_ri = flat_best % num_r
    best_eff_r, best_cap_r, _ = r_candidates[best_ri]
    return int(best_eff_r), int(best_cap_r), int(k_list[best_ki])


def project_online_draft_cut(
    hidden: torch.Tensor,
    project: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    limits: torch.Tensor,
    stage1_mask: torch.Tensor,
    cap_p: int,
    capacities: list[int],
    head_ms: Optional[dict[int, float]],
    verify_grid: list[tuple[int, float, float]],
    *,
    p_eval: Optional[int] = None,
    legal_total: Optional[int] = None,
    paired: bool = False,
    draft_base_ms: float = 0.0,
    peer_verify_ms: Optional[float] = None,
    peer_draft_ms: Optional[float] = None,
    impute: str = "mean",
    plateau_tol: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Execute zero-sync Stage-1 + fast vectorized Stage-2 projection for independent block drafters."""
    batch, depth, width = hidden.shape
    device = hidden.device
    count = batch * depth
    flat = F.pad(hidden.reshape(count, width), (0, 0, 0, 1))
    ids = torch.zeros(count + 1, device=device, dtype=torch.int64)
    confidence = torch.full((count + 1,), -1.0, device=device, dtype=torch.float32)
    observed = confidence[:count].view(batch, depth)
    legal = torch.arange(depth, device=device)[None, :] < limits[:, None]

    # Zero-sync Stage-1 compaction via topk (identical to project_bounded_draft_cut)
    valid1, rows1 = stage1_mask.flatten().int().topk(cap_p, sorted=False)
    rows1 = torch.where(valid1.bool(), rows1, count)
    toks1, scores1 = project(flat.index_select(0, rows1))
    ids.index_copy_(0, rows1, toks1)
    confidence.index_copy_(0, rows1, scores1)

    p_eval_int = int(p_eval) if p_eval is not None else int(stage1_mask.sum().item())
    legal_tot_int = int(legal_total) if legal_total is not None else int(legal.sum().item())
    u_cnt = max(0, legal_tot_int - p_eval_int)

    cap_r = 0
    repair_mask = torch.zeros_like(stage1_mask)
    if u_cnt > 0 and verify_grid:
        s1_lens = stage1_mask.sum(dim=1)
        if impute == "boundary":
            last_idx = (s1_lens - 1).clamp_min(0)
            fill_c = observed.gather(1, last_idx[:, None]).squeeze(1).clamp(0.0, 1.0)
        else:
            s1_sum = (observed.clamp_min(0.0) * stage1_mask.float()).sum(dim=1)
            fill_c = (s1_sum / s1_lens.float().clamp_min(1.0)).clamp(0.0, 1.0)
        fill_c = torch.where(s1_lens > 0, fill_c, torch.zeros_like(fill_c))

        est_conf = torch.where(
            stage1_mask, observed.clamp(0.0, 1.0), fill_c[:, None].expand(batch, depth)
        )
        est_conf = est_conf.masked_fill(~legal, 0.0)
        est_surv = torch.cumprod(est_conf.to(torch.float32), dim=1)

        # Sort Stage-1 real survival scores without boolean-index sync: mask non-Stage-1 to -1
        a_vals = est_surv.masked_fill(~stage1_mask, -1.0).flatten().sort(descending=True).values
        rem_mask = legal & (~stage1_mask)
        b_scores = est_surv.masked_fill(~rem_mask, -1.0)
        b_vals, b_order = b_scores.T.contiguous().flatten().sort(descending=True, stable=True)

        head_p_ms = float(head_ms.get(cap_p, 0.0)) if head_ms else 0.0
        r_candidates = extract_repair_plateaus(
            head_ms, capacities, u_cnt, rel_tol=plateau_tol, max_points=8
        )
        best_eff_r, best_cap_r, _ = select_online_rk_exact(
            a_vals=a_vals,
            b_vals=b_vals,
            bs=batch,
            p_eval=p_eval_int,
            u_cnt=u_cnt,
            r_candidates=r_candidates,
            verify_grid=verify_grid,
            head_p_ms=head_p_ms,
            paired=paired,
            draft_base_ms=draft_base_ms,
            peer_verify_ms=peer_verify_ms,
            peer_draft_ms=peer_draft_ms,
        )
        if best_cap_r > 0 and best_eff_r > 0:
            cap_r = best_cap_r
            chosen_dm = b_order[:best_eff_r]
            row_major = chosen_dm.remainder(batch) * depth + chosen_dm.div(batch, rounding_mode="floor")
            if best_eff_r < cap_r:
                pad = torch.full((cap_r - best_eff_r,), count, dtype=torch.int64, device=device)
                rows2 = torch.cat([row_major, pad], dim=0)
            else:
                rows2 = row_major[:cap_r]
            toks2, scores2 = project(flat.index_select(0, rows2))
            ids.index_copy_(0, rows2, toks2)
            confidence.index_copy_(0, rows2, scores2)
            repair_mask.reshape(-1).index_fill_(0, row_major, True)

    lengths = (observed >= 0).sum(dim=1)
    repairs = repair_mask.sum(dim=1)
    return (
        ids[:count].view(batch, depth),
        observed.clamp_min(0.0),
        lengths,
        repairs,
        int(cap_p),
        int(cap_r),
    )
