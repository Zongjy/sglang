import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_accept_bonus_contig_kernel(
    candidates_ptr,
    target_top1_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    prefix_lens_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    target_row_stride,
    accept_stride,
    commit_stride,
    bonus_stride,
    out_tokens_row_stride,
    prefix_lens_stride,
    new_seq_lens_stride,
    block_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_mask = cols < (block_size - 1)

    candidate_row_ptr = candidates_ptr + row * candidates_row_stride
    target_row_ptr = target_top1_ptr + row * target_row_stride
    candidate_tail = tl.load(candidate_row_ptr + cols + 1, mask=draft_mask, other=0)

    accept_len = tl.full((), 0, tl.int32)
    prefix_live = tl.full((), 1, tl.int32)
    for col in range(BLOCK_SIZE - 1):
        in_range = col < (block_size - 1)
        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)
        target_id = tl.load(target_row_ptr + col, mask=in_range, other=0)
        match_i32 = (candidate_id == target_id).to(tl.int32)
        keep = in_range & (prefix_live != 0) & (match_i32 != 0)
        accept_len += keep.to(tl.int32)
        prefix_live = tl.where(in_range, prefix_live & match_i32, prefix_live)

    commit_len = accept_len + 1
    bonus_id = tl.load(target_row_ptr + accept_len.to(tl.int64))
    new_seq_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride) + commit_len

    tl.store(accept_lens_out_ptr + row * accept_stride, accept_len)
    tl.store(commit_lens_out_ptr + row * commit_stride, commit_len)
    tl.store(bonus_ids_out_ptr + row * bonus_stride, bonus_id)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, new_seq_len)

    out_val = tl.where(draft_mask, candidate_tail, 0)
    out_val = tl.where(cols == accept_len, bonus_id, out_val)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols, out_val, mask=row_mask
    )


def _pick_num_warps(block_size: int) -> int:
    if block_size <= 16:
        return 1
    if block_size <= 32:
        return 2
    if block_size <= 64:
        return 4
    return 8


def _is_row_major_contiguous_2d(x: torch.Tensor) -> bool:
    return x.ndim == 2 and x.is_contiguous()


def _compute_dflash_accept_bonus_triton_unchecked(
    candidates: torch.Tensor,
    target_top1: torch.Tensor,
    accept_lens_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    bonus_ids_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    prefix_lens: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    batch_size, block_size = candidates.shape
    if batch_size == 0:
        return

    if not _is_row_major_contiguous_2d(candidates):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous candidates.")
    if not _is_row_major_contiguous_2d(target_top1):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous target_top1.")
    if not _is_row_major_contiguous_2d(out_tokens_out):
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous out_tokens_out."
        )
    if not accept_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous accept_lens_out."
        )
    if not commit_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous commit_lens_out."
        )
    if not bonus_ids_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous bonus_ids_out."
        )
    if prefix_lens.ndim != 1:
        raise ValueError("DFLASH Triton accept_bonus requires 1D prefix_lens.")
    if not new_seq_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous new_seq_lens_out."
        )

    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _dflash_accept_bonus_contig_kernel[(batch_size,)](
        candidates,
        target_top1,
        accept_lens_out,
        commit_lens_out,
        bonus_ids_out,
        out_tokens_out,
        prefix_lens,
        new_seq_lens_out,
        candidates.stride(0),
        target_top1.stride(0),
        accept_lens_out.stride(0),
        commit_lens_out.stride(0),
        bonus_ids_out.stride(0),
        out_tokens_out.stride(0),
        prefix_lens.stride(0),
        new_seq_lens_out.stride(0),
        block_size,
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _prepare_dflash_draft_block_contig_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    bonus_tokens_stride,
    prefix_lens_stride,
    req_pool_indices_stride,
    req_to_token_row_stride,
    block_ids_row_stride,
    positions_row_stride,
    cache_loc_row_stride,
    req_to_token_width,
    block_size,
    mask_token_id,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size

    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    req_idx = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride)

    logical_pos = prefix_len.to(tl.int64) + cols
    valid = row_mask & (logical_pos < req_to_token_width)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_row_stride
    slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)

    block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
    block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
    tl.store(
        block_ids_out_ptr + row * block_ids_row_stride + cols, block_ids, mask=row_mask
    )
    tl.store(
        positions_out_ptr + row * positions_row_stride + cols,
        logical_pos,
        mask=row_mask,
    )
    tl.store(
        cache_loc_out_ptr + row * cache_loc_row_stride + cols,
        slot_ids.to(tl.int64),
        mask=row_mask,
    )


def _prepare_dflash_draft_block_unchecked(
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
) -> None:
    batch_size = int(bonus_tokens.numel())
    if batch_size == 0:
        return

    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError("DFLASH Triton prepare_block requires row-major req_to_token.")
    if not _is_row_major_contiguous_2d(block_ids_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous block_ids_out."
        )
    if not _is_row_major_contiguous_2d(positions_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous positions_out."
        )
    if not _is_row_major_contiguous_2d(cache_loc_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous cache_loc_out."
        )

    block_size = int(block_ids_out.shape[1])
    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _prepare_dflash_draft_block_contig_kernel[(batch_size,)](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        block_ids_out.stride(0),
        positions_out.stride(0),
        cache_loc_out.stride(0),
        int(req_to_token.shape[1]),
        block_size,
        int(mask_token_id),
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):
    """One program per request: a slot's K scores stay in registers and the walk is a
    loop, so the slot-to-slot dependency costs nothing instead of one kernel each."""
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    temperature = tl.load(temperatures_ptr + row)
    greedy = tl.load(greedy_ptr + row) != 0
    previous = 0
    for slot in range(slots):
        base = (row * slots + slot) * top_k
        scores = tl.load(scores_ptr + (base + previous) * top_k + offsets).to(
            tl.float32
        )
        if greedy:
            best = tl.max(scores, axis=0)
            index = tl.min(tl.where(scores == best, offsets, top_k), axis=0)
            probabilities = tl.where(offsets == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
            probabilities = exponentials / tl.sum(exponentials, axis=0)
            uniform = tl.load(uniforms_ptr + row * slots + slot)
            index = tl.sum(
                tl.where(uniform >= tl.cumsum(probabilities, axis=0), 1, 0), axis=0
            )
            index = tl.minimum(index, top_k - 1)
        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))
        previous = index


def selector_walk_triton(
    *,
    candidate_ids,
    scores,
    uniforms,
    temperatures,
    greedy_mask,
):
    batch, slots, top_k = candidate_ids.shape
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
    q_rows = torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )
    _selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens,
        q_rows,
        slots=slots,
        top_k=top_k,
        num_warps=1,
    )
    return tokens, q_rows



@triton.jit
def _online_lse_kernel(
    logits_ptr,
    lse_out_ptr,
    row_stride,
    vocab_size,
    mult,
    softcap,
    HAS_MULT: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_base = logits_ptr + row * row_stride
    m = -float("inf")
    s = 0.0
    for v0 in range(0, vocab_size, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        x = tl.load(row_base + offs, mask=mask, other=-float("inf")).to(tl.float32)
        if HAS_MULT:
            x = x * mult
        if HAS_SOFTCAP:
            z = x / softcap
            az = tl.abs(z)
            e = tl.exp(-2.0 * az)
            tanh_z = tl.where(z >= 0.0, 1.0, -1.0) * (1.0 - e) / (1.0 + e)
            x = tl.where(mask, tanh_z * softcap, -float("inf"))
        tile_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, tile_max)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - new_m))
        tile_sum = tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
        s = s * alpha + tile_sum
        m = new_m
    tl.store(lse_out_ptr + row, m + tl.log(tl.maximum(s, 1e-30)))


def online_lse_triton(
    logits: torch.Tensor,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
) -> torch.Tensor:
    """Compute exact row-wise FP32 logsumexp without materializing an FP32 [N, V] copy."""
    n, v = logits.shape
    out = torch.empty((n,), dtype=torch.float32, device=logits.device)
    if n == 0:
        return out
    has_mult = float(output_multiplier) != 1.0
    has_cap = final_logit_softcapping is not None
    cap_val = float(final_logit_softcapping) if has_cap else 1.0
    _online_lse_kernel[(n,)](
        logits,
        out,
        int(logits.stride(0)),
        int(v),
        float(output_multiplier),
        cap_val,
        HAS_MULT=has_mult,
        HAS_SOFTCAP=has_cap,
        BLOCK_V=4096,
        num_warps=8,
    )
    return out


@triton.jit
def _ragged_selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    unary_ptr,
    lse_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    valid_mask_ptr,
    start_tokens_ptr,
    start_pos_ptr,
    tokens_ptr,
    conf_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    HAS_START: tl.constexpr,
):
    """Zero-sync ragged selector walk with pre-sample lossless confidence."""
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    k_mask = offsets < top_k
    temperature = tl.maximum(tl.load(temperatures_ptr + row).to(tl.float32), 1e-5)
    greedy = tl.load(greedy_ptr + row).to(tl.int32) != 0
    s_pos = tl.load(start_pos_ptr + row).to(tl.int32) if HAS_START else 0
    previous = 0
    pi = tl.where(offsets == 0, 1.0, 0.0)

    for slot in range(slots):
        cell_idx = row * slots + slot
        base = cell_idx * top_k
        is_valid = (
            (tl.load(valid_mask_ptr + cell_idx).to(tl.int32) != 0)
            if HAS_VALID_MASK
            else True
        )
        in_prefix = HAS_START and (slot < s_pos)
        conf_val = -1.0

        if is_valid:
            unary = tl.load(
                unary_ptr + base + offsets, mask=k_mask, other=-float("inf")
            ).to(tl.float32)
            lse = tl.load(lse_ptr + cell_idx).to(tl.float32)
            if greedy:
                g_scores = tl.load(
                    scores_ptr + (base + previous) * top_k + offsets,
                    mask=k_mask,
                    other=-float("inf"),
                ).to(tl.float32)
                g_best = tl.max(g_scores, axis=0)
                m = tl.maximum(g_best, lse)
                exp_s_sum = tl.sum(tl.where(k_mask, tl.exp(g_scores - m), 0.0), axis=0)
                exp_u_sum = tl.sum(tl.where(k_mask, tl.exp(unary - m), 0.0), axis=0)
                tail_mass = tl.maximum(0.0, tl.exp(lse - m) - exp_u_sum)
                conf_val = tl.minimum(
                    1.0,
                    tl.maximum(
                        0.0,
                        tl.exp(g_best - m) / tl.maximum(1e-30, exp_s_sum + tail_mass),
                    ),
                )
            else:
                conf_acc = 0.0
                next_pi = tl.zeros((BLOCK_K,), dtype=tl.float32)
                exp_u_ref = unary  # kept in registers across p
                if slot == 0:
                    s_0 = tl.load(
                        scores_ptr + base * top_k + offsets,
                        mask=k_mask,
                        other=-float("inf"),
                    ).to(tl.float32)
                    sc_0 = s_0 / temperature
                    exp_q0 = tl.where(k_mask, tl.exp(sc_0 - tl.max(sc_0, axis=0)), 0.0)
                    q_0 = exp_q0 / tl.maximum(1e-30, tl.sum(exp_q0, axis=0))
                    m0 = tl.maximum(tl.max(s_0, axis=0), lse)
                    exp_s0 = tl.where(k_mask, tl.exp(s_0 - m0), 0.0)
                    exp_u0 = tl.sum(tl.where(k_mask, tl.exp(exp_u_ref - m0), 0.0), axis=0)
                    tail0 = tl.maximum(0.0, tl.exp(lse - m0) - exp_u0)
                    p_cal0 = exp_s0 / tl.maximum(1e-30, tl.sum(exp_s0, axis=0) + tail0)
                    conf_acc = tl.sum(q_0 * p_cal0, axis=0)
                    next_pi = q_0
                else:
                    for p in range(top_k):
                        pi_p = tl.sum(tl.where(offsets == p, pi, 0.0), axis=0)
                        s_p = tl.load(
                            scores_ptr + (base + p) * top_k + offsets,
                            mask=k_mask,
                            other=-float("inf"),
                        ).to(tl.float32)
                        sc_p = s_p / temperature
                        exp_q = tl.where(k_mask, tl.exp(sc_p - tl.max(sc_p, axis=0)), 0.0)
                        q_p = exp_q / tl.maximum(1e-30, tl.sum(exp_q, axis=0))
                        mp = tl.maximum(tl.max(s_p, axis=0), lse)
                        exp_s = tl.where(k_mask, tl.exp(s_p - mp), 0.0)
                        exp_u = tl.sum(tl.where(k_mask, tl.exp(exp_u_ref - mp), 0.0), axis=0)
                        tail_p = tl.maximum(0.0, tl.exp(lse - mp) - exp_u)
                        p_cal = exp_s / tl.maximum(1e-30, tl.sum(exp_s, axis=0) + tail_p)
                        conf_acc += pi_p * tl.sum(q_p * p_cal, axis=0)
                        next_pi += pi_p * q_p
                conf_val = tl.minimum(1.0, tl.maximum(0.0, conf_acc))
                pi = next_pi

        if in_prefix:
            st_tok = tl.load(start_tokens_ptr + cell_idx)
            cands = tl.load(candidate_ptr + base + offsets, mask=k_mask, other=-1)
            matched = k_mask & (cands == st_tok)
            has_m = tl.max(matched.to(tl.int32), axis=0) != 0
            m_idx = tl.min(tl.where(matched, offsets, top_k), axis=0)
            previous = tl.where(has_m, m_idx, previous)
            if not is_valid:
                pi = tl.where(offsets == previous, 1.0, 0.0)
            tl.store(tokens_ptr + cell_idx, 0)
            tl.store(conf_ptr + cell_idx, -1.0)
            tl.store(q_ptr + base + offsets, 0.0, mask=k_mask)
        elif is_valid:
            scores = tl.load(
                scores_ptr + (base + previous) * top_k + offsets,
                mask=k_mask,
                other=-float("inf"),
            ).to(tl.float32)
            if greedy:
                best = tl.max(scores, axis=0)
                index = tl.min(
                    tl.where(k_mask & (scores == best), offsets, top_k), axis=0
                )
                probabilities = tl.where(offsets == index, 1.0, 0.0)
            else:
                scaled = scores / temperature
                exponentials = tl.where(
                    k_mask, tl.exp(scaled - tl.max(scaled, axis=0)), 0.0
                )
                probabilities = exponentials / tl.maximum(
                    1e-30, tl.sum(exponentials, axis=0)
                )
                uniform = tl.load(uniforms_ptr + cell_idx).to(tl.float32)
                index = tl.sum(
                    tl.where(
                        k_mask & (uniform >= tl.cumsum(probabilities, axis=0)), 1, 0
                    ),
                    axis=0,
                )
                index = tl.minimum(index, top_k - 1)
            chosen_tok = tl.load(candidate_ptr + base + index)
            tl.store(q_ptr + base + offsets, probabilities, mask=k_mask)
            tl.store(tokens_ptr + cell_idx, chosen_tok)
            tl.store(conf_ptr + cell_idx, conf_val)
            previous = index
        else:
            tl.store(tokens_ptr + cell_idx, 0)
            tl.store(conf_ptr + cell_idx, -1.0)
            tl.store(q_ptr + base + offsets, 0.0, mask=k_mask)


def ragged_selector_walk_triton(
    *,
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    unary_logits: torch.Tensor,
    lse_all: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    start_tokens: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
):
    batch, slots, top_k = candidate_ids.shape
    device = scores.device
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=device)
    conf = torch.empty((batch, slots), dtype=torch.float32, device=device)
    q_rows = torch.empty((batch, slots, top_k), dtype=torch.float32, device=device)
    if batch == 0 or slots == 0:
        tokens.zero_()
        conf.fill_(-1.0)
        q_rows.zero_()
        return tokens, conf, q_rows
    block_k = max(1, triton.next_power_of_2(int(top_k)))
    has_valid = valid_mask is not None
    has_start = start_tokens is not None and start_pos is not None
    _ragged_selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        unary_logits.float().contiguous(),
        lse_all.float().contiguous(),
        uniforms.float().contiguous(),
        temperatures.float().contiguous(),
        greedy_mask.contiguous(),
        valid_mask.contiguous() if has_valid else greedy_mask,
        start_tokens.contiguous() if has_start else candidate_ids,
        start_pos.to(torch.int64).contiguous() if has_start else candidate_ids,
        tokens,
        conf,
        q_rows,
        slots=int(slots),
        top_k=int(top_k),
        BLOCK_K=block_k,
        HAS_VALID_MASK=has_valid,
        HAS_START=has_start,
        num_warps=1,
    )
    return tokens, conf, q_rows



@triton.jit
def _ragged_sparse_topk_rejection_kernel(
    predictions_ptr,
    candidates_ptr,
    sampled_probs_ptr,
    cand_ids_ptr,
    q_rows_ptr,
    coins_ptr,
    req_indices_ptr,
    out_offsets_ptr,
    prob_offsets_ptr,
    counts_ptr,
    cand_stride_b,
    q_slots,
    top_k,
    coin_stride_b,
    vocab_size,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    req_i = tl.load(req_indices_ptr + pid).to(tl.int64)
    out_off = tl.load(out_offsets_ptr + pid).to(tl.int64)
    prob_off = tl.load(prob_offsets_ptr + pid).to(tl.int64)
    count = tl.load(counts_ptr + pid).to(tl.int32)

    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < top_k
    v_i64 = vocab_size.to(tl.int64)

    t = 0
    rejected = 0
    rej_draft_tok = tl.full((), 0, tl.int64)

    while (t < count - 1) and (rejected == 0):
        draft_tok = tl.load(candidates_ptr + req_i * cand_stride_b + (t + 1)).to(
            tl.int64
        )
        q_base = (req_i * q_slots + t) * top_k
        cids = tl.load(cand_ids_ptr + q_base + k_offs, mask=k_mask, other=-1).to(
            tl.int64
        )
        qs = tl.load(q_rows_ptr + q_base + k_offs, mask=k_mask, other=0.0).to(
            tl.float32
        )
        q_x = tl.sum(tl.where(k_mask & (cids == draft_tok), qs, 0.0), axis=0)
        tp_row = sampled_probs_ptr + (prob_off + t) * v_i64
        p_x = tl.load(tp_row + draft_tok).to(tl.float32)
        u = tl.load(coins_ptr + pid * coin_stride_b + t).to(tl.float32)
        accept_prob = tl.where(
            q_x > 0.0, tl.minimum(1.0, p_x / tl.maximum(q_x, 1e-30)), 0.0
        )
        if (q_x > 0.0) and (u <= accept_prob):
            tl.store(predictions_ptr + out_off + t, draft_tok)
            t += 1
        else:
            rejected = 1
            rej_draft_tok = draft_tok

    final_t = t if rejected != 0 else (count - 1)
    tp_final = sampled_probs_ptr + (prob_off + final_t) * v_i64
    u_final = tl.minimum(
        tl.load(coins_ptr + pid * coin_stride_b + (coin_stride_b - 1)).to(tl.float32),
        0.99999994,
    )

    if rejected != 0:
        q_base = (req_i * q_slots + final_t) * top_k
        cids = tl.load(cand_ids_ptr + q_base + k_offs, mask=k_mask, other=-1).to(
            tl.int64
        )
        qs = tl.load(q_rows_ptr + q_base + k_offs, mask=k_mask, other=0.0).to(
            tl.float32
        )
        valid_k = k_mask & (cids >= 0) & (cids < v_i64)
        orig_p_k = tl.load(tp_final + cids, mask=valid_k, other=0.0).to(tl.float32)
        tl.atomic_add(tp_final + cids, -qs, mask=valid_k)
        tl.store(tp_final + rej_draft_tok, 0.0)

        norm_sum = 0.0
        for v0 in range(0, vocab_size, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < vocab_size
            pv = tl.load(tp_final + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            val = tl.where(v_mask & (pv > 0.0), pv, 0.0)
            norm_sum += tl.sum(val, axis=0)

        if norm_sum <= 1e-12:
            tl.store(tp_final + cids, orig_p_k, mask=valid_k)
            tl.store(tp_final + rej_draft_tok, 0.0)
            norm_sum = 0.0
            for v0 in range(0, vocab_size, BLOCK_V):
                v_offs = v0 + tl.arange(0, BLOCK_V)
                v_mask = v_offs < vocab_size
                pv = tl.load(tp_final + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                val = tl.where(v_mask & (pv > 0.0), pv, 0.0)
                norm_sum += tl.sum(val, axis=0)
    else:
        norm_sum = 0.0
        for v0 in range(0, vocab_size, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < vocab_size
            pv = tl.load(tp_final + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            val = tl.where(v_mask & (pv > 0.0), pv, 0.0)
            norm_sum += tl.sum(val, axis=0)

    if norm_sum <= 1e-12:
        final_token = (rej_draft_tok + 1) % v_i64
    else:
        target_u = u_final * norm_sum
        cum_sum = 0.0
        final_token = (rej_draft_tok + 1) % v_i64
        last_pos_tok = final_token
        found = 0
        for v0 in range(0, vocab_size, BLOCK_V):
            if found == 0:
                v_offs = v0 + tl.arange(0, BLOCK_V)
                v_mask = v_offs < vocab_size
                pv = tl.load(tp_final + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                pos_mask = v_mask & (pv > 0.0)
                val = tl.where(pos_mask, pv, 0.0)
                if tl.max(pos_mask.to(tl.int32), axis=0) != 0:
                    last_pos_tok = (tl.max(tl.where(pos_mask, v_offs, -1), axis=0)).to(
                        tl.int64
                    )
                block_cum = tl.cumsum(val, axis=0)
                total_cum = cum_sum + block_cum
                cand_m = (total_cum > target_u) & pos_mask
                if tl.max(cand_m.to(tl.int32), axis=0) != 0:
                    first_off = tl.min(tl.where(cand_m, v_offs, vocab_size), axis=0)
                    final_token = first_off.to(tl.int64)
                    found = 1
                cum_sum += tl.sum(val, axis=0)
        if found == 0:
            final_token = last_pos_tok

    if rejected != 0:
        fill_t = final_t
        while fill_t < count:
            tl.store(predictions_ptr + out_off + fill_t, final_token)
            fill_t += 1
    else:
        tl.store(predictions_ptr + out_off + final_t, final_token)


def ragged_sparse_topk_rejection_triton(
    *,
    predictions: torch.Tensor,
    candidates: torch.Tensor,
    sampled_probs: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    coins: torch.Tensor,
    req_indices: torch.Tensor,
    out_offsets: torch.Tensor,
    prob_offsets: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    n_sampled = int(req_indices.numel())
    if n_sampled == 0:
        return
    _, q_slots, top_k = candidate_ids.shape
    vocab_size = int(sampled_probs.shape[-1])
    block_k = max(1, triton.next_power_of_2(int(top_k)))
    block_v = 4096 if vocab_size >= 4096 else max(16, triton.next_power_of_2(vocab_size))
    num_warps = 8 if block_v >= 2048 else 4
    _ragged_sparse_topk_rejection_kernel[(n_sampled,)](
        predictions,
        candidates.contiguous(),
        sampled_probs.contiguous(),
        candidate_ids.contiguous(),
        q_rows.contiguous(),
        coins.contiguous(),
        req_indices.contiguous(),
        out_offsets.contiguous(),
        prob_offsets.contiguous(),
        counts.contiguous(),
        int(candidates.stride(0)),
        int(q_slots),
        int(top_k),
        int(coins.stride(0)),
        int(vocab_size),
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )
