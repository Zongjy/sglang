"""Elastic single/two-lane TBO switching, tail merging, and lane rebalancing."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TailLane:
    batch_size: int
    context: float
    draft_context_tokens: float
    verify_tokens: float
    expected_advance: float
    remaining_tokens: int
    paired_rpc_ms: float | None = None
    cut_ms: float = 0.0
    draft_row_ratio: float = 1.0
    aux_ms: float = 0.0


def _predict_draft(cost, batch, context, committed, row_ratio=1.0):
    if hasattr(cost, "predict_draft"):
        return cost.predict_draft(batch, context, committed, row_ratio=row_ratio)
    return cost.predict("draft", batch, context, committed)


def choose_tail_merge(cost, left: TailLane, right: TailLane):
    batch = left.batch_size + right.batch_size
    if batch > cost.max_profiled_batch("serial_verify"):
        return None

    def verify_length(size, budget):
        return cost.executed_positions(max(size, round(budget))) / size

    def paired_phase(verify, draft):
        size, context = verify.batch_size, verify.context
        length = verify_length(size, size * verify.verify_tokens)
        verify_ms = cost.predict("verify", size, context, length)
        rpc_ms = draft.paired_rpc_ms
        if rpc_ms is None:
            base = _predict_draft(
                cost,
                draft.batch_size,
                draft.context,
                draft.draft_context_tokens,
                row_ratio=draft.draft_row_ratio,
            )
            reference = cost.predict(
                "draft", size, context, cost.profile["overlap_committed"]
            )
            contention = cost.predict("overlap_draft", size, context, length) - reference
            rpc_ms = base + max(0.0, contention)
        draft_ms = rpc_ms + draft.cut_ms + draft.aux_ms
        return max(verify_ms, draft_ms), min(verify_ms, draft_ms)

    # Keep the expected work fixed across the two modes. After switching, VC
    # still picks the exact budget and prefixes from that step's draft scores.
    context = (left.batch_size * left.context + right.batch_size * right.context) / batch
    length = verify_length(batch, left.batch_size * left.verify_tokens
                           + right.batch_size * right.verify_tokens)
    committed = (left.batch_size * left.draft_context_tokens
                 + right.batch_size * right.draft_context_tokens) / batch
    merged_row_ratio = (
        left.batch_size * left.draft_row_ratio + right.batch_size * right.draft_row_ratio
    ) / batch
    merged_aux_ms = max(left.aux_ms, right.aux_ms)
    serial_ms = (
        _predict_draft(cost, batch, context, committed, row_ratio=merged_row_ratio)
        + cost.predict("serial_verify", batch, context, length)
        + left.cut_ms + right.cut_ms + merged_aux_ms
    )
    first_ms, first_overlap_ms = paired_phase(left, right)
    second_ms, second_overlap_ms = paired_phase(right, left)
    paired_ms = first_ms + second_ms
    # Stopping early dispatch can expose one previously overlapped phase.
    switch_ms = max(first_overlap_ms, second_overlap_ms)
    remaining_cycles = min(
        left.remaining_tokens / max(1e-6, left.expected_advance),
        right.remaining_tokens / max(1e-6, right.expected_advance),
    )
    if (paired_ms - serial_ms) * remaining_cycles <= switch_ms:
        return None
    return dict(paired_ms=paired_ms, serial_ms=serial_ms, switch_ms=switch_ms)


def choose_serial_vs_tbo(
    cost,
    total_batch: int,
    context: float,
    committed: float,
    verify_tokens: float,
    *,
    draft_row_ratio: float = 1.0,
    aux_ms: float = 0.0,
):
    """Compare single-lane serial decode against symmetric two-lane TBO."""
    if total_batch <= 0 or total_batch > cost.max_profiled_batch("serial_verify"):
        return None
    if total_batch == 1:
        return dict(paired_ms=math.inf, serial_ms=0.0)

    def verify_length(size, budget):
        return cost.executed_positions(max(size, round(budget))) / size

    serial_len = verify_length(total_batch, total_batch * verify_tokens)
    serial_ms = (
        _predict_draft(cost, total_batch, context, committed, row_ratio=draft_row_ratio)
        + cost.predict("serial_verify", total_batch, context, serial_len)
        + aux_ms
    )
    left_bs = (total_batch + 1) // 2
    right_bs = total_batch - left_bs

    def half_phase(v_bs, d_bs):
        v_len = verify_length(v_bs, v_bs * verify_tokens)
        v_ms = cost.predict("verify", v_bs, context, v_len)
        base = _predict_draft(cost, d_bs, context, committed, row_ratio=draft_row_ratio)
        ref = cost.predict("draft", v_bs, context, cost.profile["overlap_committed"])
        contention = cost.predict("overlap_draft", v_bs, context, v_len) - ref
        d_ms = base + max(0.0, contention) + aux_ms
        return max(v_ms, d_ms)

    paired_ms = half_phase(left_bs, right_bs) + half_phase(right_bs, left_bs)
    if serial_ms <= paired_ms:
        return dict(paired_ms=paired_ms, serial_ms=serial_ms)
    return None


def plan_lane_rebalance(
    left_work,
    right_work,
    *,
    max_lane_size: int,
    min_heavy_lane: int = 16,
    min_size_diff: int = 8,
    min_ratio_diff: float = 0.35,
):
    """Plan a zero-copy request transfer from the heavier lane to the lighter lane.

    Only triggers on genuinely large imbalances where pausing one step to
    rebalance pays off; small drain tails are left to `choose_tail_merge`.
    """
    n0, n1 = len(left_work), len(right_work)
    if max(n0, n1) < 2 or max_lane_size < 1:
        return None
    diff = abs(n0 - n1)
    empty_peer = min(n0, n1) == 0 and max(n0, n1) >= min_heavy_lane
    threshold = max(min_size_diff, math.ceil(min_ratio_diff * max(n0, n1)))
    if not empty_peer and (max(n0, n1) < min_heavy_lane or diff < threshold):
        return None
    src = 0 if n0 > n1 else 1
    dst = 1 - src
    src_work = left_work if src == 0 else right_work
    dst_size = n1 if src == 0 else n0
    move_count = min(diff // 2, max_lane_size - dst_size)
    if move_count < 1:
        return None
    # Migrate the longest-remaining stragglers so both lanes finish together.
    ranked = sorted(src_work, key=lambda item: (-item[1], item[0]))
    indices = sorted(index for index, _ in ranked[:move_count])
    return src, dst, indices
