"""Compare a paired TBO cycle with one merged, serial decode round."""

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
            base = cost.predict(
                "draft", draft.batch_size, draft.context, draft.draft_context_tokens
            )
            reference = cost.predict(
                "draft", size, context, cost.profile["overlap_committed"]
            )
            contention = cost.predict("overlap_draft", size, context, length) - reference
            rpc_ms = base + max(0.0, contention)
        draft_ms = rpc_ms + draft.cut_ms
        return max(verify_ms, draft_ms), min(verify_ms, draft_ms)

    # Keep the expected work fixed across the two modes. After switching, VC
    # still picks the exact budget and prefixes from that step's draft scores.
    context = (left.batch_size * left.context + right.batch_size * right.context) / batch
    length = verify_length(batch, left.batch_size * left.verify_tokens
                           + right.batch_size * right.verify_tokens)
    committed = (left.batch_size * left.draft_context_tokens
                 + right.batch_size * right.draft_context_tokens) / batch
    serial_ms = (
        cost.predict("draft", batch, context, committed)
        + cost.predict("serial_verify", batch, context, length)
        + left.cut_ms + right.cut_ms
    )
    first_ms, first_overlap_ms = paired_phase(left, right)
    second_ms, second_overlap_ms = paired_phase(right, left)
    paired_ms = first_ms + second_ms
    # Stopping early dispatch can expose one previously overlapped phase.
    switch_ms = max(first_overlap_ms, second_overlap_ms)
    remaining_cycles = min(
        left.remaining_tokens / left.expected_advance,
        right.remaining_tokens / right.expected_advance,
    )
    if (paired_ms - serial_ms) * remaining_cycles <= switch_ms:
        return None
    return dict(paired_ms=paired_ms, serial_ms=serial_ms, switch_ms=switch_ms)
