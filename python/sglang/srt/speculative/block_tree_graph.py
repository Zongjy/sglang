"""Tree target graph geometry. Planning stays outside the captured forward.

Graphs are keyed by total query tokens, with capture-stable FlashInfer custom
mask buffers. Padding must change BOTH the mask row stride and the KV reads.
Only the original query rows are returned to the acceptance walk.
"""

import torch
import torch.nn.functional as F


def target_tree_budget(model_runner):
    if model_runner.is_draft_worker:
        return 0
    from sglang.srt.runtime_context import get_spec

    return int(
        getattr(model_runner, "tree_verify_budget", 0)
        or get_spec().speculative_tree_budget
    )


def target_tree_graph_max_tokens(model_runner, max_batch_size):
    """Bound target graph storage by post-cut queries, keeping proposal N intact."""
    proposal = target_tree_budget(model_runner)
    if not proposal:
        return 0
    from sglang.srt.runtime_context import get_spec

    cfg = get_spec()
    cap = int(cfg.speculative_tree_verify_cap) or proposal
    limit = int(cfg.speculative_tree_graph_max_tokens) or max_batch_size * cap
    if not max_batch_size <= limit <= max_batch_size * proposal:
        raise ValueError(
            "tree graph max tokens must cover every request root and stay within "
            f"the proposal envelope [{max_batch_size}, {max_batch_size * proposal}], "
            f"got {limit}"
        )
    if (
        not cfg.speculative_tree_profile
        and cfg.speculative_tree_cut_mode == "off"
        and max_batch_size * cap > limit
    ):
        raise ValueError(
            "tree graph max tokens cannot cover the fixed verify cap at the "
            "maximum graph batch size; reduce the fixed cap or increase the limit"
        )
    return limit


def tree_token_buckets(batch_buckets, budget, *, max_tokens=None):
    caps = {1, 2, 4, 8, 12, budget} | {2**i for i in range(1, budget.bit_length())}
    buckets = {bs * cap for bs in batch_buckets for cap in caps if cap <= budget}
    if max_tokens is not None:
        if not max(batch_buckets) <= max_tokens <= max(buckets):
            raise ValueError("tree graph token limit is outside the capture envelope")
        # Keep the same tiers within the measured range, including an exact
        # endpoint when the requested limit falls between the original tiers.
        buckets = {tokens for tokens in buckets if tokens <= max_tokens} | {max_tokens}
    return sorted(buckets)


def padded_tree_counts(counts, slots, tokens):
    """CPU counterpart of RaggedVerifyLayout.padded_to_bucket (uncapped)."""
    if slots < len(counts) or tokens < sum(counts):
        raise ValueError("tree graph bucket is smaller than the live batch")
    extra = tokens - sum(counts)
    if slots == len(counts):
        return list(counts[:-1]) + [counts[-1] + extra]
    base, rem = divmod(extra, slots - len(counts))
    return list(counts) + [base + (i < rem) for i in range(slots - len(counts))]


def pad_tree_mask(mask, prefixes, counts, *, slots, tokens, prefix_fill=0):
    """Repack allow bits after graph padding; live queries never see pad keys."""
    padded = padded_tree_counts(counts, slots, tokens)
    parts, offset = [], 0
    for i, size in enumerate(padded):
        if i < len(counts):
            count, prefix = counts[i], prefixes[i]
            end = offset + count * (prefix + count)
            original = mask[offset:end].view(count, prefix + count)
            offset = end
            if size == count:
                parts.append(original.flatten())
                continue
            # Appended queries are discarded. Let them see the prefix and
            # their own dummy KV to avoid an entirely masked softmax at prefix 0.
            repacked = F.pad(original, (0, size - count, 0, size - count))
            repacked[count:, :prefix] = True
            idx = torch.arange(count, size, device=mask.device)
            repacked[idx, prefix + idx] = True
            parts.append(repacked.flatten())
        else:
            parts.append(
                torch.ones(
                    size * (prefix_fill + size), dtype=torch.bool, device=mask.device
                )
            )
    if offset != mask.numel():
        raise ValueError("tree custom mask does not match live query/KV geometry")
    return torch.cat(parts)


def prepare_tree_graph_batch(batch, graph_runner, counts):
    """Attach a compact layout and pad graph inputs, leaving real batch_size intact.

    Call before runner.forward. Eager fallback retains the original geometry.
    The runner stages the padded request slots; DFlashVerifyInput separately
    zeros padding KV indices instead of reading beyond the live allocation.
    """
    if not getattr(graph_runner, "tree_verify_mode", False):
        return False
    total = sum(counts)
    grid = graph_runner.capture_num_tokens
    if total > grid[-1] or len(counts) > graph_runner.max_bs:
        return False
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    layout = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=counts, device=batch.input_ids.device, grid=grid
    )
    slots = graph_runner._ragged_capture_slots(layout.graph_num_tokens)
    batch.spec_info.custom_mask = pad_tree_mask(
        batch.spec_info.custom_mask,
        batch.seq_lens_cpu.tolist(),
        counts,
        slots=slots,
        tokens=layout.graph_num_tokens,
        prefix_fill=graph_runner.seq_len_fill_value,
    )
    batch.spec_info.ragged_verify_layout = layout
    padding = layout.graph_num_tokens - total
    if padding:
        for name in ("input_ids", "positions", "out_cache_loc"):
            setattr(batch, name, F.pad(getattr(batch, name), (0, padding)))
        batch.spec_info.draft_token = batch.input_ids
        batch.spec_info.positions = batch.positions
    batch.global_num_token_non_padded_cpu = total
    return True
