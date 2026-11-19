"""Multi-anchor DFlash forwards for SBO-spectre and pre_draft.

The target-feature cache ends before the causal anchor spine. Each isolated
mask block reads one prefix of the spine. Speculative KV is temporary and
is overwritten by confirmed target features on the next request.
"""

import time

import torch
import torch.nn.functional as F

from .cuda_graph import batch_buckets, capture_cuda_buckets, chunked_greedy, run_bucket


def anchor_layout(prefixes, lengths, anchor_cap, draft_length, *, boundaries=None):
    """CPU planning tensors for fixed-width, padded multi-anchor blocks.

    Query slots hold a shared spine and one mask block per branch. Each
    branch sees its own masks and the appropriate prefix of the real anchors.
    Mask RoPE positions start after that branch's last anchor.
    The flattened allow mask follows FlashInfer's per-request Q x KV layout.
    """
    if len(prefixes) != len(lengths) or not prefixes:
        raise ValueError("invalid multi-anchor batch")
    if anchor_cap < 1 or draft_length < 1:
        raise ValueError("invalid multi-anchor dimensions")
    if boundaries is None:
        boundaries = [[count] for count in lengths]
    branches = len(boundaries[0])
    if len(boundaries) != len(lengths) or not branches:
        raise ValueError("invalid multi-anchor branches")
    width = anchor_cap + branches * draft_length
    query = torch.arange(width)[:, None]
    key = torch.arange(width)[None, :]
    query_branch = (query - anchor_cap) // draft_length
    key_branch = (key - anchor_cap) // draft_length
    masks, positions, kv_indptr = [], [], [0]
    for prefix, count, selected in zip(prefixes, lengths, boundaries):
        if prefix < 0 or not 1 <= count <= anchor_cap:
            raise ValueError("invalid feature-less anchor count or prefix")
        if len(selected) != branches or any(not 1 <= n <= count for n in selected):
            raise ValueError("invalid multi-anchor boundary")
        branch_depths = torch.tensor(selected)
        visible_anchors = (key < count) & (key <= query)
        branch_anchors = branch_depths[query_branch.clamp(min=0)]
        visible_masks = (key < branch_anchors) | (
            (key >= anchor_cap) & (key_branch == query_branch)
        )
        visible = torch.where(query >= anchor_cap, visible_masks, visible_anchors)
        # Padded anchor rows are never read by active rows.
        visible |= (query >= count) & (query < anchor_cap) & (key == query)
        masks.append(
            torch.cat(
                (torch.ones(width, prefix, dtype=torch.bool), visible), dim=1
            ).flatten()
        )
        positions.append(
            prefix + torch.cat(
                (
                    torch.arange(anchor_cap),
                    (branch_depths[:, None] + torch.arange(draft_length)).flatten(),
                )
            )
        )
        kv_indptr.append(kv_indptr[-1] + prefix + width)
    return dict(
        positions=torch.stack(positions),
        custom_mask=torch.cat(masks),
        qo_indptr=torch.arange(len(prefixes) + 1, dtype=torch.int32) * width,
        kv_indptr=torch.tensor(kv_indptr, dtype=torch.int32),
    )


def sbo_spectre_packet(packet, tensors, anchors, anchor_lens, phase):
    """Separate wire operation: old single-anchor workers must fail loudly."""
    if phase not in ("refresh", "overlap"):
        raise ValueError("invalid SBO-spectre draft phase")
    return (
        dict(packet, op="sbo_spectre_draft", anchor_lens=list(anchor_lens), phase=phase),
        dict(tensors, anchors=anchors),
    )


def continuation_window(proposed, scores, bonus, phase):
    """Refresh already knows the bonus; overlap must predict it after the spine."""
    if phase == "refresh":
        return torch.cat((bonus[:, None], proposed[:, :-1]), dim=1), scores[:, :-1]
    if phase == "overlap":
        # proposed[:, 0] is the guessed target bonus; the rest are next drafts.
        return proposed.clone(), scores[:, 1:]
    raise ValueError("invalid SBO-spectre draft phase")


class _AnchorBatch:
    """Capture-stable attention plan and model inputs for one batch bucket."""

    def __init__(self, owner, bs, branch_count):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )

        self.owner, self.bs = owner, bs
        self.branch_count = branch_count
        self.width = owner.anchor_cap + branch_count * owner.executor.window
        e, width = owner.executor, self.width
        self.token_to_kv_pool = e.runner.token_to_kv_pool
        self.req_to_token_pool = e.runner.req_to_token_pool
        self.tokens = torch.full(
            (bs, width), e.mask, device=e.device, dtype=torch.int64
        )
        self.positions = torch.zeros_like(self.tokens)
        self.locations = torch.zeros_like(self.tokens)
        self.qo_indptr = torch.zeros(bs + 1, device=e.device, dtype=torch.int32)
        self.kv_indptr = torch.zeros_like(self.qo_indptr)
        self.kv_indices = torch.zeros(
            bs * e.capacity, device=e.device, dtype=torch.int32
        )
        self.last_page = torch.ones(bs, device=e.device, dtype=torch.int32)
        # Per-request packed masks can each need up to seven padding bits.
        self.mask_buffer = torch.zeros(
            bs * ((width * e.capacity + 7) // 8), device=e.device, dtype=torch.uint8
        )
        self.mask_indptr = torch.zeros_like(self.qo_indptr)
        kwargs = dict(use_cuda_graph=e.graph_enabled, backend="fa2")
        if e.graph_enabled:
            kwargs.update(
                qo_indptr_buf=self.qo_indptr,
                paged_kv_indptr_buf=self.kv_indptr,
                paged_kv_indices_buf=self.kv_indices,
                paged_kv_last_page_len_buf=self.last_page,
                custom_mask_buf=self.mask_buffer,
                mask_indptr_buf=self.mask_indptr,
            )
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            owner.workspace, "NHD", **kwargs
        )
        self.batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=self.tokens.flatten(),
            positions=self.positions.flatten(),
            out_cache_loc=self.locations.flatten(),
            req_pool_indices=torch.zeros(bs, device=e.device, dtype=torch.int64),
            seq_lens=torch.zeros(bs, device=e.device, dtype=torch.int64),
            seq_lens_cpu=torch.zeros(bs, dtype=torch.int32),
            seq_lens_sum=0,
        )
        self.graph = None
        self.result = None

    def prepare(self, ids, prefixes, anchors, lengths, boundaries):
        owner, e = self.owner, self.owner.executor
        padded = self.bs - len(ids)
        plan = anchor_layout(
            prefixes + [0] * padded, lengths + [1] * padded, owner.anchor_cap, e.window,
            boundaries=boundaries + [[1] * self.branch_count] * padded,
        )
        self.tokens.fill_(e.mask)
        self.tokens[:, 0] = 0  # Safe dummy anchors for padded graph rows.
        if ids:
            self.tokens[: len(ids), : owner.anchor_cap].copy_(anchors)
        self.positions.copy_(plan["positions"])
        self.locations.zero_()
        kv_indices = []
        for i, (slot, prefix) in enumerate(zip(ids, prefixes)):
            locations = e.mapping[slot, prefix : prefix + self.width]
            self.locations[i].copy_(locations)
            kv_indices.append(e.mapping[slot, : prefix + self.width].to(torch.int32))
        if padded:
            kv_indices.append(
                torch.zeros(padded * self.width, device=e.device, dtype=torch.int32)
            )
        attn = e.model.layers[0].self_attn
        # Planning and custom-mask packing are outside CUDA graph capture;
        # their cost is included in the timed RPC, not hidden from diagnostics.
        self.wrapper.plan(
            plan["qo_indptr"].to(e.device),
            plan["kv_indptr"].to(e.device),
            torch.cat(kv_indices),
            self.last_page,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            1,
            custom_mask=plan["custom_mask"].to(e.device),
            causal=False,
            q_data_type=e.embedding.dtype,
            kv_data_type=e.embedding.dtype,
        )

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        if kwargs or not save_kv_cache or k is None or v is None:
            raise ValueError("unsupported multi-anchor attention call")
        self.token_to_kv_pool.set_kv_buffer(
            layer, forward_batch.out_cache_loc, k, v, layer.k_scale, layer.v_scale
        )
        out = self.wrapper.forward(
            q.view(-1, layer.tp_q_head_num, layer.head_dim),
            self.token_to_kv_pool.get_kv_buffer(layer.layer_id),
            causal=False,
            sm_scale=layer.scaling,
            window_left=-1,
            logits_soft_cap=layer.logit_cap,
            k_scale=layer.k_scale_float,
            v_scale=layer.v_scale_float,
        )
        return out.reshape(-1, layer.tp_q_head_num * layer.head_dim)

    def run_model(self):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        owner, e = self.owner, self.owner.executor
        with forward_context(ForwardContext(attn_backend=self)):
            out = e.model(
                input_ids=self.batch.input_ids,
                positions=self.batch.positions,
                forward_batch=self.batch,
                input_embeds=F.embedding(self.batch.input_ids, e.embedding),
            )
        hidden = out.hidden_states.view(self.bs, self.width, -1)[:, owner.anchor_cap :]
        hidden = hidden.reshape(-1, hidden.shape[-1])
        proposed, scores = chunked_greedy(hidden, e.head)
        return proposed.view(self.bs, -1, e.window), scores.view(self.bs, -1, e.window)


class MultiAnchorDraftRunner:
    """One multi-anchor DFlash forward, with eager / captured implementations."""

    def __init__(self, executor, *, branch_grid):
        self.executor = executor
        self.anchor_cap = executor.window
        self.branch_grid = branch_grid
        self.width = self.anchor_cap + branch_grid[-1] * executor.window
        for layer in executor.model.layers:
            attn = layer.self_attn
            if (
                attn.sliding_window_size != -1
                or attn.attention_sink_bias is not None
                or layer.attention_conv is not None
                or layer.mlp_conv is not None
            ):
                raise ValueError(
                    "multi-anchor drafting requires vanilla full-attention DFlash"
                )
        # A full-batch custom-mask plan can need more workspace than the
        # standard 16-position draft path. Shared across sequential buckets.
        workspace_chunks = max(1, (executor.request_count * self.width + 2047) // 2048)
        self.workspace = torch.empty(
            workspace_chunks * 512 * 1024**2, device=executor.device, dtype=torch.uint8
        )
        self.grid = batch_buckets(executor.request_count)
        self.states = {}
        if executor.graph_enabled:
            def make_state(shape):
                state = _AnchorBatch(self, *shape)
                state.prepare([], [], None, [], [])
                return state

            shapes = sorted(
                ((bs, branches) for bs in self.grid for branches in branch_grid),
                key=lambda shape: shape[0] * (shape[1] + 1),
            )
            self.states = capture_cuda_buckets(executor.device, shapes, make_state)

    def run(self, ids, prefixes, anchors, lengths, bonus, boundaries):
        e = self.executor
        if (
            not ids
            or len(prefixes) != len(ids)
            or len(lengths) != len(ids)
            or any(not 1 <= n <= self.anchor_cap for n in lengths)
        ):
            raise ValueError("invalid multi-anchor lengths")
        if anchors.shape != (len(ids), self.anchor_cap) or anchors.dtype != torch.int64:
            raise ValueError("invalid multi-anchor tensor")
        if not torch.equal(anchors[:, 0], bonus):
            raise ValueError("anchor spine does not start at the committed bonus")
        branches = len(boundaries[0])
        bs = next(bucket for bucket in self.grid if bucket >= len(ids))
        shape = bs, branches
        if shape not in self.states:
            self.states[shape] = _AnchorBatch(self, *shape)
        state = self.states[shape]
        if any(p + state.width > e.capacity for p in prefixes):
            raise ValueError("multi-anchor block exceeds context capacity")
        e.ensure_capacity(ids, [p + state.width for p in prefixes])
        started = time.monotonic_ns()
        state.prepare(ids, prefixes, anchors, lengths, boundaries)
        prepared = time.monotonic_ns()
        proposed, scores = run_bucket(state)
        return proposed[: len(ids)], scores[: len(ids)], dict(
            anchor_lens=list(lengths),
            draft_query_width=state.width,
            draft_query_positions=state.bs * state.width,
            draft_branch_shape=branches,
            draft_graph=state.graph is not None,
            draft_plan_host_ms=(prepared - started) / 1e6,
        )


class SboSpectreDraftRunner(MultiAnchorDraftRunner):
    def __init__(self, executor):
        super().__init__(executor, branch_grid=[1])

    def __call__(self, ids, prefixes, anchors, lengths, bonus, phase):
        if phase not in ("refresh", "overlap") or (
            phase == "refresh" and any(n != 1 for n in lengths)
        ):
            raise ValueError("invalid SBO-spectre refresh spine")
        proposed, scores, metadata = self.run(
            ids, prefixes, anchors, lengths, bonus, [[count] for count in lengths],
        )
        candidates, confidence = continuation_window(
            proposed[:, 0], scores[:, 0], bonus, phase
        )
        return dict(
            metadata,
            confidence=confidence.cpu().tolist(),
            draft_semantics="featureless_anchor_rollforward",
        ), {"candidates": candidates}


class PreDraftRunner(MultiAnchorDraftRunner):
    def __init__(self, executor, branch_grid):
        super().__init__(executor, branch_grid=branch_grid)

    def __call__(self, ids, prefixes, anchors, boundaries, bonus):
        if len(boundaries) != len(ids) or any(
            not 1 <= len(row) <= self.branch_grid[-1] or len(row) != len(set(row))
            for row in boundaries
        ):
            raise ValueError("invalid pre_draft branch selection")
        # Keep the graph width stable. Padding is ignored by the scheduler.
        branches = next(n for n in self.branch_grid if n >= max(map(len, boundaries)))
        padded = [row + row[:1] * (branches - len(row)) for row in boundaries]
        proposed, scores, metadata = self.run(
            ids, prefixes, anchors, [max(row) for row in boundaries], bonus, padded
        )
        return dict(
            metadata,
            branch_positions=boundaries,
            confidence=scores[..., 1:].cpu().tolist(),
            draft_semantics="featureless_anchor_top_boundaries",
        ), {"candidates": proposed}
