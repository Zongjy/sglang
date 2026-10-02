"""SBO-spectre roll-forward with DPara-style feature-less anchors.

Only the all-accepted branch is computed. Existing DFlash weights are used
unchanged: causal token anchors followed by one bidirectional mask block.
The target-feature cache ends BEFORE the first anchor. Speculative KV is
temporary and is overwritten by real target features on the next request.
"""

import time

import torch
import torch.nn.functional as F

from .cuda_graph import batch_buckets, bucket_state, capture_cuda_buckets, chunked_greedy, run_bucket


def anchor_layout(prefixes, lengths, anchor_cap, draft_length):
    """CPU planning tensors for fixed-width, padded multi-anchor blocks.

    Physical query slots are [anchor_cap slots, draft_length mask slots].
    Padding anchors are invisible to every live query. Mask RoPE positions
    start at prefix + REAL anchor count, independent of this physical padding.
    The flattened allow mask follows FlashInfer's per-request Q x KV layout.
    """
    if len(prefixes) != len(lengths) or not prefixes:
        raise ValueError("invalid multi-anchor batch")
    if anchor_cap < 1 or draft_length < 1:
        raise ValueError("invalid multi-anchor dimensions")
    width = anchor_cap + draft_length
    masks, positions, kv_indptr = [], [], [0]
    for prefix, count in zip(prefixes, lengths):
        if prefix < 0 or not 1 <= count <= anchor_cap:
            raise ValueError("invalid feature-less anchor count or prefix")
        q = torch.arange(width)[:, None]
        key = torch.arange(width)[None, :]
        live_anchor = (key < count) & (key <= q)
        mask_query = q >= anchor_cap
        visible = torch.where(
            mask_query, (key < count) | (key >= anchor_cap), live_anchor
        )
        # Inactive query rows need a nonempty softmax too, but no live row
        # ever reads them. They may read themselves and the featured prefix.
        visible |= (q >= count) & (q < anchor_cap) & (key == q)
        masks.append(
            torch.cat(
                (torch.ones(width, prefix, dtype=torch.bool), visible), dim=1
            ).flatten()
        )
        positions.append(
            torch.cat(
                (
                    torch.arange(prefix, prefix + anchor_cap),
                    torch.arange(prefix + count, prefix + count + draft_length),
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

    def __init__(self, owner, bs):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )

        self.owner, self.bs = owner, bs
        e, width = owner.executor, owner.width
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

    def prepare(self, ids, prefixes, anchors, lengths):
        owner, e = self.owner, self.owner.executor
        padded = self.bs - len(ids)
        plan = anchor_layout(
            prefixes + [0] * padded, lengths + [1] * padded, owner.anchor_cap, e.window
        )
        self.tokens.fill_(e.mask)
        self.tokens[:, 0] = 0  # Safe dummy anchors for padded graph rows.
        if ids:
            self.tokens[: len(ids), : owner.anchor_cap].copy_(anchors)
        self.positions.copy_(plan["positions"])
        self.locations.zero_()
        kv_indices = []
        for i, (slot, prefix) in enumerate(zip(ids, prefixes)):
            locations = e.mapping[slot, prefix : prefix + owner.width]
            self.locations[i].copy_(locations)
            kv_indices.append(e.mapping[slot, : prefix + owner.width].to(torch.int32))
        if padded:
            kv_indices.append(
                torch.zeros(padded * owner.width, device=e.device, dtype=torch.int32)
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
        hidden = out.hidden_states.view(self.bs, owner.width, -1)[:, owner.anchor_cap :]
        hidden = hidden.reshape(-1, hidden.shape[-1])
        proposed, scores = chunked_greedy(hidden, e.head)
        return proposed.view(self.bs, e.window), scores.view(self.bs, e.window)


class SboSpectreDraftRunner:
    """One multi-anchor DFlash forward, with eager / captured implementations."""

    def __init__(self, executor):
        self.executor = executor
        self.anchor_cap = executor.window
        self.width = self.anchor_cap + executor.window
        for layer in executor.model.layers:
            attn = layer.self_attn
            if (
                attn.sliding_window_size != -1
                or attn.attention_sink_bias is not None
                or layer.attention_conv is not None
                or layer.mlp_conv is not None
            ):
                raise ValueError(
                    "SBO-spectre multi-anchor path requires vanilla full-attention DFlash"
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
            def make_state(bs):
                state = _AnchorBatch(self, bs)
                state.prepare([], [], None, [])
                return state

            self.states = capture_cuda_buckets(executor.device, self.grid, make_state)

    def __call__(self, ids, prefixes, anchors, lengths, bonus, phase):
        e = self.executor
        if (
            not ids
            or len(prefixes) != len(ids)
            or len(lengths) != len(ids)
            or any(not 1 <= n <= self.anchor_cap for n in lengths)
        ):
            raise ValueError("invalid SBO-spectre anchor lengths")
        if anchors.shape != (len(ids), self.anchor_cap) or anchors.dtype != torch.int64:
            raise ValueError("invalid SBO-spectre anchor tensor")
        if not torch.equal(anchors[:, 0], bonus):
            raise ValueError("SBO-spectre spine does not start at the committed bonus")
        if phase not in ("refresh", "overlap") or (
            phase == "refresh" and any(n != 1 for n in lengths)
        ):
            raise ValueError("invalid SBO-spectre refresh spine")
        if any(p + self.width > e.capacity for p in prefixes):
            raise ValueError("SBO-spectre multi-anchor block exceeds context capacity")
        e.ensure_capacity(ids, [p + self.width for p in prefixes])
        state = bucket_state(
            self.states, self.grid, len(ids), lambda bs: _AnchorBatch(self, bs)
        )
        started = time.monotonic_ns()
        state.prepare(ids, prefixes, anchors, lengths)
        prepared = time.monotonic_ns()
        proposed, scores = run_bucket(state)
        candidates, confidence = continuation_window(
            proposed[: len(ids)], scores[: len(ids)], bonus, phase
        )
        return dict(
            confidence=confidence.cpu().tolist(),
            draft_semantics="featureless_anchor_rollforward",
            anchor_lens=list(lengths),
            draft_query_width=self.width,
            draft_query_positions=state.bs * self.width,
            draft_graph=state.graph is not None,
            draft_plan_host_ms=(prepared - started) / 1e6,
        ), {"candidates": candidates}
