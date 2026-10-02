"""AR pre-drafts for SBO-spectre: an independent model or recurrent EAGLE3.

Standalone preserves matching speculative KV like the reference SBO-spectre.
EAGLE3 can retain its predicted-feature KV along a matching prefix, or refresh
newly confirmed positions on every round. Recovery uses real target features;
unverified continuation uses EAGLE3's recurrent predicted features.
"""

import os
from dataclasses import dataclass, field

import torch

from .cuda_graph import batch_buckets, bucket_state, capture_cuda_buckets, run_bucket
from .model import NativeExecutor, load_checkpoint_tensor


def reusable_prefix(cached, desired, trusted_prefix=0):
    """KV is reusable only along the identical token prefix.

    If the new end is inside cached KV, replay its last input to recover the
    next-token distribution (we do not retain a vocabulary logit per position).
    """
    matched = min(trusted_prefix, len(cached), len(desired))
    for old, new in zip(cached[matched:], desired[matched:]):
        if old != new:
            break
        matched += 1
    return min(matched, len(desired) - 1)


def shifted_eagle_tokens(tokens, bonus):
    if not tokens:
        raise ValueError("EAGLE feature segment must be nonempty")
    return list(tokens[1:]) + [bonus]


@dataclass
class RequestState:
    confirmed: list[int] = field(default_factory=list)
    cached: list[int] = field(default_factory=list)
    hidden: torch.Tensor | None = None

    def confirm(self, start, tokens):
        if start < 0 or start > len(self.confirmed) or not tokens:
            raise ValueError("noncontiguous AR confirmed-token update")
        end = start + len(tokens)
        if end < len(self.confirmed):
            raise ValueError("AR confirmed prefix moved backwards")
        overlap = len(self.confirmed) - start
        if self.confirmed[start:] != list(tokens[:overlap]):
            raise ValueError("AR confirmed prefix changed")
        self.confirmed = self.confirmed[:start] + list(tokens)


class _StepBatch:
    """Capture-stable one-token causal forward, including greedy draft head."""

    def __init__(self, owner, bs):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        self.owner, self.bs = owner, bs
        self.tokens = torch.zeros(bs, device=owner.device, dtype=torch.int64)
        self.positions = torch.zeros_like(self.tokens)
        self.locations = torch.zeros_like(self.tokens)
        self.qo = torch.arange(bs + 1, device=owner.device, dtype=torch.int32)
        self.kv = torch.arange(bs + 1, device=owner.device, dtype=torch.int32)
        self.indices = torch.zeros(
            bs * owner.capacity, device=owner.device, dtype=torch.int32
        )
        self.last = torch.ones(bs, device=owner.device, dtype=torch.int32)
        self.hidden = (
            torch.zeros(
                (bs, owner.runner.model_config.hidden_size),
                device=owner.device,
                dtype=torch.bfloat16,
            )
            if owner.eagle
            else None
        )
        capture = CaptureHiddenMode.LAST if owner.eagle else CaptureHiddenMode.NULL
        self.batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=self.tokens,
            positions=self.positions,
            out_cache_loc=self.locations,
            req_pool_indices=torch.zeros(bs, device=owner.device, dtype=torch.int64),
            seq_lens=torch.ones(bs, device=owner.device, dtype=torch.int64),
            seq_lens_cpu=torch.ones(bs, dtype=torch.int32),
            seq_lens_sum=bs,
            capture_hidden_mode=capture,
            spec_info=EagleDraftInput(
                hidden_states=self.hidden, capture_hidden_mode=capture
            )
            if owner.eagle
            else None,
        )
        kwargs = dict(use_cuda_graph=owner.graph_enabled, backend="fa2")
        if owner.graph_enabled:
            kwargs.update(
                qo_indptr_buf=self.qo,
                paged_kv_indptr_buf=self.kv,
                paged_kv_indices_buf=self.indices,
                paged_kv_last_page_len_buf=self.last,
            )
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            owner.workspace, "NHD", **kwargs
        )
        self.graph, self.result = None, None

    def prepare(self, ids, starts, tokens, hidden):
        e = self.owner
        padded = self.bs - len(ids)
        self.tokens.zero_()
        self.positions.zero_()
        self.locations.zero_()
        kv_indices, lengths = [], []
        if ids:
            _, positions, locations = e.geometry(ids, starts, [1] * len(ids))
            self.tokens[: len(ids)].copy_(tokens)
            self.positions[: len(ids)].copy_(positions)
            self.locations[: len(ids)].copy_(locations)
            if e.eagle:
                self.hidden.zero_()
                self.hidden[: len(ids)].copy_(hidden)
            for slot, start in zip(ids, starts):
                kv_indices.append(e.mapping[slot, : start + 1].to(torch.int32))
                lengths.append(start + 1)
        if padded:
            kv_indices.append(torch.zeros(padded, device=e.device, dtype=torch.int32))
            lengths.extend([1] * padded)
        indptr = torch.tensor(
            [0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32
        )
        attn = e.runner.model.model.layers[0].self_attn
        self.wrapper.plan(
            self.qo,
            indptr.to(e.device),
            torch.cat(kv_indices),
            self.last,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            1,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        e = self.owner
        if not save_kv_cache or k is None or v is None:
            raise ValueError("AR decode requires fresh KV")
        e.runner.token_to_kv_pool.set_kv_buffer(
            layer, self.locations, k, v, layer.k_scale, layer.v_scale
        )
        out = self.wrapper.forward(
            q.view(-1, layer.tp_q_head_num, layer.head_dim),
            e.runner.token_to_kv_pool.get_kv_buffer(layer.layer_id),
            causal=True,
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

        e = self.owner
        with forward_context(ForwardContext(attn_backend=self)):
            out = e.runner.model(
                input_ids=self.tokens,
                positions=self.positions,
                forward_batch=self.batch,
            )
        token, score = e.top1(out.next_token_logits)
        return token, score, out.hidden_states if e.eagle else None


class ARDraftExecutor(NativeExecutor):
    def __init__(self, args):
        super().__init__(args, draft=True)
        self.eagle = args.draft_algorithm == "eagle3"
        self.states = {}
        self.hot_token_id = None
        if self.eagle:
            model = self.runner.model
            model.set_embed(
                load_checkpoint_tensor(args.model, "model.embed_tokens.weight")
            )
            if model.load_lm_head_from_target:
                model.set_embed_and_head(
                    model.model.embed_tokens.weight,
                    load_checkpoint_tensor(args.model, "lm_head.weight"),
                )
            self.hot_token_id = model.get_hot_token_id()
            if self.hot_token_id is not None:
                self.hot_token_id = self.hot_token_id.to(self.device)
        elif self.runner.model_config.hf_config.model_type != "qwen3":
            raise ValueError(
                "SBO-spectre standalone currently supports dense Qwen3 drafters"
            )
        self.worker.init_cuda_graphs(capture_decode_cuda_graph=False)
        self.workspace = torch.empty(
            512 * 1024**2, device=self.device, dtype=torch.uint8
        )
        self.grid = batch_buckets(self.request_count)
        self.steps = {}
        if self.graph_enabled:
            def make_state(bs):
                state = _StepBatch(self, bs)
                state.prepare([], [], None, None)
                return state

            self.steps = capture_cuda_buckets(self.device, self.grid, make_state)

    def top1(self, logits):
        logits = logits.float()
        maximum, token = logits.max(-1)
        if self.hot_token_id is not None:
            token = self.hot_token_id[token]
        return token, (maximum - torch.logsumexp(logits, -1)).exp()

    def context(self, ids, starts, rows, features=None):
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        counts = [len(row) for row in rows]
        if (
            not self.eagle
            and os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") != "1"
            and all(count == 1 for count in counts)
        ):
            return self.step(
                ids, starts,
                torch.tensor([row[0] for row in rows], device=self.device, dtype=torch.int64),
                None,
            )
        req_rows, positions, locations = self.geometry(ids, starts, counts)
        seq = [s + n for s, n in zip(starts, counts)]
        capture = CaptureHiddenMode.LAST if self.eagle else CaptureHiddenMode.NULL
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=len(ids),
            input_ids=torch.tensor(
                [t for row in rows for t in row], device=self.device, dtype=torch.int64
            ),
            req_pool_indices=req_rows,
            positions=positions,
            out_cache_loc=locations,
            seq_lens=torch.tensor(seq, device=self.device, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(seq, dtype=torch.int32),
            seq_lens_sum=sum(seq),
            capture_hidden_mode=capture,
            spec_info=EagleDraftInput(
                hidden_states=features, capture_hidden_mode=capture
            )
            if self.eagle
            else None,
            extend_num_tokens=sum(counts),
            extend_seq_lens=torch.tensor(counts, device=self.device, dtype=torch.int32),
            extend_prefix_lens=torch.tensor(
                starts, device=self.device, dtype=torch.int32
            ),
            extend_seq_lens_cpu=counts,
            extend_prefix_lens_cpu=list(starts),
            extend_logprob_start_lens_cpu=[0] * len(ids),
            extend_start_loc=torch.tensor(
                [sum(counts[:i]) for i in range(len(ids))],
                device=self.device,
                dtype=torch.int32,
            ),
        )
        out = self.runner.forward(batch).logits_output
        token, score = self.top1(out.next_token_logits)
        return token, score, out.hidden_states if self.eagle else None

    def step(self, ids, starts, tokens, hidden):
        state = bucket_state(
            self.steps, self.grid, len(ids), lambda bs: _StepBatch(self, bs)
        )
        state.prepare(ids, starts, tokens, hidden)
        result = run_bucket(state)
        return tuple(x[: len(ids)].clone() if x is not None else None for x in result)

    def __call__(self, message, values):
        if message["op"] == "reset":
            self.release(range(self.request_count))
            self.states.clear()
            return {}, {}
        if message["op"] != "sbo_spectre_draft":
            raise ValueError("AR SBO-spectre requires sbo_spectre_draft operation")
        ids, starts, counts = (
            message["request_ids"],
            message["starts"],
            message["counts"],
        )
        lengths, phase = message["anchor_lens"], message["phase"]
        if phase not in ("refresh", "overlap") or any(
            not 1 <= n <= self.window for n in lengths
        ):
            raise ValueError("invalid AR SBO-spectre spine")
        if phase == "refresh" and any(n != 1 for n in lengths):
            raise ValueError("AR refresh requires one confirmed bonus anchor")
        if len(set(ids)) != len(ids) or not (
            len(ids) == len(starts) == len(counts) == len(lengths)
        ):
            raise ValueError("invalid AR request geometry")
        if (
            values["tokens"].shape != (sum(counts),)
            or values["tokens"].dtype != torch.int64
        ):
            raise ValueError(
                "AR SBO-spectre needs the actual committed target input tokens"
            )
        anchors = values["anchors"]
        if anchors.shape != (len(ids), self.window) or not torch.equal(
            anchors[:, 0], values["bonus"]
        ):
            raise ValueError("AR SBO-spectre spine changed the confirmed bonus")
        # A bootstrap refresh and its first overlapped round resend the same
        # prompt packet. Start=0 is idempotent; explicit slot release is the
        # request-generation boundary, otherwise matching AR KV would be lost.
        for slot in set(message.get("release_slots", [])):
            self.release([slot])
            self.states.pop(slot, None)
        token_rows = [
            row.tolist() for row in torch.split(values["tokens"].cpu(), counts)
        ]
        spine_rows = [row[:n] for row, n in zip(anchors.cpu().tolist(), lengths)]
        prefixes = [s + n for s, n in zip(starts, counts)]
        for slot, start, row in zip(ids, starts, token_rows):
            self.states.setdefault(slot, RequestState()).confirm(start, row)
        desired = [
            self.states[slot].confirmed + spine for slot, spine in zip(ids, spine_rows)
        ]
        reused, recurrent, context_tokens = 0, 0, 0
        continuing, fresh = [], []
        if self.eagle:
            width = self.runner.model.model.fc.in_features
            if values["features"].shape != (sum(counts), width):
                raise ValueError(
                    "EAGLE3 target auxiliary features have incorrect width"
                )
            for i, slot in enumerate(ids):
                state = self.states[slot]
                # One final input was not fed when the previous candidate
                # block was returned. Its saved recurrent feature is enough
                # to resume after a fully matching spine. Shortened windows
                # and corrections need real-feature recovery instead.
                resume = (
                    getattr(self.args, "sbo_spectre_eagle_feature_policy", "rollback")
                    == "rollback"
                    and phase == "overlap"
                    and lengths[i] > 1
                    and state.hidden is not None
                    and len(desired[i]) == len(state.cached) + 1
                    and reusable_prefix(state.cached, desired[i], starts[i])
                    == len(state.cached)
                )
                (continuing if resume else fresh).append(i)
            token = torch.empty(len(ids), device=self.device, dtype=torch.int64)
            score = torch.empty(len(ids), device=self.device, dtype=torch.float32)
            hidden = torch.empty(
                (len(ids), self.runner.model_config.hidden_size),
                device=self.device,
                dtype=values["features"].dtype,
            )
            if continuing:
                t, p, h = self.step(
                    [ids[i] for i in continuing],
                    [len(desired[i]) - 2 for i in continuing],
                    torch.tensor(
                        [desired[i][-1] for i in continuing],
                        device=self.device,
                        dtype=torch.int64,
                    ),
                    torch.stack([self.states[ids[i]].hidden for i in continuing]),
                )
                token[continuing], score[continuing], hidden[continuing] = t, p, h
                recurrent += len(continuing)
                reused += sum(len(self.states[ids[i]].cached) - 1 for i in continuing)
            if fresh:
                feature_rows = torch.split(values["features"], counts)
                t, p, h = self.context(
                    [ids[i] for i in fresh],
                    [starts[i] for i in fresh],
                    [
                        shifted_eagle_tokens(token_rows[i], spine_rows[i][0])
                        for i in fresh
                    ],
                    torch.cat([feature_rows[i] for i in fresh]),
                )
                token[fresh], score[fresh], hidden[fresh] = t, p, h
                context_tokens = sum(counts[i] for i in fresh)
            # Recovery refreshes the real confirmed features, then consumes
            # the unverified spine using EAGLE's own predicted features.
            for depth in range(1, max(lengths)):
                active = [i for i in fresh if lengths[i] > depth]
                if not active:
                    continue
                inp = anchors[active, depth]
                t, p, h = self.step(
                    [ids[i] for i in active],
                    [prefixes[i] + depth - 1 for i in active],
                    inp,
                    hidden[active],
                )
                token[active], score[active], hidden[active] = t, p, h
                recurrent += len(active)
            decode_starts = [p + n - 1 for p, n in zip(prefixes, lengths)]
        else:
            reused_starts = [
                reusable_prefix(self.states[slot].cached, row, start)
                for slot, row, start in zip(ids, desired, starts)
            ]
            suffixes = [row[start:] for row, start in zip(desired, reused_starts)]
            reused = sum(reused_starts)
            context_tokens = sum(map(len, suffixes))
            token, score, hidden = self.context(ids, reused_starts, suffixes)
            decode_starts = [p + n for p, n in zip(prefixes, lengths)]
        for slot, row in zip(ids, desired):
            self.states[slot].cached = row
        proposed_count = self.window - 1 if phase == "refresh" else self.window
        proposed = torch.empty(
            (len(ids), proposed_count), device=self.device, dtype=torch.int64
        )
        scores = torch.empty_like(proposed, dtype=torch.float32)
        for depth in range(proposed_count):
            proposed[:, depth].copy_(token)
            scores[:, depth].copy_(score)
            if depth + 1 < proposed_count:
                token, score, hidden = self.step(
                    ids, [p + depth for p in decode_starts], token, hidden
                )
                recurrent += len(ids)
        if phase == "refresh":
            candidates = torch.cat((values["bonus"][:, None], proposed), dim=1)
            confidence = scores
        else:
            candidates, confidence = proposed, scores[:, 1:]
        for i, (slot, row) in enumerate(zip(ids, proposed[:, :-1].cpu().tolist())):
            self.states[slot].cached.extend(row)
            if self.eagle:
                self.states[slot].hidden = hidden[i].clone()
        return dict(
            confidence=confidence.cpu().tolist(),
            anchor_lens=list(lengths),
            draft_semantics="ar_rollforward",
            draft_algorithm=self.args.draft_algorithm,
            draft_graph=self.graph_enabled,
            draft_query_width=self.window,
            draft_query_positions=context_tokens + recurrent,
            ar_context_forward_tokens=context_tokens,
            ar_recurrent_forward_tokens=recurrent,
            ar_reused_kv_tokens=reused,
            target_feature_tokens=context_tokens if self.eagle else 0,
            target_feature_received_tokens=sum(counts) if self.eagle else 0,
            ar_eagle_rollforward_requests=len(continuing),
            ar_eagle_target_refresh_requests=len(fresh),
        ), {"candidates": candidates}
