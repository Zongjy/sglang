"""DFlash2 selector proposer: BoundedTopKHead (with lse_all) + Ragged Prefix Selector Walk.

Bridges DFlash2's CandidateSelector to both Native (dflash_worker_v2) and remote
TBO (psd_tbo/draft_executor) while supporting Verify-Cut, two-stage Draft-Cut,
and temp != 0 sparse Top-K proposal distributions.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from ..block_cut.frontier import (
    DRAFT_CUT_ROW_QUANTUM,
    active_frontier_swap_stats,
    boundary_probe_mask,
    lookup_head_ms,
    select_repair_budget,
    select_tbo_repair_budget,
)
from .protocol import BlockDraftProposal, DraftCapabilities, capabilities_for


def _transform_unary(
    logits: torch.Tensor,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: Optional[float] = None,
) -> torch.Tensor:
    out = logits.float()
    if output_multiplier != 1.0:
        out = out * float(output_multiplier)
    if final_logit_softcapping is not None:
        cap = float(final_logit_softcapping)
        out = torch.tanh(out / cap) * cap
    return out


def compute_topk_and_lse(
    hidden: torch.Tensor,
    lm_head_or_weight: Any,
    top_k: int,
    *,
    chunk_rows: Optional[int] = None,
    output_multiplier: float = 1.0,
    final_logit_softcapping: Optional[float] = None,
    num_org: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project hidden [N, H] -> (cand_ids [N, K], unary_logits [N, K], lse_all [N]).

    Computes exact full-vocabulary logsumexp `lse_all` alongside Top-K unary
    logits so downstream Verify-Cut / Draft-Cut confidence accounts for the
    probability mass outside Top-K. Supports both single-rank dense weights and
    vocab-sharded TP lm_head modules.
    """
    n = int(hidden.shape[0])
    if n == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int64, device=hidden.device),
            torch.empty((0, top_k), dtype=torch.float32, device=hidden.device),
            torch.empty((0,), dtype=torch.float32, device=hidden.device),
        )

    is_tensor_weight = isinstance(lm_head_or_weight, torch.Tensor)
    tp_size = 1
    shard = None
    if not is_tensor_weight:
        try:
            from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_world_size

            tp_size = get_tensor_model_parallel_world_size()
        except Exception:
            tp_size = 1
        shard = getattr(lm_head_or_weight, "shard_indices", None)

    def _project_chunk(h_chunk: torch.Tensor) -> torch.Tensor:
        if is_tensor_weight:
            w = lm_head_or_weight[:num_org] if num_org is not None else lm_head_or_weight
            return torch.matmul(h_chunk.to(w.dtype), w.T)
        quant_method = getattr(lm_head_or_weight, "quant_method", None)
        weight = getattr(lm_head_or_weight, "weight", None)
        use_quant = quant_method is not None and not hasattr(quant_method, "embedding") and weight is None
        if not use_quant and weight is not None:
            org = (
                int(shard.num_org_elements)
                if shard is not None
                else int(getattr(lm_head_or_weight, "org_vocab_size", weight.shape[0]))
            )
            if num_org is not None:
                org = min(org, int(num_org))
            return torch.matmul(h_chunk.to(weight.dtype), weight[:org].T)
        logits = lm_head_or_weight.quant_method.apply(lm_head_or_weight, h_chunk, None).contiguous()
        org = (
            int(shard.num_org_elements)
            if shard is not None
            else int(getattr(lm_head_or_weight, "org_vocab_size", logits.shape[-1]))
        )
        if logits.shape[-1] > org:
            logits[:, org:] = float("-inf")
        return logits

    step = int(chunk_rows) if chunk_rows and chunk_rows > 0 else n
    cand_parts, val_parts, lse_parts = [], [], []
    for start in range(0, n, step):
        logits = _project_chunk(hidden[start : start + step])
        logits_f = _transform_unary(
            logits,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )
        k_eff = min(int(top_k), int(logits_f.shape[-1]))
        vals, ids = torch.topk(logits_f, k_eff, dim=-1)
        lse_local = torch.logsumexp(logits_f, dim=-1)
        if tp_size > 1 and shard is not None:
            from sglang.srt.distributed import tensor_model_parallel_all_gather

            global_ids = ids.long() + int(shard.org_vocab_start_index)
            g_vals = tensor_model_parallel_all_gather(vals, dim=-1)
            g_ids = tensor_model_parallel_all_gather(global_ids, dim=-1)
            g_lse = tensor_model_parallel_all_gather(lse_local.unsqueeze(-1), dim=-1)
            top_vals, sel = torch.topk(g_vals, int(top_k), dim=-1)
            ids = torch.gather(g_ids, -1, sel).long()
            vals = top_vals
            lse_local = torch.logsumexp(g_lse, dim=-1)
        else:
            ids = ids.long()
        cand_parts.append(ids)
        val_parts.append(vals)
        lse_parts.append(lse_local)

    if len(cand_parts) == 1:
        return cand_parts[0], val_parts[0], lse_parts[0]
    return torch.cat(cand_parts, dim=0), torch.cat(val_parts, dim=0), torch.cat(lse_parts, dim=0)


def calibrated_selector_confidence(
    selected_scores: torch.Tensor,
    selected_idx: torch.Tensor,
    unary_logits: torch.Tensor,
    lse_all: torch.Tensor,
) -> torch.Tensor:
    """Compute exact lse_all-calibrated full-vocab confidence for selected Top-K tokens.

    Given:
      - selected_scores: [..., K] selector-adjusted scores s_c = unary_c + delta_c
      - selected_idx: [...] index in [0, K-1] of chosen token
      - unary_logits: [..., K] base unary logits over the K candidates
      - lse_all: [...] full-vocabulary logsumexp of base unary logits

    Computes:
      tail_sum = max(0, exp(lse_all) - sum_{c in TopK} exp(unary_c))
      conf = exp(s_{c*}) / (sum_{c in TopK} exp(s_c) + tail_sum)

    Properties:
      - When selector delta == 0, reduces identically to full-vocab softmax(logits)[c*].
      - When K == vocab_size, tail_sum == 0 and reduces identically to softmax(s)[c*].
      - Strictly bounded in [0, 1] and numerically stable in FP32.
    """
    scores_f = selected_scores.float()
    unary_f = unary_logits.float()
    lse_f = lse_all.float()

    chosen_score = scores_f.gather(-1, selected_idx.unsqueeze(-1)).squeeze(-1)
    max_s = scores_f.amax(dim=-1)
    m = torch.maximum(max_s, lse_f)

    # Shifted exponentials stay <= 1.0 (no overflow).
    exp_s_sum = torch.exp(scores_f - m.unsqueeze(-1)).sum(dim=-1)
    exp_u_sum = torch.exp(unary_f - m.unsqueeze(-1)).sum(dim=-1)
    exp_all = torch.exp(lse_f - m)
    tail_mass = (exp_all - exp_u_sum).clamp_min(0.0)

    denom = (exp_s_sum + tail_mass).clamp_min(1e-30)
    conf = torch.exp(chosen_score - m) / denom
    return conf.clamp(0.0, 1.0)


def ragged_prefix_selector_walk(
    selector: Any,
    *,
    hidden_states: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    lse_all: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    greedy_mask: Optional[torch.Tensor] = None,
    uniforms: Optional[torch.Tensor] = None,
    start_tokens: Optional[torch.Tensor] = None,
    start_pos: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Markov sequential selector walk over dense or ragged projected prefixes.

    Supports both full blocks (`valid_mask=None`) and ragged Stage-1/Stage-2
    prefix-closed masks (`valid_mask [B, depth]`), returning:
      - tokens:     [B, depth] int64 chosen tokens (0 where ~valid_mask)
      - confidence: [B, depth] float32 lse_all-calibrated confidence (-1 where ~valid_mask)
      - q_rows:     [B, depth, K] float32 exact Top-K proposal distribution
                    (one-hot for greedy rows, softmax(scores/T) for sampling rows,
                    0 where ~valid_mask)

    When `start_tokens` and `start_pos` are supplied (Stage-2 repair resume),
    positions `d < start_pos[b]` are preserved verbatim and the walk resumes from
    the Stage-1 boundary token without recomputing or altering Stage-1 choices.
    """
    bs, depth, top_k = candidate_ids.shape
    device = candidate_ids.device

    if valid_mask is None:
        valid_mask = torch.ones((bs, depth), dtype=torch.bool, device=device)
    if temperatures is None:
        temperatures = torch.ones((bs,), dtype=torch.float32, device=device)
    else:
        temperatures = temperatures.to(device=device, dtype=torch.float32).clamp_min(1e-5)
    if greedy_mask is None:
        greedy_mask = torch.ones((bs,), dtype=torch.bool, device=device)
    else:
        greedy_mask = greedy_mask.to(device=device, dtype=torch.bool)
    if uniforms is None:
        uniforms = torch.rand((bs, depth), dtype=torch.float32, device=device)
    else:
        uniforms = uniforms.to(device=device, dtype=torch.float32)

    proj_hidden = selector.hidden_projection(hidden_states)  # [B, depth, r]
    pred_table = selector.predecessor_codebook
    succ_table = selector.successor_codebook

    tokens = torch.zeros((bs, depth), dtype=torch.int64, device=device)
    confidence = torch.full((bs, depth), -1.0, dtype=torch.float32, device=device)
    q_rows = torch.zeros((bs, depth, top_k), dtype=torch.float32, device=device)

    prev_token = anchor_token_ids.to(device=device, dtype=torch.int64).clone()
    temps_col = temperatures.view(bs, 1)

    for d in range(depth):
        active = valid_mask[:, d]
        if start_pos is not None:
            resume_here = d >= start_pos
            step_active = active & resume_here
        else:
            step_active = active

        if not bool(step_active.any()):
            if start_tokens is not None and start_pos is not None:
                use_existing = d < start_pos
                prev_token = torch.where(use_existing, start_tokens[:, d], prev_token)
            continue

        cand_d = candidate_ids[:, d]  # [B, K]
        unary_d = unary_logits[:, d].float()  # [B, K]
        lse_d = lse_all[:, d].float()  # [B]

        pred_vec = pred_table[prev_token]  # [B, r]
        h_d = proj_hidden[:, d]  # [B, r]
        succ_vecs = succ_table[cand_d]  # [B, K, r]
        edge = torch.einsum("br,bkr->bk", pred_vec * h_d, succ_vecs).float()
        scores_d = unary_d + edge  # [B, K]

        # Greedy and sampling selection (matches CandidateSelector.sample_path exactly).
        probs_d = torch.softmax(scores_d / temps_col, dim=-1)
        sampled_idx = (
            uniforms[:, d : d + 1]
            .ge(probs_d.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        greedy_idx = scores_d.argmax(dim=-1)
        chosen_idx = torch.where(greedy_mask, greedy_idx, sampled_idx)
        chosen_tok = cand_d.gather(-1, chosen_idx.unsqueeze(-1)).squeeze(-1)

        q_d = torch.where(
            greedy_mask.unsqueeze(-1),
            F.one_hot(chosen_idx, top_k).float(),
            probs_d,
        )
        conf_d = calibrated_selector_confidence(
            scores_d, chosen_idx, unary_d, lse_d
        )

        tokens[:, d] = torch.where(step_active, chosen_tok, tokens[:, d])
        confidence[:, d] = torch.where(step_active, conf_d, confidence[:, d])
        q_rows[:, d] = torch.where(step_active.unsqueeze(-1), q_d, q_rows[:, d])

        if start_tokens is not None and start_pos is not None:
            use_existing = d < start_pos
            next_prev = torch.where(use_existing, start_tokens[:, d], chosen_tok)
            prev_token = torch.where(use_existing | step_active, next_prev, prev_token)
        else:
            prev_token = torch.where(step_active, chosen_tok, prev_token)

    return tokens, confidence, q_rows


class BoundedTopKHead:
    """Projects packed subsets of rows through lm_head to (cand_ids, unary_logits, lse_all).

    Mirrors BoundedDraftHead with fixed-size buckets (and optional CUDA graph
    capture + startup latency benchmarking `head_ms`) for DFlash2 Draft-Cut.
    """

    def __init__(
        self,
        lm_head_or_weight: Any,
        max_rows: int,
        top_k: int,
        *,
        row_quantum: int = DRAFT_CUT_ROW_QUANTUM,
        chunk_rows: Optional[int] = None,
        output_multiplier: float = 1.0,
        final_logit_softcapping: Optional[float] = None,
        num_org: Optional[int] = None,
        capture_graphs: bool = False,
    ) -> None:
        self.lm_head = lm_head_or_weight
        self.max_rows = int(max_rows)
        self.top_k = int(top_k)
        self.row_quantum = int(row_quantum)
        self.output_multiplier = float(output_multiplier)
        self.final_logit_softcapping = final_logit_softcapping
        self.num_org = num_org

        weight = (
            lm_head_or_weight
            if isinstance(lm_head_or_weight, torch.Tensor)
            else getattr(lm_head_or_weight, "weight", None)
        )
        if chunk_rows is None and weight is not None and weight.is_cuda:
            available, _ = torch.cuda.mem_get_info(weight.device)
            bytes_per_row = int(weight.shape[0]) * (weight.element_size() + 4)
            chunk_rows = max(64, int(available // max(1, 3 * bytes_per_row)))
        self.chunk_rows = chunk_rows

        grid = list(range(self.row_quantum, max(self.row_quantum, self.max_rows), self.row_quantum))
        if self.max_rows > 0 and self.max_rows % self.row_quantum == 0 and self.max_rows not in grid:
            grid.append(self.max_rows)
        self.buckets: dict[int, Any] = {rows: True for rows in grid}
        self.head_ms: dict[int, float] = {}

        if capture_graphs and weight is not None and weight.is_cuda and grid:
            self._capture_and_benchmark(weight, grid)

    def _capture_and_benchmark(self, weight: torch.Tensor, grid: list[int]) -> None:
        from ..psd_tbo.cuda_graph import capture_cuda_buckets, run_bucket

        head = self

        class _Bucket:
            def __init__(self, hidden_buf):
                self.hidden = hidden_buf

            def run_model(self):
                return compute_topk_and_lse(
                    self.hidden,
                    head.lm_head,
                    head.top_k,
                    chunk_rows=head.chunk_rows,
                    output_multiplier=head.output_multiplier,
                    final_logit_softcapping=head.final_logit_softcapping,
                    num_org=head.num_org,
                )

        hidden_buf = weight.new_zeros((grid[-1], weight.shape[1]))
        self.buckets = capture_cuda_buckets(
            weight.device, grid, lambda rows: _Bucket(hidden_buf[:rows])
        )
        stream = torch.cuda.current_stream(weight.device)
        for rows, state in self.buckets.items():
            run_bucket(state)
            samples = []
            for _ in range(3):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(stream)
                run_bucket(state)
                e1.record(stream)
                e1.synchronize()
                samples.append(e0.elapsed_time(e1))
            samples.sort()
            self.head_ms[int(rows)] = max(0.001, samples[1])

    def supports(self, pilot: int, repair: int) -> bool:
        return pilot in self.buckets and (repair == 0 or repair in self.buckets)

    def project(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = int(hidden.shape[0])
        state = self.buckets.get(rows)
        if state is not None and state is not True:
            from ..psd_tbo.cuda_graph import run_bucket

            state.hidden.copy_(hidden)
            return run_bucket(state)
        return compute_topk_and_lse(
            hidden,
            self.lm_head,
            self.top_k,
            chunk_rows=self.chunk_rows,
            output_multiplier=self.output_multiplier,
            final_logit_softcapping=self.final_logit_softcapping,
            num_org=self.num_org,
        )


def _resolve_sampling_tensors(
    sampling: Optional[list[Any]], batch: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    temps = torch.ones((batch,), dtype=torch.float32, device=device)
    greedy = torch.ones((batch,), dtype=torch.bool, device=device)
    if not sampling:
        return temps, greedy
    for i, params in enumerate(sampling[:batch]):
        if params is None:
            continue
        t = float(params[0])
        top_k = int(params[1]) if len(params) > 1 else 0
        if t > 0.0 and top_k != 1:
            temps[i] = max(t, 1e-5)
            greedy[i] = False
    return temps, greedy


class SelectorBlockProposer:
    """DFlash2 block proposer combining BoundedTopKHead (lse_all) + Ragged Prefix Selector Walk."""

    def __init__(
        self,
        *,
        selector: Any,
        topk_head: BoundedTopKHead,
        window: int = 16,
        capabilities: Optional[DraftCapabilities] = None,
    ) -> None:
        self.selector = selector
        self.topk_head = topk_head
        self.window = int(window)
        self.capabilities = capabilities or capabilities_for("dflash2")

    @property
    def head_ms(self) -> Optional[dict[int, float]]:
        return self.topk_head.head_ms or None

    def supports_bounded(self, pilot: int, repair: int) -> bool:
        return self.topk_head.supports(pilot, repair)

    def propose_dense(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        probe_limits: Optional[list[int]] = None,
        sampling: Optional[list[Any]] = None,
        captured: bool = False,
        temperatures: Optional[torch.Tensor] = None,
        greedy_mask: Optional[torch.Tensor] = None,
        uniforms: Optional[torch.Tensor] = None,
    ) -> BlockDraftProposal:
        del captured
        if hidden.ndim == 2:
            batch = hidden.shape[0] // self.window
            pred_hidden = hidden.view(batch, self.window, -1)[:, 1:, :].contiguous()
        else:
            batch = hidden.shape[0]
            pred_hidden = (
                hidden[:, 1:, :].contiguous()
                if hidden.shape[1] == self.window
                else hidden.contiguous()
            )
        depth = pred_hidden.shape[1]
        device = pred_hidden.device
        top_k = int(self.selector.top_k)

        cand_flat, unary_flat, lse_flat = self.topk_head.project(
            pred_hidden.reshape(batch * depth, -1)
        )
        cand_ids = cand_flat.view(batch, depth, top_k)
        unary_logits = unary_flat.view(batch, depth, top_k)
        lse_all = lse_flat.view(batch, depth)

        if probe_limits is not None:
            lim_t = torch.tensor(probe_limits, dtype=torch.int64, device=device)
            valid_mask = torch.arange(depth, device=device)[None, :] < lim_t[:, None]
            cand_limits = list(probe_limits)
        else:
            valid_mask = torch.ones((batch, depth), dtype=torch.bool, device=device)
            cand_limits = [depth] * batch

        if temperatures is None or greedy_mask is None:
            t_res, g_res = _resolve_sampling_tensors(sampling, batch, device)
            temperatures = t_res if temperatures is None else temperatures
            greedy_mask = g_res if greedy_mask is None else greedy_mask

        tokens, conf, q_rows = ragged_prefix_selector_walk(
            self.selector,
            hidden_states=pred_hidden,
            candidate_ids=cand_ids,
            unary_logits=unary_logits,
            lse_all=lse_all,
            anchor_token_ids=anchor_token_ids,
            valid_mask=valid_mask,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            uniforms=uniforms,
        )
        return BlockDraftProposal(
            tokens=tokens,
            confidence=conf.clamp_min(0.0),
            candidate_limits=cand_limits,
            candidate_ids=cand_ids,
            q_rows=q_rows,
        )

    def propose_bounded(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        limits: torch.Tensor,
        history: torch.Tensor,
        budget: int,
        pilot: int,
        repair: int,
        repair_ctx: Optional[dict[str, Any]] = None,
        sampling: Optional[list[Any]] = None,
        temperatures: Optional[torch.Tensor] = None,
        greedy_mask: Optional[torch.Tensor] = None,
        uniforms: Optional[torch.Tensor] = None,
        native_step_time_ms: Optional[float] = None,
        native_head_cost_fn: Optional[Callable[[int], float]] = None,
    ) -> BlockDraftProposal:
        """Two-stage prefix-pruned DFlash2 proposal with Stage-2 walk resume."""
        batch, depth, width = hidden.shape
        device = hidden.device
        count = batch * depth
        top_k = int(self.selector.top_k)

        flat_hidden = F.pad(hidden.reshape(count, width), (0, 0, 0, 1))
        cand_buf = torch.zeros((count + 1, top_k), dtype=torch.int64, device=device)
        unary_buf = torch.zeros((count + 1, top_k), dtype=torch.float32, device=device)
        lse_buf = torch.zeros((count + 1,), dtype=torch.float32, device=device)

        legal = torch.arange(depth, device=device)[None, :] < limits[:, None]

        def _project_mask(mask: torch.Tensor, capacity: int) -> None:
            if capacity <= 0:
                return
            valid, rows = mask.flatten().int().topk(capacity, sorted=False)
            rows = torch.where(valid.bool(), rows, count)
            c_ids, u_log, lse = self.topk_head.project(flat_hidden.index_select(0, rows))
            cand_buf.index_copy_(0, rows, c_ids)
            unary_buf.index_copy_(0, rows, u_log)
            lse_buf.index_copy_(0, rows, lse)

        if temperatures is None or greedy_mask is None:
            t_res, g_res = _resolve_sampling_tensors(sampling, batch, device)
            temperatures = t_res if temperatures is None else temperatures
            greedy_mask = g_res if greedy_mask is None else greedy_mask
        if uniforms is None:
            uniforms = torch.rand((batch, depth), dtype=torch.float32, device=device)

        # Stage 1: Pilot projection + prefix selector walk
        seed_mask = boundary_probe_mask(history, budget, legal)
        _project_mask(seed_mask, pilot)
        stage1_lens = seed_mask.sum(dim=1)

        cand_3d = cand_buf[:count].view(batch, depth, top_k)
        unary_3d = unary_buf[:count].view(batch, depth, top_k)
        lse_2d = lse_buf[:count].view(batch, depth)

        tokens, observed, q_rows = ragged_prefix_selector_walk(
            self.selector,
            hidden_states=hidden,
            candidate_ids=cand_3d,
            unary_logits=unary_3d,
            lse_all=lse_2d,
            anchor_token_ids=anchor_token_ids,
            valid_mask=seed_mask,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            uniforms=uniforms,
        )

        # Active-frontier swap stats + same-step repair budget selection
        order, swap_gains, positive, base_gain = active_frontier_swap_stats(
            observed, budget, legal
        )
        cum = swap_gains.cumsum(0)
        q = int(self.topk_head.row_quantum)
        sample_idx = torch.arange(q - 1, count, q, device=device)
        sampled = cum.index_select(0, sample_idx) if sample_idx.numel() else cum[:0]
        swap_vec = torch.cat((base_gain.reshape(1), positive.sum().float().reshape(1), sampled))
        swap_host = swap_vec.cpu().tolist()
        repair_demand = int(round(swap_host[1]))

        total_legal = int(limits.sum().item())
        actual_repair = int(repair)
        if isinstance(repair_ctx, dict) and self.head_ms:
            max_dense = min(int(repair_ctx.get("dense_rows", total_legal)), total_legal)
            actual_repair = select_tbo_repair_budget(
                swap_host[0],
                repair_demand,
                swap_host[2:],
                pilot_rows=pilot,
                dense_rows=max_dense,
                stage1_ms=float(repair_ctx.get("stage1_ms", 0.0)),
                head_ms_fn=lambda r: lookup_head_ms(self.head_ms, r),
                peer_verify_ms=float(repair_ctx.get("peer_verify_ms", 0.0)),
                aux_ms=float(repair_ctx.get("aux_ms", 0.0)),
                quantum=int(repair_ctx.get("quantum", q)),
                supported_buckets=self.topk_head.buckets,
            )
            if pilot + actual_repair > total_legal:
                actual_repair = 0
        elif native_step_time_ms is not None and native_head_cost_fn is not None:
            max_repair = max(0, total_legal - int(seed_mask.sum().item()))
            if repair_demand > 0 and max_repair > 0:
                full_cum = cum.cpu().tolist()
                buckets = [c for c in sorted(self.topk_head.buckets) if 0 < c <= max_repair]
                if not buckets:
                    buckets = list(range(1, min(repair_demand, max_repair) + 1))
                actual_repair = select_repair_budget(
                    swap_host[0],
                    full_cum,
                    min(repair_demand, max_repair),
                    buckets,
                    lambda r: float(native_step_time_ms) + (float(native_head_cost_fn(r)) if r > 0 else 0.0),
                )
            else:
                actual_repair = 0

        # Stage 2: Repair projection + suffix-only selector walk resume
        repair_mask = torch.zeros_like(seed_mask)
        if actual_repair > 0 and repair_demand > 0:
            rank = torch.arange(count, device=device)
            take = positive & (rank < actual_repair)
            repair_mask = torch.zeros_like(take).scatter_(0, order, take).view(depth, batch).T
            # Ensure prefix-closure (active_frontier_swap_stats is already prefix-closed on legal).
            _project_mask(repair_mask, actual_repair)

            combined_mask = seed_mask | repair_mask
            cand_3d = cand_buf[:count].view(batch, depth, top_k)
            unary_3d = unary_buf[:count].view(batch, depth, top_k)
            lse_2d = lse_buf[:count].view(batch, depth)

            ext_tokens, ext_conf, ext_q = ragged_prefix_selector_walk(
                self.selector,
                hidden_states=hidden,
                candidate_ids=cand_3d,
                unary_logits=unary_3d,
                lse_all=lse_2d,
                anchor_token_ids=anchor_token_ids,
                valid_mask=combined_mask,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
                uniforms=uniforms,
                start_tokens=tokens,
                start_pos=stage1_lens,
            )
            tokens = torch.where(repair_mask, ext_tokens, tokens)
            observed = torch.where(repair_mask, ext_conf, observed)
            q_rows = torch.where(repair_mask.unsqueeze(-1), ext_q, q_rows)

        total_mask = seed_mask | repair_mask
        lengths = total_mask.sum(dim=1)
        repairs = repair_mask.sum(dim=1)
        layout = torch.stack((lengths, repairs), dim=1).cpu().tolist()
        cand_limits = [int(row[0]) for row in layout]
        repair_exec = sum(int(row[1]) for row in layout)
        return BlockDraftProposal(
            tokens=tokens,
            confidence=observed.clamp_min(0.0),
            candidate_limits=cand_limits,
            candidate_ids=cand_3d,
            q_rows=q_rows,
            pilot_rows=pilot,
            repair_rows_budget=actual_repair,
            repair_rows_executed=repair_exec,
            swap_host=swap_host,
        )
