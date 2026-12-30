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
    prior_survival_mask,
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

    use_cuda_fast = (
        hidden.is_cuda
        and float(output_multiplier) > 0.0
        and (final_logit_softcapping is None or float(final_logit_softcapping) > 0.0)
    )
    fi_top_k = None
    triton_lse = None
    if use_cuda_fast:
        try:
            from flashinfer import top_k as _fi_top_k

            fi_top_k = _fi_top_k
        except Exception:
            fi_top_k = None
        try:
            from sglang.kernels.ops.speculative.dflash import online_lse_triton as _triton_lse

            triton_lse = _triton_lse
        except Exception:
            triton_lse = None

    step = int(chunk_rows) if chunk_rows and chunk_rows > 0 else n
    cand_parts, val_parts, lse_parts = [], [], []
    for start in range(0, n, step):
        logits = _project_chunk(hidden[start : start + step])
        k_eff = min(int(top_k), int(logits.shape[-1]))
        if triton_lse is not None:
            logits_c = logits.contiguous()
            lse_local = triton_lse(
                logits_c,
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
            )
            if fi_top_k is not None and k_eff < int(logits_c.shape[-1]):
                raw_vals, ids = fi_top_k(
                    logits_c, k_eff, sorted=True, deterministic=False
                )
                vals = _transform_unary(
                    raw_vals,
                    output_multiplier=output_multiplier,
                    final_logit_softcapping=final_logit_softcapping,
                )
            else:
                raw_vals, ids = torch.topk(logits_c, k_eff, dim=-1)
                vals = _transform_unary(
                    raw_vals,
                    output_multiplier=output_multiplier,
                    final_logit_softcapping=final_logit_softcapping,
                )
        else:
            logits_f = _transform_unary(
                logits,
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
            )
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


def pre_sample_selector_confidence(
    transition_scores: torch.Tensor,
    pi_prev: torch.Tensor,
    unary_logits: torch.Tensor,
    lse_all: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-sample lossless confidence and next Markov marginal pi_d.

    For greedy rows (`greedy_mask == True`), `pi_prev` is one-hot on the deterministic
    predecessor and this reduces identically to `calibrated_selector_confidence` at
    `argmax(scores)`. For stochastic rows (`T > 0`), computes the exact pre-sample
    Rao-Blackwellized expected calibrated confidence:
        conf_d = sum_p pi_{d-1}(p) sum_c q_T(c | p) P_cal(c | p)
    which has ZERO dependence on random sampling uniforms `u_d`, ensuring downstream
    Draft-Cut and Verify-Cut preserve exact lossless target distributions at T > 0.
    """
    scores_f = transition_scores.float()
    unary_f = unary_logits.float()
    lse_f = lse_all.float()
    temps = temperatures.float().clamp_min(1e-5).view(-1, 1, 1)

    q_stoch = torch.softmax(scores_f / temps, dim=-1)
    g_idx = scores_f.argmax(dim=-1)
    q_greedy = F.one_hot(g_idx, scores_f.shape[-1]).float()
    q_trans = torch.where(greedy_mask.view(-1, 1, 1), q_greedy, q_stoch)

    max_s = scores_f.amax(dim=-1)
    m = torch.maximum(max_s, lse_f.unsqueeze(-1))
    exp_s = torch.exp(scores_f - m.unsqueeze(-1))
    exp_u_sum = torch.exp(unary_f.unsqueeze(1) - m.unsqueeze(-1)).sum(dim=-1)
    tail_mass = (torch.exp(lse_f.unsqueeze(-1) - m) - exp_u_sum).clamp_min(0.0)
    denom = (exp_s.sum(dim=-1) + tail_mass).clamp_min(1e-30)
    p_cal = exp_s / denom.unsqueeze(-1)

    c_per_pred = (q_trans * p_cal).sum(dim=-1)
    conf_d = (pi_prev * c_per_pred).sum(dim=-1).clamp(0.0, 1.0)
    next_pi = torch.bmm(pi_prev.unsqueeze(1), q_trans).squeeze(1)
    return conf_d, next_pi


def _build_transition_lattice(
    selector: Any,
    *,
    hidden_states: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute [B, depth, K, K] transition scores in one batched GEMM without Python loops."""
    bs, depth, top_k = candidate_ids.shape
    proj_hidden = selector.hidden_projection(hidden_states)
    keys = selector.successor_codebook[candidate_ids]
    anchor_expanded = anchor_token_ids.to(dtype=torch.int64, device=candidate_ids.device)[
        :, None, None
    ].expand(bs, 1, top_k)
    if depth > 1:
        pred_ids = torch.cat([anchor_expanded, candidate_ids[:, :-1]], dim=1)
    else:
        pred_ids = anchor_expanded
    predecessors = selector.predecessor_codebook[pred_ids]
    queries = (predecessors * proj_hidden.unsqueeze(2)).float()
    edges = torch.matmul(queries, keys.float().transpose(-1, -2))
    return unary_logits.float().unsqueeze(2) + edges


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
    """Zero-sync Markov selector walk with pre-sample lossless confidence.

    Supports both full blocks (`valid_mask=None`) and ragged Stage-1/Stage-2
    prefix-closed masks (`valid_mask [B, depth]`), returning:
      - tokens:     [B, depth] int64 chosen tokens (0 where ~step_active)
      - confidence: [B, depth] float32 pre-sample lse_all-calibrated confidence
                    (-1 where ~step_active; independent of sampling uniforms at T > 0)
      - q_rows:     [B, depth, K] float32 exact Top-K proposal distribution
                    (one-hot for greedy rows, softmax(scores/T) for sampling rows,
                    0 where ~step_active)
    """
    bs, depth, top_k = candidate_ids.shape
    device = candidate_ids.device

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

    if bs == 0 or depth == 0:
        return (
            torch.zeros((bs, depth), dtype=torch.int64, device=device),
            torch.full((bs, depth), -1.0, dtype=torch.float32, device=device),
            torch.zeros((bs, depth, top_k), dtype=torch.float32, device=device),
        )

    scores = _build_transition_lattice(
        selector,
        hidden_states=hidden_states,
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        anchor_token_ids=anchor_token_ids,
    )

    if scores.is_cuda and top_k <= 64:
        from sglang.kernels.ops.speculative.dflash import ragged_selector_walk_triton

        return ragged_selector_walk_triton(
            candidate_ids=candidate_ids,
            scores=scores,
            unary_logits=unary_logits,
            lse_all=lse_all,
            uniforms=uniforms,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            valid_mask=valid_mask,
            start_tokens=start_tokens,
            start_pos=start_pos,
        )

    if valid_mask is None:
        valid_mask_b = torch.ones((bs, depth), dtype=torch.bool, device=device)
    else:
        valid_mask_b = valid_mask.to(device=device, dtype=torch.bool)
    has_start = start_tokens is not None and start_pos is not None
    s_pos = (
        start_pos.to(device=device, dtype=torch.int64)
        if has_start
        else torch.zeros((bs,), dtype=torch.int64, device=device)
    )

    tokens = torch.zeros((bs, depth), dtype=torch.int64, device=device)
    confidence = torch.full((bs, depth), -1.0, dtype=torch.float32, device=device)
    q_rows = torch.zeros((bs, depth, top_k), dtype=torch.float32, device=device)

    prev_idx = torch.zeros((bs,), dtype=torch.int64, device=device)
    pi = torch.zeros((bs, top_k), dtype=torch.float32, device=device)
    pi[:, 0] = 1.0
    temps_col = temperatures.view(bs, 1)
    batch_idx = torch.arange(bs, device=device)

    for d in range(depth):
        is_valid = valid_mask_b[:, d]
        in_prefix = (d < s_pos) if has_start else torch.zeros_like(is_valid)
        step_active = is_valid & (~in_prefix)

        cand_d = candidate_ids[:, d]
        unary_d = unary_logits[:, d].float()
        lse_d = lse_all[:, d].float()

        if d == 0:
            conf_d, next_pi = pre_sample_selector_confidence(
                scores[:, 0, :1, :],
                pi[:, :1],
                unary_d,
                lse_d,
                temperatures,
                greedy_mask,
            )
        else:
            conf_d, next_pi = pre_sample_selector_confidence(
                scores[:, d, :, :],
                pi,
                unary_d,
                lse_d,
                temperatures,
                greedy_mask,
            )
        pi = torch.where(is_valid.unsqueeze(-1), next_pi, pi)

        scores_d = scores[batch_idx, d, prev_idx]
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

        tokens[:, d] = torch.where(step_active, chosen_tok, tokens[:, d])
        confidence[:, d] = torch.where(step_active, conf_d, confidence[:, d])
        q_rows[:, d] = torch.where(step_active.unsqueeze(-1), q_d, q_rows[:, d])

        if has_start:
            st_tok = start_tokens[:, d].to(device=device, dtype=torch.int64)
            matches = cand_d == st_tok.unsqueeze(-1)
            has_m = matches.any(dim=-1)
            m_idx = matches.int().argmax(dim=-1)
            prefix_idx = torch.where(has_m, m_idx, prev_idx)
            prev_idx = torch.where(
                in_prefix, prefix_idx, torch.where(step_active, chosen_idx, prev_idx)
            )
            fallback_pi = F.one_hot(prev_idx.clamp(0, top_k - 1), top_k).float()
            pi = torch.where((in_prefix & (~is_valid)).unsqueeze(-1), fallback_pi, pi)
        else:
            prev_idx = torch.where(step_active, chosen_idx, prev_idx)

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
            bytes_per_row = int(weight.shape[0]) * weight.element_size()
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
        priors: Optional[torch.Tensor] = None,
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
        if priors is None:
            priors = torch.full((batch,), 0.5, dtype=torch.float32, device=device)
        seed_mask = prior_survival_mask(priors, pilot, legal)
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

        # Stage 2: Fixed-capacity active-frontier repair + suffix-only selector walk resume
        swap_host = None
        actual_repair = int(repair)
        repair_mask = torch.zeros_like(seed_mask)
        if actual_repair > 0:
            order, _, positive, _ = active_frontier_swap_stats(observed, budget, legal)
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


    def propose_online(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        limits: torch.Tensor,
        stage1_mask: torch.Tensor,
        cap_p: int,
        verify_grid: list,
        paired: bool = False,
        draft_base_ms: float = 0.0,
        peer_verify_ms: Optional[float] = None,
        peer_draft_ms: Optional[float] = None,
        sampling=None,
        temperatures: Optional[torch.Tensor] = None,
        greedy_mask: Optional[torch.Tensor] = None,
        uniforms: Optional[torch.Tensor] = None,
        impute: str = "mean",
        plateau_tol: float = 0.05,
    ) -> BlockDraftProposal:
        """Online V2 two-stage DFlash2 proposal with suffix-only selector walk resume."""
        from ..block_cut.online_rk import extract_repair_plateaus, select_online_rk_exact

        batch, depth, width = hidden.shape
        device = hidden.device
        count = batch * depth
        top_k = int(self.selector.top_k)

        flat_hidden = F.pad(hidden.reshape(count, width), (0, 0, 0, 1))
        cand_buf = torch.zeros((count + 1, top_k), dtype=torch.int64, device=device)
        unary_buf = torch.zeros((count + 1, top_k), dtype=torch.float32, device=device)
        lse_buf = torch.zeros((count + 1,), dtype=torch.float32, device=device)
        legal = torch.arange(depth, device=device)[None, :] < limits[:, None]

        def _eval_rows(row_indices: torch.Tensor, capacity: int) -> None:
            m = int(row_indices.numel())
            if capacity <= 0 or m <= 0:
                return
            if m < capacity:
                pad = torch.full((capacity - m,), count, dtype=torch.int64, device=device)
                rows = torch.cat([row_indices, pad], dim=0)
            else:
                rows = row_indices[:capacity]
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

        # Stage 1: projection + prefix selector walk
        s1_idx = torch.nonzero(stage1_mask.reshape(-1), as_tuple=False).squeeze(1)
        _eval_rows(s1_idx, cap_p)
        stage1_lens = stage1_mask.sum(dim=1)
        p_eval = int(s1_idx.numel())
        legal_total = int(legal.sum().item())
        u_cnt = max(0, legal_total - p_eval)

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
            valid_mask=stage1_mask,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            uniforms=uniforms,
        )

        # Stage 2: Online exact (R*, K*) swap-gain grid search + suffix-only selector walk resume
        cap_r = 0
        repair_mask = torch.zeros_like(stage1_mask)
        if u_cnt > 0 and verify_grid:
            if impute == "boundary":
                fill_c = observed.gather(1, (stage1_lens - 1).clamp_min(0)[:, None]).squeeze(1).clamp(0.0, 1.0)
            else:
                s1_sum = (observed.clamp_min(0.0) * stage1_mask.float()).sum(dim=1)
                fill_c = (s1_sum / stage1_lens.float().clamp_min(1.0)).clamp(0.0, 1.0)
            fill_c = torch.where(stage1_lens > 0, fill_c, torch.zeros_like(fill_c))

            est_conf = torch.where(
                stage1_mask, observed.clamp(0.0, 1.0), fill_c[:, None].expand(batch, depth)
            )
            est_conf = est_conf.masked_fill(~legal, 0.0)
            est_surv = torch.cumprod(est_conf.to(torch.float32), dim=1)

            a_vals = est_surv[stage1_mask].sort(descending=True).values
            rem_mask = legal & (~stage1_mask)
            b_scores = est_surv.masked_fill(~rem_mask, -1.0)
            b_vals, b_order = b_scores.T.contiguous().flatten().sort(descending=True, stable=True)

            head_ms = self.head_ms or {}
            capacities = sorted(self.topk_head.buckets)
            head_p_ms = float(head_ms.get(cap_p, 0.0))
            r_candidates = extract_repair_plateaus(
                head_ms, capacities, u_cnt, rel_tol=plateau_tol, max_points=8
            )
            best_eff_r, best_cap_r, _ = select_online_rk_exact(
                a_vals=a_vals,
                b_vals=b_vals,
                bs=batch,
                p_eval=p_eval,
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
                _eval_rows(row_major, cap_r)
                repair_mask.reshape(-1).index_fill_(0, row_major, True)

                combined_mask = stage1_mask | repair_mask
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

        total_mask = stage1_mask | repair_mask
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
            pilot_rows=int(cap_p),
            repair_rows_budget=int(cap_r),
            repair_rows_executed=repair_exec,
        )
