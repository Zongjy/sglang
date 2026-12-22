"""Target model executor for two-microbatch parallel block verification."""

import time

import torch
import torch.nn.functional as F

from ..block_proposer import draft_capabilities
from .executor_base import (
    NativeExecutor,
    TargetFeatureProjector,
    draft_algorithm,
    draft_tensors,
    greedy_commit,
)




def _top_p_mask_1d_or_2d(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cumsum = sorted_probs.cumsum(dim=-1)
    remove = (cumsum - sorted_probs) > float(top_p)
    remove[..., 0] = False
    keep_sorted = ~remove
    mask = torch.zeros_like(keep_sorted)
    mask.scatter_(-1, sorted_idx, keep_sorted)
    return mask


def _target_probs_row(logits_row: torch.Tensor, params) -> torch.Tensor:
    """Compute filtered and renormalized target probabilities matching native SGLang sampler semantics."""
    temperature, top_k, top_p, min_p = params
    scaled = logits_row.float() / max(float(temperature), 1e-5)
    raw = torch.softmax(scaled, dim=-1)
    vocab = int(raw.shape[-1])
    has_k = top_k is not None and 0 < int(top_k) < vocab
    has_p = top_p is not None and 0.0 < float(top_p) < 1.0
    has_mp = min_p is not None and float(min_p) > 0.0

    if has_mp:
        # Native sampler min-p order: top_k_renorm -> top_p_renorm -> min_p filter -> renorm.
        probs = raw
        if has_k:
            k = int(top_k)
            top_vals, top_idx = torch.topk(probs, k, dim=-1)
            filtered = torch.zeros_like(probs).scatter_(-1, top_idx, top_vals)
            probs = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        if has_p:
            tp_mask = _top_p_mask_1d_or_2d(probs, float(top_p))
            filtered = probs.masked_fill(~tp_mask, 0.0)
            probs = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        thresh = float(min_p) * probs.amax(dim=-1, keepdim=True)
        filtered = probs.masked_fill(probs < thresh, 0.0)
        total = filtered.sum(dim=-1, keepdim=True)
        return torch.where(total > 0, filtered / total.clamp_min(1e-30), raw)

    if not has_k and not has_p:
        return raw

    # Native sampler non-min-p order: filter_apply_order="joint" on raw probabilities.
    keep_mask = None
    if has_k:
        _, top_idx = torch.topk(raw, int(top_k), dim=-1)
        keep_mask = torch.zeros(raw.shape, dtype=torch.bool, device=raw.device)
        keep_mask.scatter_(-1, top_idx, True)
    if has_p:
        tp_mask = _top_p_mask_1d_or_2d(raw, float(top_p))
        keep_mask = tp_mask if keep_mask is None else (keep_mask & tp_mask)

    filtered = raw.masked_fill(~keep_mask, 0.0)
    total = filtered.sum(dim=-1, keepdim=True)
    return torch.where(total > 0, filtered / total.clamp_min(1e-30), raw)


def _build_sampled_target_probs_cuda(
    logits: torch.Tensor,
    sampled_items: list[tuple[int, int, float, int, float, float]],
) -> torch.Tensor:
    """Batch-compute filtered target probability rows on CUDA via FlashInfer without torch.sort or syncs."""
    from flashinfer.sampling import (
        softmax,
        top_k_renorm_probs,
        top_p_renorm_probs,
    )

    vocab = int(logits.shape[-1])
    device = logits.device
    total_sampled_rows = sum(item[1] for item in sampled_items)

    def _copy_host_vec(values, dtype):
        host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
        return host.to(device, non_blocking=True)

    def _row_param(values, counts, dtype):
        if all(v == values[0] for v in values):
            return values[0]
        expanded = [v for v, c in zip(values, counts) for _ in range(c)]
        return _copy_host_vec(expanded, dtype)

    groups: dict[str, list[tuple[int, int, int, float, int, float, float]]] = {
        "pure": [],
        "joint": [],
        "min_p": [],
    }
    prob_cursor = 0
    for orig_start, count, temp, tk, tp, mp in sampled_items:
        eff_k = min(tk, vocab) if tk > 0 else vocab
        mode = "pure"
        if mp > 0.0:
            mode = "min_p"
        elif eff_k < vocab or tp < 1.0:
            mode = "joint"
        groups[mode].append((orig_start, prob_cursor, count, temp, eff_k, tp, mp))
        prob_cursor += count

    out_probs = None
    for mode, items in groups.items():
        if not items:
            continue
        orig_starts, prob_starts, g_counts, temps, tks, tps, mps = zip(*items)
        g_rows = sum(g_counts)
        if g_rows == logits.shape[0] and orig_starts[0] == 0 and len(items) == 1:
            selected = logits
        elif (
            g_rows == logits.shape[0]
            and all(
                orig_starts[j] == (0 if j == 0 else orig_starts[j - 1] + g_counts[j - 1])
                for j in range(len(items))
            )
        ):
            selected = logits
        else:
            src_rows = [
                r
                for s, c in zip(orig_starts, g_counts)
                for r in range(s, s + c)
            ]
            selected = logits.index_select(0, _copy_host_vec(src_rows, torch.int64))

        temp_arg = _row_param(temps, g_counts, torch.float32)
        probs = softmax(selected, temperature=temp_arg)

        if mode == "min_p":
            if any(k < vocab for k in tks):
                probs = top_k_renorm_probs(probs, _row_param(tks, g_counts, torch.int32))
            if any(p < 1.0 for p in tps):
                probs = top_p_renorm_probs(probs, _row_param(tps, g_counts, torch.float32))
            mp_arg = _row_param(mps, g_counts, torch.float32)
            mp_col = mp_arg.view(-1, 1) if isinstance(mp_arg, torch.Tensor) else float(mp_arg)
            thresh = mp_col * probs.amax(dim=-1, keepdim=True)
            probs = probs.masked_fill(probs < thresh, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        elif mode == "joint":
            has_any_k = any(k < vocab for k in tks)
            has_any_p = any(p < 1.0 for p in tps)
            if has_any_k and not has_any_p:
                probs = top_k_renorm_probs(probs, _row_param(tks, g_counts, torch.int32))
            elif has_any_p and not has_any_k:
                probs = top_p_renorm_probs(probs, _row_param(tps, g_counts, torch.float32))
            elif has_any_k and has_any_p:
                tk_p = top_k_renorm_probs(probs, _row_param(tks, g_counts, torch.int32))
                tp_p = top_p_renorm_probs(probs, _row_param(tps, g_counts, torch.float32))
                joint = probs.masked_fill((tk_p <= 0.0) | (tp_p <= 0.0), 0.0)
                probs = joint / joint.sum(dim=-1, keepdim=True).clamp_min(1e-30)

        if g_rows == total_sampled_rows and prob_starts[0] == 0 and all(
            prob_starts[j] == (0 if j == 0 else prob_starts[j - 1] + g_counts[j - 1])
            for j in range(len(items))
        ):
            return probs

        if out_probs is None:
            out_probs = torch.empty(
                (total_sampled_rows, vocab), dtype=torch.float32, device=device
            )
        dst_rows = [
            r
            for ps, c in zip(prob_starts, g_counts)
            for r in range(ps, ps + c)
        ]
        out_probs.index_copy_(0, _copy_host_vec(dst_rows, torch.int64), probs)

    return out_probs


def sparse_topk_rejection_accept(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    keep: list[int],
    sampling: list,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact Top-K sparse rejection sampling returning VerifyWorkspace-compatible predictions."""
    total_rows = int(sum(keep))
    device = target_logits.device
    if total_rows != int(target_logits.shape[0]):
        raise ValueError("target_logits row count must match sum(keep)")
    if total_rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    if generator is None:
        generator = torch.Generator(device=device).manual_seed(0x5053445F53504152)

    sampled_items: list[tuple[int, int, float, int, float, float]] = []
    req_indices_list: list[int] = []
    out_offsets_list: list[int] = []
    prob_offsets_list: list[int] = []
    counts_list: list[int] = []
    greedy_rows: list[int] = []

    offset = 0
    prob_offset = 0
    for i, count in enumerate(keep):
        c_int = int(count)
        if c_int <= 0:
            continue
        params = sampling[i] if sampling and i < len(sampling) else None
        is_greedy = (
            params is None
            or float(params[0]) <= 0.0
            or (len(params) > 1 and int(params[1]) == 1)
        )
        if is_greedy:
            greedy_rows.extend(range(offset, offset + c_int))
        else:
            temp = max(float(params[0]), 1e-5)
            tk = int(params[1]) if len(params) > 1 and params[1] is not None else 0
            tp = float(params[2]) if len(params) > 2 and params[2] is not None else 1.0
            mp = float(params[3]) if len(params) > 3 and params[3] is not None else 0.0
            sampled_items.append((offset, c_int, temp, tk, tp, mp))
            req_indices_list.append(i)
            out_offsets_list.append(offset)
            prob_offsets_list.append(prob_offset)
            counts_list.append(c_int)
            prob_offset += c_int
        offset += c_int

    if not sampled_items:
        return target_logits.argmax(dim=-1)

    if target_logits.is_cuda:
        from sglang.kernels.ops.speculative.dflash import (
            ragged_sparse_topk_rejection_triton,
        )

        predictions = (
            target_logits.argmax(dim=-1)
            if greedy_rows
            else torch.empty((total_rows,), dtype=torch.int64, device=device)
        )
        sampled_probs = _build_sampled_target_probs_cuda(target_logits, sampled_items)
        n_sampled = len(req_indices_list)
        window = int(candidates.shape[1])
        coins = torch.rand(
            (n_sampled, max(1, window)),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        meta_host = torch.tensor(
            [req_indices_list, out_offsets_list, prob_offsets_list, counts_list],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        meta_dev = meta_host.to(device, non_blocking=True)
        cand_dev = (
            candidates
            if candidates.device == device and candidates.dtype == torch.int64
            else candidates.to(device=device, dtype=torch.int64)
        )
        cids_dev = (
            candidate_ids
            if candidate_ids.device == device and candidate_ids.dtype == torch.int64
            else candidate_ids.to(device=device, dtype=torch.int64)
        )
        q_dev = (
            q_rows
            if q_rows.device == device and q_rows.dtype == torch.float32
            else q_rows.to(device=device, dtype=torch.float32)
        )
        ragged_sparse_topk_rejection_triton(
            predictions=predictions,
            candidates=cand_dev,
            sampled_probs=sampled_probs,
            candidate_ids=cids_dev,
            q_rows=q_dev,
            coins=coins,
            req_indices=meta_dev[0],
            out_offsets=meta_dev[1],
            prob_offsets=meta_dev[2],
            counts=meta_dev[3],
        )
        return predictions

    # CPU fallback (used in CPU unit tests)
    predictions = torch.empty((total_rows,), dtype=torch.int64, device=device)
    cand_dev = candidates.to(device=device, dtype=torch.int64)
    cids_dev = candidate_ids.to(device=device, dtype=torch.int64)
    q_dev = q_rows.to(device=device, dtype=torch.float32)

    offset = 0
    for i, count in enumerate(keep):
        params = sampling[i] if sampling and i < len(sampling) else None
        is_greedy = (
            params is None
            or float(params[0]) <= 0.0
            or (len(params) > 1 and int(params[1]) == 1)
        )
        if is_greedy:
            predictions[offset : offset + count] = target_logits[
                offset : offset + count
            ].argmax(dim=-1)
            offset += count
            continue

        rejected = False
        for t in range(count - 1):
            p_t = _target_probs_row(target_logits[offset + t], params)
            draft_tok = cand_dev[i, t + 1]
            row_cids = cids_dev[i, t]
            row_q = q_dev[i, t]
            match_mask = row_cids == draft_tok
            q_x = (row_q * match_mask.float()).sum()
            p_x = p_t[draft_tok]
            if q_x.item() <= 0.0:
                accept_prob = 0.0
            else:
                accept_prob = min(1.0, float((p_x / q_x).item()))
            u = float(torch.rand((), generator=generator, device=device).item())
            if u <= accept_prob:
                predictions[offset + t] = draft_tok
            else:
                residual = p_t.clone()
                residual.scatter_add_(0, row_cids, -row_q)
                residual.clamp_min_(0.0)
                residual[draft_tok] = 0.0
                res_sum = residual.sum()
                if res_sum.item() > 1e-12:
                    bonus = torch.multinomial(
                        residual / res_sum, 1, generator=generator
                    ).squeeze(0)
                else:
                    fallback = p_t.clone()
                    fallback[draft_tok] = 0.0
                    f_sum = fallback.sum()
                    if f_sum.item() > 1e-12:
                        bonus = torch.multinomial(
                            fallback / f_sum, 1, generator=generator
                        ).squeeze(0)
                    else:
                        bonus = (draft_tok + 1) % target_logits.shape[-1]
                predictions[offset + t] = bonus
                if t + 1 < count:
                    predictions[offset + t + 1 : offset + count] = bonus
                rejected = True
                break

        if not rejected:
            p_bonus = _target_probs_row(target_logits[offset + count - 1], params)
            bonus = torch.multinomial(p_bonus, 1, generator=generator).squeeze(0)
            predictions[offset + count - 1] = bonus
        offset += count

    return predictions

class TargetExecutor(NativeExecutor):
    def __init__(self, args, rank):
        super().__init__(args, draft=False, rank=rank)
        self.target_sampling_generator = None
        from .execution import VerifyWorkspace

        self.verify_workspace = VerifyWorkspace(
            self.device, self.request_count, self.window
        )

        if getattr(args, "async_overlap", None) is not None:
            split = (self.request_count + 1) // 2
            self.lane_workspaces = [
                VerifyWorkspace(self.device, split, self.window) for _ in range(2)
            ]
        self.feature_projector = None
        if self.capabilities.supports_target_fc_projection and self.capture_target_features:
            try:
                self.feature_projector = TargetFeatureProjector(
                    args.draft_model, device=self.device, rank=rank
                )
            except ValueError:
                self.feature_projector = None

    def stage_verify(self, lane_index, candidates, keep):
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        tokens = self.lane_workspaces[lane_index].prepare(candidates, keep)
        layout = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=keep, device=self.device, grid=self.verify_graph_grid() or [sum(keep)]
        )
        event = torch.cuda.Event()
        event.record()
        return keep, tokens, layout, event

    def enable_kv_offload(self, fraction):
        if self.tree_enabled:
            raise ValueError("target KV offload requires the chain executor")
        if self.kv_offload is None:
            raise RuntimeError("target KV offload must be installed before graph capture")
        return self.kv_offload

    @property
    def context_bytes_per_token(self):
        """Context row bytes sent to the draft (projected H when target fc is active)."""
        projector = getattr(self, "feature_projector", None)
        if projector is not None:
            return 2 * projector.out_features
        width = 0
        if self.capture_target_features:
            aux = self.runner.spec_aux_config
            layers = aux.dflash_target_layer_ids or aux.eagle_aux_hidden_state_layer_ids
            if not layers:
                layers = getattr(self.runner.model.model, "layers_to_capture", ()) or ()
            width = self.runner.model_config.hidden_size * max(1, len(layers))
        # The remote protocol requires BF16 features. AR drafters also consume
        # int64 input tokens; optimized standalone drafting has no features.
        return 2 * width + (
            8 if draft_capabilities(self).is_ar_draft else 0
        )

    def _sample_predictions(
        self, logits, sampling, counts, *, candidates=None, sparse_proposal=None,
        has_sparse_proposal=False,
    ):
        if sampling is None:
            return logits.argmax(-1)

        from sglang.srt.distributed import get_tp_group

        # Draw once so that every TP rank commits an identical prefix and bonus.
        group = get_tp_group()
        use_sparse = sparse_proposal is not None or has_sparse_proposal
        if group.is_first_rank:
            if use_sparse and sparse_proposal is not None and candidates is not None:
                cand_ids, q_rows = sparse_proposal
                if self.target_sampling_generator is None:
                    self.target_sampling_generator = torch.Generator(
                        device=logits.device
                    ).manual_seed(0x5053445F54415247)
                predictions = sparse_topk_rejection_accept(
                    candidates=candidates,
                    target_logits=logits,
                    keep=list(counts),
                    sampling=sampling,
                    candidate_ids=cand_ids,
                    q_rows=q_rows,
                    generator=self.target_sampling_generator,
                )
            else:
                predictions = self._sample_target_rows(logits, sampling, counts)
        else:
            predictions = torch.empty(
                logits.shape[0], dtype=torch.int64, device=logits.device
            )
        return group.broadcast(predictions)

    def _sample_target_rows(self, logits, sampling, counts):
        from flashinfer.sampling import (
            min_p_sampling_from_probs,
            sampling_from_probs,
            softmax,
            top_k_renorm_probs,
            top_k_top_p_sampling_from_probs,
            top_p_renorm_probs,
        )

        if len(sampling) != len(counts) or sum(counts) != logits.shape[0]:
            raise ValueError("target sampling does not match the compact logits")

        vocab = logits.shape[-1]
        groups = {"pure": [], "joint": [], "min_p": []}
        offset = 0
        sampled_count = 0
        for params, count in zip(sampling, counts):
            start = offset
            offset += count
            if params is None or count == 0:
                continue
            temperature, top_k, top_p, min_p = params
            if temperature <= 0 or top_k == 1:
                continue
            top_k = min(top_k, vocab) if top_k > 0 else vocab
            mode = "pure"
            if min_p > 0:
                mode = "min_p"
            elif top_k < vocab or top_p < 1:
                mode = "joint"
            groups[mode].append((start, count, temperature, top_k, top_p, min_p))
            sampled_count += count

        if sampled_count == 0:
            return logits.argmax(-1)
        if self.target_sampling_generator is None:
            # A distinct generator keeps target draws independent of proposals.
            self.target_sampling_generator = torch.Generator(
                device=logits.device
            ).manual_seed(0x5053445F54415247)

        def copy_to_device(values, dtype):
            # The target forward may still be running on the current stream.
            host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
            return host.to(logits.device, non_blocking=True)

        def row_parameter(values, group_counts, dtype):
            if all(value == values[0] for value in values):
                return values[0]
            expanded = [
                value for value, count in zip(values, group_counts) for _ in range(count)
            ]
            return copy_to_device(expanded, dtype)

        predictions = (
            logits.argmax(-1)
            if sampled_count < offset
            else torch.empty(offset, dtype=torch.int64, device=logits.device)
        )
        for mode, items in groups.items():
            if not items:
                continue
            starts, group_counts, temperatures, top_ks, top_ps, min_ps = zip(*items)
            indices = None
            selected = logits
            if sum(group_counts) != offset:
                rows = [
                    row
                    for start, count in zip(starts, group_counts)
                    for row in range(start, start + count)
                ]
                indices = copy_to_device(rows, torch.int64)
                selected = logits.index_select(0, indices)

            temperature = row_parameter(temperatures, group_counts, torch.float32)
            probs = softmax(selected, temperature=temperature)
            if mode == "pure":
                tokens = sampling_from_probs(
                    probs, generator=self.target_sampling_generator
                )
            else:
                top_k = row_parameter(top_ks, group_counts, torch.int32)
                top_p = row_parameter(top_ps, group_counts, torch.float32)
                if mode == "min_p":
                    # Match the native sampler's filter order for min-p requests.
                    probs = top_p_renorm_probs(top_k_renorm_probs(probs, top_k), top_p)
                    min_p = row_parameter(min_ps, group_counts, torch.float32)
                    tokens = min_p_sampling_from_probs(
                        probs, min_p, generator=self.target_sampling_generator
                    )
                else:
                    tokens = top_k_top_p_sampling_from_probs(
                        probs, top_k, top_p, filter_apply_order="joint",
                        generator=self.target_sampling_generator,
                    )
            if indices is None:
                return tokens.long()
            predictions.index_copy_(0, indices, tokens.long())
        return predictions

    def prefill(self, ids, prompts, *, sampling=None):
        return self.prefill_chunks(ids, prompts, [0] * len(ids), sampling=sampling)

    def prefill_chunks(
        self, ids, prompts, starts, *, sampling=None, previous=None, unfinished=None
    ):
        """Retain target KV and projected features until the final prompt chunk.

        Only row zero can continue a prompt. Only the final row can be
        incomplete. Intermediate chunks must not sample, emit or reach draft.
        """
        fresh = [slot for slot, start in zip(ids, starts) if start == 0]
        if fresh:
            self.release(fresh)
        pieces = [p[start:] if start else p for p, start in zip(prompts, starts)]
        counts = [len(piece) for piece in pieces]
        tokens = torch.tensor(
            [t for piece in pieces for t in piece], device=self.device, dtype=torch.int64
        )
        out = self.forward(
            ids=ids, starts=starts, counts=counts, tokens=tokens, prefill=True
        )
        if getattr(self, "capture_target_features", True) and out.hidden_states is None:
            raise RuntimeError("target prefill did not return full context features")
        features = (
            out.hidden_states.contiguous()
            if out.hidden_states is not None
            else tokens.new_empty((sum(counts), 0), dtype=torch.bfloat16)
        )
        projector = getattr(self, "feature_projector", None)
        if projector is not None and features.numel() > 0:
            features = projector(features)
        complete = len(ids) - int(unfinished is not None)
        if unfinished is not None:
            split = sum(counts[:-1])
            unfinished.features.append(features[split:].clone())
            if not complete:
                return None
            features = features[:split]
            tokens = tokens[:split]
        if previous is not None:
            features = torch.cat([*previous.features, features])
            if self.capabilities.is_ar_draft:
                prefix = tokens.new_tensor(prompts[0][:starts[0]])
                tokens = torch.cat([prefix, tokens])
        ids = ids[:complete]
        counts = [len(p) for p in prompts[:complete]]
        sampling = sampling[:complete] if sampling else None
        bonus = self._sample_predictions(
            out.next_token_logits[:complete], sampling, [1] * complete if sampling else None
        )
        if bonus.numel() != complete or features.shape[0] != sum(counts):
            raise RuntimeError("incomplete target prefill output")
        packet = dict(op="draft", request_ids=ids, starts=[0] * complete, counts=counts)
        return dict(
            ids=ids,
            prefix=counts,
            bonus=bonus,
            output=[[t] for t in bonus.cpu().tolist()],
            packet=packet,
            tensors=draft_tensors(features, bonus, tokens, draft_algorithm(self)),
        )

    def _clip_keep(self, lane, keep, candidates, *, check_anchor=False):
        if len(keep) != len(lane["ids"]) or any(
            not 1 <= k <= self.window for k in keep
        ):
            raise ValueError("invalid remote keep lengths")
        if tuple(candidates.shape) != (len(keep), self.window):
            raise ValueError("invalid remote candidate shape")
        if check_anchor and not torch.equal(candidates[:, 0], lane["bonus"]):
            raise RuntimeError("draft anchor differs from committed bonus")
        if "output_limits" in lane:
            remaining = [
                limit - len(output)
                for limit, output in zip(lane["output_limits"], lane["output"])
            ]
            if any(n <= 0 for n in remaining):
                raise RuntimeError("finished request reached verifier")
            keep = [min(k, n) for k, n in zip(keep, remaining)]
        return keep

    def _store_verify(self, lane, commits, bonus, features, input_tokens=None):
        projector = getattr(self, "feature_projector", None)
        if projector is not None and features is not None and features.numel() > 0:
            features = projector(features)
        old_prefix = lane["prefix"]
        lane["prefix"] = [p + n for p, n in zip(old_prefix, commits)]
        lane["bonus"] = bonus
        lane["packet"] = dict(
            op="draft", request_ids=lane["ids"], starts=old_prefix, counts=commits
        )
        lane["tensors"] = draft_tensors(
            features, bonus, input_tokens, draft_algorithm(self)
        )

    def _verify_result(self, start_ns, commits, keep):
        end_ns = time.monotonic_ns()
        return dict(
            verify_wall_ms=(end_ns - start_ns) / 1e6,
            verify_start_ns=start_ns,
            verify_end_ns=end_ns,
            verify_graph_tokens=self.last_graph_tokens,
            target_cuda_graph=self.last_graph,
            per_request_commits=commits,
            per_request_keep=keep,
        )

    def verify(self, lane, keep, candidates, tree_metadata=None, *, lane_index=None,
               prepared=None, model_gate=None, after_launch=None,
               sparse_proposal=None, has_sparse_proposal=False):
        keep = self._clip_keep(lane, keep, candidates)
        start_ns = time.monotonic_ns()
        workspace = self.verify_workspace if lane_index is None else self.lane_workspaces[lane_index]
        kwargs = {}
        if prepared is not None:
            staged_keep, tokens, layout, event = prepared
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(event)
            if staged_keep == keep:
                for tensor in (tokens, layout.verify_lens, layout.extend_start_loc, layout.qo_indptr_device):
                    tensor.record_stream(stream)
                kwargs["layout"] = layout
            else:
                # Before rewriting pinned metadata, finish its previous H2D copy.
                event.synchronize()
                tokens = workspace.prepare(candidates, keep)
        else:
            tokens = workspace.prepare(candidates, keep)
        if model_gate is not None:
            kwargs["model_gate"] = model_gate
        out = self.forward(
            ids=lane["ids"], starts=lane["prefix"], counts=keep, tokens=tokens, **kwargs
        )
        if after_launch is not None:
            after_launch()
        ar_draft = draft_capabilities(self).is_ar_draft
        hybrid_target = getattr(self, "hybrid_target", None)
        commits, generated, bonus, features, inputs, boundary = workspace.finish(
            candidates,
            self._sample_predictions(
                out.next_token_logits,
                lane.get("sampling"),
                keep,
                candidates=candidates,
                sparse_proposal=sparse_proposal,
                has_sparse_proposal=has_sparse_proposal,
            ),
            lane["bonus"],
            out.hidden_states,
            keep,
            return_input_tokens=ar_draft,
            commit_state=hybrid_target.commit if hybrid_target is not None else None,
        )
        for output, addition in zip(lane["output"], generated):
            output.extend(addition)
        self._store_verify(lane, commits, bonus, features, inputs if ar_draft else None)
        result = self._verify_result(start_ns, commits, keep)
        result["per_request_boundary_accept"] = boundary
        return result
