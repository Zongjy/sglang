"""Remote draft model executors for two-microbatch parallel block drafting."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ..block_cut.frontier import lookup_head_ms, select_tbo_repair_budget
from ..block_proposer import (
    BoundedTopKHead,
    IndependentBlockProposer,
    SelectorBlockProposer,
    draft_capabilities,
)
from .executor_base import (
    NativeExecutor,
    _fc_dims,
    draft_algorithm,
    load_checkpoint_tensor,
    resolve_checkpoint,
)


class RemoteDraftExecutor(NativeExecutor):
    def __init__(self, args):
        super().__init__(args, draft=True)
        from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

        self.model = self.runner.model
        self.capabilities = draft_capabilities(args, model=self.model)
        cfg = parse_dflash_draft_config(
            draft_hf_config=self.runner.model_config.hf_config
        )
        if cfg.is_domino:
            raise ValueError("psd_tbo does not support Domino DFlash")
        self.mask = cfg.mask_token_id
        self.model.set_block_size(self.window)
        self.embedding = load_checkpoint_tensor(args.model, "model.embed_tokens.weight")
        self.head = load_checkpoint_tensor(args.model, "lm_head.weight")
        mask_path = resolve_checkpoint(args.draft_model) / "mask_embedding.pt"
        if mask_path.exists():
            saved = torch.load(mask_path, map_location=self.device, weights_only=True)
            if saved["mask_token_id"] != self.mask or saved.get("per_position"):
                raise ValueError("unsupported trained mask embedding")
            self.embedding[self.mask].copy_(saved["embedding"])
        from .cuda_graph import (
            BoundedDraftHead,
            ContextKVGraphs,
            DraftHead,
            enlarge_prefill_plan_workspace,
        )

        self.sbo_spectre_draft = None
        self.pre_draft = None
        if getattr(args, "execution_mode", "psd_tbo") == "sbo_spectre":
            from .sbo_spectre_draft import SboSpectreDraftRunner

            # The ordinary draft graphs have a single bidirectional anchor.
            # SBO-spectre captures its causal multi-anchor attention separately.
            self.worker.init_cuda_graphs(capture_decode_cuda_graph=False)
            _, proj_width = _fc_dims(self.model.fc)
            self.context_graphs = (
                ContextKVGraphs(self, feature_width=proj_width)
                if self.graph_enabled
                else None
            )
            self.sbo_spectre_draft = SboSpectreDraftRunner(self)
            return
        default_head = "fused" if args.execution_mode == "psd_tbo" else "torch"
        fused = getattr(args, "draft_head", default_head) == "fused"
        self.bounded_head = None
        self.bounded_graph = None
        self.selector_proposer = None
        if self.capabilities.supports_selector_walk:
            # DFlash2: keep head outside backbone graph so SelectorBlockProposer
            # can run BoundedTopKHead (with lse_all) + ragged prefix selector walk
            # for both dense and bounded two-stage Draft-Cut modes.
            self.model.lm_head = RemoteLMHead(self.head)
            self.draft_head = None
            self.worker.init_cuda_graphs(capture_decode_cuda_graph=self.graph_enabled)
            self.dense_graph = self.runner.decode_cuda_graph_runner
            self.bounded_graph = self.dense_graph
            _, proj_width = _fc_dims(self.model.fc)
            self.context_graphs = (
                ContextKVGraphs(self, feature_width=proj_width)
                if self.graph_enabled
                else None
            )
            topk_head = BoundedTopKHead(
                self.head,
                args.microbatch * (self.window - 1),
                self.model.candidate_selector.top_k,
                output_multiplier=cfg.output_multiplier,
                final_logit_softcapping=cfg.final_logit_softcapping,
                capture_graphs=self.graph_enabled and getattr(args, "draft_cut", "off") == "on",
            )
            self.bounded_head = topk_head
            self.selector_proposer = SelectorBlockProposer(
                selector=self.model.candidate_selector,
                topk_head=topk_head,
                window=self.window,
                capabilities=self.capabilities,
            )
            self.proposer = self.selector_proposer
        else:
            self.draft_head = DraftHead(self.head, self.window, args.microbatch, fused=fused)
            if self.graph_enabled:
                self.runner.capture_tail_hooks.append(self.draft_head.capture_hook)
            self.worker.init_cuda_graphs(capture_decode_cuda_graph=self.graph_enabled)
            self.dense_graph = self.runner.decode_cuda_graph_runner
            _, proj_width = _fc_dims(self.model.fc)
            self.context_graphs = (
                ContextKVGraphs(self, feature_width=proj_width)
                if self.graph_enabled
                else None
            )
            if self.graph_enabled and getattr(args, "draft_cut", "off") == "on":
                # Keep the normal dense draft graph for the online baseline. The
                # bounded path needs the same backbone with its head left outside.
                dense_backend = self.runner.attn_backend
                capture_head = self.draft_head.capture_hook
                self.runner.attn_backend = self.runner._get_attention_backend()
                enlarge_prefill_plan_workspace(self.runner.attn_backend, args.microbatch)
                self.runner.capture_tail_hooks.remove(capture_head)
                try:
                    self.runner.init_decode_cuda_graph()
                    self.bounded_graph = self.runner.decode_cuda_graph_runner
                finally:
                    self.runner.attn_backend = dense_backend
                    self.runner.decode_cuda_graph_runner = self.dense_graph
                    self.runner.capture_tail_hooks.append(capture_head)
                self.bounded_head = BoundedDraftHead(
                    self.head, args.microbatch * (self.window - 1), fused=fused
                )
            self.proposer = IndependentBlockProposer(
                draft_head=self.draft_head,
                bounded_head=self.bounded_head,
                window=self.window,
                capabilities=self.capabilities,
            )
        if args.execution_mode == "pre_draft":
            from .sbo_spectre_draft import PreDraftRunner

            self.pre_draft = PreDraftRunner(self, args.pre_draft_branch_grid)

    def materialize_context(self, features, positions, locations):
        _, proj_width = _fc_dims(self.model.fc)
        hidden = (
            features
            if features.shape[-1] == proj_width
            else self.model.project_target_hidden(features)
        )
        for layer in self.model.layers:
            attn = layer.self_attn
            context = self.model.prepare_context_hidden_for_kv(layer, hidden)
            k, v = attn.kv_proj_only(context)
            k = attn.apply_k_rope(positions, attn.apply_k_norm(k))
            self.runner.token_to_kv_pool.set_kv_buffer(
                attn.attn,
                locations,
                k.view(-1, attn.num_kv_heads, attn.head_dim),
                v.view(-1, attn.num_kv_heads, attn.head_dim),
                attn.attn.k_scale,
                attn.attn.v_scale,
            )

    def __call__(self, message, values):
        if message["op"] == "reset":
            self.release(range(self.request_count))
            return {}, {}
        sbo_spectre = getattr(self, "sbo_spectre_draft", None)
        expected_op = "sbo_spectre_draft" if sbo_spectre is not None else "draft"
        precompute = message["op"] == "pre_draft" and self.pre_draft is not None
        if not precompute and message["op"] != expected_op:
            raise ValueError("unknown remote operation")
        ids, starts, counts = (
            message["request_ids"],
            message["starts"],
            message["counts"],
        )
        self.release([i for i, s in zip(ids, starts) if s == 0])
        self.release(set(message.get("release_slots", [])))
        prefix = [s + n for s, n in zip(starts, counts)]
        features = values["features"]
        if "bonus" in values:
            bonus = values["bonus"]
        elif "_bonus_inline" in message:
            b_list = message["_bonus_inline"]
            bn = len(b_list)
            if torch.device(self.device).type == "cuda":
                bpin = getattr(self, "_bonus_in_pin", None)
                if bpin is None or bpin.shape[0] < bn:
                    cap = max(bn, 128)
                    bpin = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
                    self._bonus_in_pin = bpin
                    self._bonus_in_dev = torch.empty((cap,), dtype=torch.int64, device=self.device)
                bpin.numpy()[:bn] = b_list
                bonus = self._bonus_in_dev[:bn]
                bonus.copy_(bpin[:bn], non_blocking=True)
            else:
                bonus = torch.tensor(b_list, dtype=torch.int64, device=self.device)
        else:
            raise ValueError("missing bonus tokens in draft request")
        raw_width, proj_width = _fc_dims(self.model.fc)
        if (
            features.ndim != 2
            or features.shape[0] != sum(counts)
            or features.shape[1] not in (raw_width, proj_width)
            or features.dtype != torch.bfloat16
        ):
            raise ValueError("target features have incorrect shape or dtype")
        if tuple(bonus.shape) != (len(ids),) or bonus.dtype != torch.int64:
            raise ValueError("bonus tokens have incorrect shape or dtype")
        if any(p + self.window > self.capacity for p in prefix):
            raise ValueError("draft would exceed context capacity")
        _, positions, locations = self.geometry(ids, starts, counts)
        if self.context_graphs is None or features.shape[1] != self.context_graphs.width:
            self.materialize_context(features, positions, locations)
        else:
            self.context_graphs.run(features, positions, locations)
        if sbo_spectre is not None:
            return sbo_spectre(
                ids,
                prefix,
                values["anchors"],
                message["anchor_lens"],
                bonus,
                message["phase"],
            )
        if precompute:
            return self.pre_draft(
                ids, prefix, values["anchors"], message["branch_positions"], bonus
            )
        sampling = message.get("sampling")
        wire_bin = bool(message.get("_wire_bin", False))
        if "draft_cut_budget" in message:
            return self.propose(
                ids, prefix, bonus,
                model_gate=message.get("model_gate"),
                draft_cut_budget=message["draft_cut_budget"],
                draft_cut_k=message.get("draft_cut_k"),
                probe_limits=message.get("probe_limits"),
                probe_history=message.get("probe_history"),
                draft_cut_repair_ctx=message.get("draft_cut_repair_ctx"),
                wire_bin=wire_bin,
                sampling=sampling,
            )
        if "model_gate" in message or sampling is not None or wire_bin:
            return self.propose(
                ids, prefix, bonus,
                model_gate=message.get("model_gate"),
                wire_bin=wire_bin,
                sampling=sampling,
            )
        return self.propose(ids, prefix, bonus)

    def propose(self, ids, prefix, bonus, *, model_gate=None, draft_cut_budget=None,
                draft_cut_k=None, probe_limits=None, probe_history=None,
                draft_cut_repair_ctx=None, wire_bin=False, sampling=None):
        from ..dflash_draft_probe import lookup_head_ms, select_tbo_repair_budget
        from .cuda_graph import project_bounded_draft_cut

        batch = len(ids)
        depth = self.window - 1
        tokens = torch.full(
            (batch, self.window), self.mask, dtype=torch.int64, device=self.device
        )
        tokens[:, 0] = bonus
        pilot = repair = 0
        if draft_cut_budget is not None:
            pilot, repair = draft_cut_budget
            if (
                type(draft_cut_k) is not int or draft_cut_k < 0
                or probe_limits is None or probe_history is None
                or len(probe_limits) != batch or len(probe_history) != batch
                or any(type(n) is not int or not 0 <= n <= depth
                       for n in (*probe_limits, *probe_history))
            ):
                raise ValueError("invalid per-request draft cut geometry")
        same_step_ctx = (
            draft_cut_repair_ctx
            if (
                isinstance(draft_cut_repair_ctx, dict)
                and self.bounded_head is not None
                and getattr(self.bounded_head, "head_ms", None)
            )
            else None
        )
        sparse = (
            draft_cut_budget is not None
            and self.bounded_head is not None and self.bounded_graph is not None
            and (
                (self.bounded_head.supports(pilot, 0) and pilot <= sum(probe_limits))
                if same_step_ctx is not None
                else (self.bounded_head.supports(pilot, repair) and pilot + repair <= sum(probe_limits))
            )
        )
        if sparse and model_gate is not None:
            model_gate.include_vocab_output = True
        if sparse:
            if torch.device(self.device).type == "cuda":
                pin = getattr(self, "_cut_geom_pin", None)
                if pin is None or pin.shape[1] < batch:
                    pin = torch.empty((2, max(batch, 128)), dtype=torch.int64, pin_memory=True)
                    self._cut_geom_pin = pin
                pin_np = pin.numpy()
                pin_np[0, :batch] = probe_limits
                pin_np[1, :batch] = probe_history
                cut_geometry = pin[:, :batch].to(self.device, non_blocking=True)
            else:
                cut_geometry = torch.tensor((probe_limits, probe_history), device=self.device, dtype=torch.int64)
            self.runner.decode_cuda_graph_runner = self.bounded_graph
        try:
            out = self.forward(
                ids=ids,
                starts=list(prefix),
                counts=[self.window] * batch,
                tokens=tokens.flatten(),
                draft=True,
                embeds=F.embedding(tokens.flatten(), self.embedding),
                model_gate=model_gate,
            )
            graph = self.runner.decode_cuda_graph_runner
            reference_bs = getattr(graph, "bs", batch) if self.last_graph else batch
        finally:
            if sparse:
                self.runner.decode_cuda_graph_runner = self.dense_graph
        response = {}
        evaluated_rows = batch * depth
        repair_rows = 0
        selector_proposer = getattr(self, "selector_proposer", None)
        if selector_proposer is not None:
            hidden_all = out.hidden_states[: batch * self.window].reshape(batch, self.window, -1)
            pred_hidden = hidden_all[:, 1:, :].contiguous()
            if sparse:
                limits, history = cut_geometry.unbind()
                proposal = selector_proposer.propose_bounded(
                    pred_hidden,
                    anchor_token_ids=bonus,
                    limits=limits,
                    history=history,
                    budget=draft_cut_k,
                    pilot=pilot,
                    repair=repair,
                    repair_ctx=same_step_ctx,
                    sampling=sampling,
                )
                repair = proposal.repair_rows_budget
                if model_gate is not None:
                    model_gate.finish_vocab_output()
                response["draft_candidate_limits"] = proposal.candidate_limits
                response["confidence"] = proposal.confidence.cpu().tolist()
                if proposal.swap_host is not None:
                    response["draft_cut_swap_stats"] = dict(
                        base_gain=proposal.swap_host[0],
                        repair_demand=int(round(proposal.swap_host[1])),
                        cum_gains=proposal.swap_host[2:],
                    )
                head_ms = selector_proposer.head_ms
                if head_ms and not getattr(self, "_sent_head_ms", False):
                    response["draft_head_ms"] = head_ms
                    self._sent_head_ms = True
                evaluated_rows = sum(proposal.candidate_limits)
                repair_rows = proposal.repair_rows_executed
            else:
                pilot = repair = 0
                proposal = selector_proposer.propose_dense(
                    pred_hidden,
                    anchor_token_ids=bonus,
                    probe_limits=probe_limits,
                    sampling=sampling,
                )
                response["confidence"] = proposal.confidence.cpu().tolist()
                if draft_cut_budget is not None:
                    response["draft_candidate_limits"] = proposal.candidate_limits
            if draft_cut_budget is not None:
                dense_rows = reference_bs * depth
                response["draft_cut_budget"] = [pilot, repair]
                response["draft_cut_counts"] = dict(
                    steps=1, active_steps=int(sparse), available_rows=batch * depth,
                    evaluated_rows=evaluated_rows,
                    projected_rows=pilot + repair if sparse else dense_rows,
                    dense_reference_rows=dense_rows, repair_rows=repair_rows,
                )
            tokens[:, 1:] = proposal.tokens
            out_tensors = {"candidates": tokens}
            if (
                sampling is not None
                and any(p is not None and p[0] > 0 and (len(p) < 2 or p[1] != 1) for p in sampling)
                and proposal.candidate_ids is not None
                and proposal.q_rows is not None
            ):
                out_tensors["candidate_ids"] = proposal.candidate_ids.contiguous()
                out_tensors["q_rows"] = proposal.q_rows.contiguous()
            return response, out_tensors

        if sparse:
            hidden = out.hidden_states[:batch * self.window].reshape(batch, self.window, -1)[:, 1:]
            limits, history = cut_geometry.unbind()
            cached_swap = {}
            repair_selector = None
            if same_step_ctx is not None:
                head_ms_map = self.bounded_head.head_ms
                buckets = getattr(self.bounded_head, "buckets", None)
                max_dense = min(int(same_step_ctx.get("dense_rows", sum(probe_limits))), sum(probe_limits))
                quantum = int(same_step_ctx.get("quantum", 32))

                def _select_same_step_repair(base_gain_t, demand_t, sampled_t):
                    swap_vec = torch.cat((base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t)).float()
                    if torch.device(self.device).type == "cuda":
                        sp = getattr(self, "_out_swap_pin", None)
                        if sp is None or sp.shape[0] < swap_vec.numel():
                            sp = torch.empty((max(swap_vec.numel(), 128),), dtype=torch.float32, pin_memory=True)
                            self._out_swap_pin = sp
                        sv = sp[:swap_vec.numel()]
                        sv.copy_(swap_vec, non_blocking=True)
                        torch.cuda.current_stream(self.device).synchronize()
                        swap_host = sv.tolist()
                    else:
                        swap_host = swap_vec.cpu().tolist()
                    cached_swap["host"] = swap_host
                    chosen = select_tbo_repair_budget(
                        swap_host[0],
                        int(round(swap_host[1])),
                        swap_host[2:],
                        pilot_rows=pilot,
                        dense_rows=max_dense,
                        stage1_ms=float(same_step_ctx.get("stage1_ms", 0.0)),
                        head_ms_fn=lambda r: lookup_head_ms(head_ms_map, r),
                        peer_verify_ms=float(same_step_ctx.get("peer_verify_ms", 0.0)),
                        aux_ms=float(same_step_ctx.get("aux_ms", 0.0)),
                        quantum=quantum,
                        supported_buckets=buckets,
                    )
                    if pilot + chosen > sum(probe_limits):
                        chosen = 0
                    cached_swap["repair"] = chosen
                    return chosen

                repair_selector = _select_same_step_repair

            proposed, scores, lengths, repairs, swap_stats = project_bounded_draft_cut(
                hidden, self.bounded_head.project, limits, history, draft_cut_k, pilot, repair,
                return_swap_stats=True, repair_selector=repair_selector,
            )
            if "repair" in cached_swap:
                repair = cached_swap["repair"]
            base_gain_t, demand_t, sampled_t = swap_stats
            layout = torch.stack((lengths, repairs), dim=1)
            if model_gate is not None:
                model_gate.finish_vocab_output()
            tokens[:, 1:] = proposed
            use_bin = wire_bin and torch.device(self.device).type == "cuda"
            if use_bin:
                cpin = getattr(self, "_out_conf_pin", None)
                if cpin is None or cpin.shape[0] < batch or cpin.shape[1] < depth:
                    cpin = torch.empty((max(batch, 128), depth), dtype=torch.float32, pin_memory=True)
                    self._out_conf_pin = cpin
                lpin = getattr(self, "_out_layout_pin", None)
                if lpin is None or lpin.shape[0] < batch:
                    lpin = torch.empty((max(batch, 128), 2), dtype=torch.int32, pin_memory=True)
                    self._out_layout_pin = lpin
                tpin = getattr(self, "_out_cand_pin", None)
                if tpin is None or tpin.shape[0] < batch or tpin.shape[1] < self.window:
                    tpin = torch.empty((max(batch, 128), self.window), dtype=torch.int32, pin_memory=True)
                    self._out_cand_pin = tpin
                conf_view = cpin[:batch, :depth]
                lay_view = lpin[:batch]
                cand_view = tpin[:batch, :self.window]
                conf_view.copy_(scores.float(), non_blocking=True)
                lay_view.copy_(layout.to(torch.int32), non_blocking=True)
                cand_view.copy_(tokens.to(torch.int32), non_blocking=True)
                swap_cpu = None
                if "host" not in cached_swap:
                    swap_vec = torch.cat((base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t)).float()
                    sp = getattr(self, "_out_swap_pin", None)
                    if sp is None or sp.shape[0] < swap_vec.numel():
                        sp = torch.empty((max(swap_vec.numel(), 128),), dtype=torch.float32, pin_memory=True)
                        self._out_swap_pin = sp
                    swap_cpu = sp[:swap_vec.numel()]
                    swap_cpu.copy_(swap_vec, non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                lay_np = lay_view.numpy()
                response["draft_candidate_limits"] = lay_np[:, 0].tolist()
                evaluated_rows = int(lay_np[:, 0].sum())
                repair_rows = int(lay_np[:, 1].sum())
                response["_bin_frames"] = {
                    "confidence": (conf_view.numpy().tobytes(), [batch, depth], "float32"),
                    "candidates": (cand_view.numpy().tobytes(), [batch, self.window], "int32"),
                }
                swap_host = cached_swap["host"] if "host" in cached_swap else swap_cpu.tolist()
                response["draft_cut_swap_stats"] = dict(
                    base_gain=swap_host[0],
                    repair_demand=int(round(swap_host[1])),
                    cum_gains=swap_host[2:],
                )
            else:
                rows = torch.cat((layout.to(scores.dtype), scores), dim=1).cpu().tolist()
                if "host" in cached_swap:
                    swap_host = cached_swap["host"]
                else:
                    swap_vec = torch.cat((base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t))
                    swap_host = swap_vec.cpu().tolist()
                response["draft_candidate_limits"] = [int(row[0]) for row in rows]
                response["confidence"] = [row[2:] for row in rows]
                response["draft_cut_swap_stats"] = dict(
                    base_gain=swap_host[0],
                    repair_demand=int(round(swap_host[1])),
                    cum_gains=swap_host[2:],
                )
                evaluated_rows = sum(response["draft_candidate_limits"])
                repair_rows = sum(int(row[1]) for row in rows)
        else:
            pilot = repair = 0
            if self.last_graph:
                proposed, scores = self.draft_head.proposed[:batch], self.draft_head.confidence[:batch]
            else:
                proposed, scores = self.draft_head.compute(out.hidden_states)
            tokens[:, 1:] = proposed
            use_bin = wire_bin and torch.device(self.device).type == "cuda"
            if use_bin:
                cpin = getattr(self, "_out_conf_pin", None)
                if cpin is None or cpin.shape[0] < batch or cpin.shape[1] < depth:
                    cpin = torch.empty((max(batch, 128), depth), dtype=torch.float32, pin_memory=True)
                    self._out_conf_pin = cpin
                tpin = getattr(self, "_out_cand_pin", None)
                if tpin is None or tpin.shape[0] < batch or tpin.shape[1] < self.window:
                    tpin = torch.empty((max(batch, 128), self.window), dtype=torch.int32, pin_memory=True)
                    self._out_cand_pin = tpin
                conf_view = cpin[:batch, :depth]
                cand_view = tpin[:batch, :self.window]
                conf_view.copy_(scores.float(), non_blocking=True)
                cand_view.copy_(tokens.to(torch.int32), non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                response["_bin_frames"] = {
                    "confidence": (conf_view.numpy().tobytes(), [batch, depth], "float32"),
                    "candidates": (cand_view.numpy().tobytes(), [batch, self.window], "int32"),
                }
            else:
                response["confidence"] = scores.cpu().tolist()
            if draft_cut_budget is not None:
                response["draft_candidate_limits"] = probe_limits
        head_ms = getattr(self.bounded_head, "head_ms", None)
        if head_ms and not getattr(self, "_sent_head_ms", False):
            response["draft_head_ms"] = head_ms
            self._sent_head_ms = True
        if draft_cut_budget is not None:
            dense_rows = reference_bs * depth
            response["draft_cut_budget"] = [pilot, repair]
            response["draft_cut_counts"] = dict(
                steps=1, active_steps=int(sparse), available_rows=batch * depth,
                evaluated_rows=evaluated_rows,
                projected_rows=pilot + repair if sparse else dense_rows,
                dense_reference_rows=dense_rows, repair_rows=repair_rows,
            )
        if "_bin_frames" in response and "candidates" in response["_bin_frames"]:
            return response, {}
        return response, {"candidates": tokens}


class RemoteLMHead(torch.nn.Module):
    """An unsharded target head with the native DSpark projection interface."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.org_vocab_size = int(weight.shape[0])
        self.quant_method = None


class DeepSpecDraftHead:
    """Use the native proposal and conditional-confidence computation in PSD.

    The query rows follow the checkpoint's sample_from_anchor convention;
    candidates always contain the separate anchor followed by gamma drafts.
    """

    def __init__(self, model, window, max_batch, device, tp_sync):
        from sglang.srt.speculative.dflash_dcut import MaxProbConfidence
        from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
            DsparkDraftSampler,
        )

        self.model, self.gamma = model, int(window) - 1
        if self.gamma != int(model.gamma):
            raise ValueError("PSD verify window must equal checkpoint block_size + 1")
        self.query_token_num = self.gamma if model.sample_from_anchor else window
        self.confidence_source = (
            "logits_max_probability"
            if model.is_independent_draft
            else "learned_confidence_head"
        )
        if not model.is_independent_draft and model.confidence_head is None:
            raise ValueError("PSD DSpark auto requires its learned confidence head")
        self.logits_confidence = MaxProbConfidence()
        self.sampler = DsparkDraftSampler(
            model=model,
            gamma=self.gamma,
            max_bs=max_batch,
            device=device,
            tp_sync=tp_sync,
            confidence_fn=self.compute_confidence,
            folded_sampling=False,
        )
        self.proposed = self.sampler.out.view(max_batch, self.gamma)
        self.confidence = self.sampler.confidence_out

    def compute_confidence(
        self,
        *,
        draft_hidden,
        anchor_tokens,
        draft_tokens,
        confidence_tap=None,
        base_logits=None,
        temperatures=None,
        greedy_mask=None,
    ):
        # PSD serves greedy requests; the shared sampler passes these optional
        # sampling arguments even when folded_sampling is disabled.
        del confidence_tap, temperatures, greedy_mask
        if self.model.is_independent_draft:
            if base_logits is None:
                raise ValueError("DeepSpec DFlash confidence requires draft logits")
            logits = base_logits.reshape(-1, base_logits.shape[-1])
            return self.logits_confidence.finalize(
                self.logits_confidence.local(None, logits), logits.shape[0]
            ).view(-1, self.gamma)
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            compute_confidence,
        )

        return compute_confidence(
            draft_hidden=draft_hidden,
            anchor_tokens=anchor_tokens,
            draft_tokens=draft_tokens,
            confidence_head=self.model.confidence_head,
            markov_head=self.model.markov_head,
            gamma=self.gamma,
        )

    def compute(self, hidden, input_ids):
        self.sampler(hidden, input_ids)
        batch = input_ids.numel() // self.query_token_num
        return self.proposed[:batch], self.confidence[:batch]

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        del runner, num_tokens
        self.compute(out.hidden_states, forward_batch.input_ids)


class RemoteDSparkDraftExecutor(RemoteDraftExecutor):
    """Remote DeepSpec DFlash or DSpark, with the same proposal as native SD."""

    def __init__(self, args):
        # Skip the legacy DFlash initialization: its anchor row is input-only.
        NativeExecutor.__init__(self, args, draft=True)
        from sglang.srt.distributed.parallel_state import get_tp_group
        from sglang.srt.speculative.dspark_components.dspark_config import (
            parse_dspark_draft_config,
            resolve_runtime_config,
        )
        from sglang.srt.speculative.spec_tp_sync import SpecTpSync

        from .cuda_graph import ContextKVGraphs

        self.model = self.runner.model
        cfg = parse_dspark_draft_config(
            draft_hf_config=self.runner.model_config.hf_config
        )
        if cfg.resolve_gamma() != self.window - 1:
            raise ValueError("PSD verify window must equal checkpoint block_size + 1")
        self.embedding = load_checkpoint_tensor(args.model, "model.embed_tokens.weight")
        self.head = load_checkpoint_tensor(args.model, "lm_head.weight")
        runtime = resolve_runtime_config(
            draft_hf_config=self.runner.model_config.hf_config,
            speculative_num_draft_tokens=self.window,
            target_vocab_size=int(self.embedding.shape[0]),
        )
        self.mask = runtime.mask_token_id
        self.query_token_num = (
            runtime.gamma if self.model.sample_from_anchor else self.window
        )
        self.model.set_block_size(self.query_token_num)
        self.model.attach_shared_modules(
            embed_tokens=torch.nn.Embedding.from_pretrained(
                self.embedding, freeze=True
            ),
            lm_head=RemoteLMHead(self.head),
        )
        if self.tree_enabled:
            from .tree_execution import DeepSpecTreeDraftHead

            self.draft_head = DeepSpecTreeDraftHead(
                self.model,
                self.window,
                args.microbatch,
                self.device,
                args,
            )
        else:
            self.draft_head = DeepSpecDraftHead(
                self.model,
                self.window,
                args.microbatch,
                self.device,
                SpecTpSync(get_tp_group()),
            )
        self.sbo_spectre_draft = None
        if self.graph_enabled:
            self.runner.capture_tail_hooks.append(self.draft_head.capture_hook)
        self.worker.init_cuda_graphs(capture_decode_cuda_graph=self.graph_enabled)
        self.context_graphs = ContextKVGraphs(self) if self.graph_enabled else None
        if self.tree_enabled:
            self.draft_head.init_tree_graphs()
        print(
            json.dumps(
                dict(
                    remote_draft="deepspec",
                    draft_model=args.draft_model,
                    markov_rank=cfg.markov_rank,
                    gamma=runtime.gamma,
                    query_token_num=self.query_token_num,
                    verify_window=self.window,
                    confidence_source=self.draft_head.confidence_source,
                )
            ),
            flush=True,
        )

    def materialize_context(self, features, positions, locations):
        self.model.write_target_hidden_kv(
            target_hidden=features,
            pool=self.runner.token_to_kv_pool,
            positions=positions,
            cache_loc=locations,
        )

    def propose(self, ids, prefix, bonus):
        query = torch.full(
            (len(ids), self.query_token_num),
            self.mask,
            dtype=torch.int64,
            device=self.device,
        )
        query[:, 0] = bonus
        out = self.forward(
            ids=ids,
            starts=list(prefix),
            counts=[self.query_token_num] * len(ids),
            tokens=query.flatten(),
            draft=True,
        )
        if self.tree_enabled:
            from .tree_execution import tree_metadata

            tree = self.draft_head.propose(
                bonus,
                None if self.last_graph else out.hidden_states,
            )
            metadata = tree_metadata(tree)
            return dict(
                tree=metadata,
                confidence=metadata["survival"],
                confidence_source=self.draft_head.confidence_source,
            ), {"candidates": tree.tokens}
        if self.last_graph:
            proposed, scores = (
                self.draft_head.proposed[: len(ids)],
                self.draft_head.confidence[: len(ids)],
            )
        else:
            proposed, scores = self.draft_head.compute(
                out.hidden_states, query.flatten()
            )
        candidates = torch.cat((bonus[:, None], proposed), dim=1)
        return dict(
            confidence=scores.cpu().tolist(),
            confidence_source=self.draft_head.confidence_source,
        ), {"candidates": candidates}


