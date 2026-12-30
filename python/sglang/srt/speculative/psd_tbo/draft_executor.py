"""Remote draft model executors for two-microbatch parallel block drafting."""

import json
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F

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


logger = logging.getLogger(__name__)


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
        target_cfg = json.loads((resolve_checkpoint(args.model) / "config.json").read_text())
        target_text_cfg = target_cfg.get("text_config", target_cfg)
        if self.runner.model_config.vocab_size is None:
            self.runner.model_config.vocab_size = 1
        output_multiplier = cfg.output_multiplier
        final_logit_softcapping = cfg.final_logit_softcapping
        self.embed_scale = (
            math.sqrt(float(target_text_cfg["hidden_size"]))
            if target_cfg.get("model_type") in ("gemma4", "gemma4_text")
            else 1.0
        )
        self.embedding = load_checkpoint_tensor(args.model, "model.embed_tokens.weight")
        mask_path = resolve_checkpoint(args.draft_model) / "mask_embedding.pt"
        if mask_path.exists():
            self.head = load_checkpoint_tensor(args.model, "lm_head.weight")
            saved = torch.load(mask_path, map_location=self.device, weights_only=True)
            if saved["mask_token_id"] != self.mask or saved.get("per_position"):
                raise ValueError("unsupported trained mask embedding")
            self.embedding[self.mask].copy_(saved["embedding"])
        elif target_text_cfg.get("tie_word_embeddings", False):
            self.head = self.embedding
        else:
            self.head = load_checkpoint_tensor(args.model, "lm_head.weight")
        from .cuda_graph import (
            BoundedDraftHead,
            ContextKVGraphs,
            DraftHead,
            enlarge_prefill_plan_workspace,
        )

        self._fused_kv_helper = self._init_fused_kv_helper()
        default_head = "fused" if args.execution_mode == "psd_tbo" else "torch"
        fused = getattr(args, "draft_head", default_head) == "fused"
        self.bounded_head = None
        self.bounded_graph = None
        self.selector_proposer = None
        if self.capabilities.supports_selector_walk:
            # DFlash2: keep head outside backbone graph so SelectorBlockProposer
            # can run BoundedTopKHead (with lse_all) + ragged prefix selector walk
            # for both dense and bounded two-stage Draft-Cut modes.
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
            self.draft_head = DraftHead(
                self.head,
                self.window,
                args.microbatch,
                fused=fused,
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
            )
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
                    self.head,
                    args.microbatch * (self.window - 1),
                    fused=fused,
                    output_multiplier=output_multiplier,
                    final_logit_softcapping=final_logit_softcapping,
                )
            self.proposer = IndependentBlockProposer(
                draft_head=self.draft_head,
                bounded_head=self.bounded_head,
                window=self.window,
                capabilities=self.capabilities,
            )

    def _init_fused_kv_helper(self):
        """Initialize SGLang's native FusedKVMaterializeHelper when eligible."""
        try:
            from sglang.kernels.ops.speculative.fused_kv_materialize import (
                FusedKVMaterializeHelper,
            )
            from sglang.srt.speculative.dflash_utils import (
                can_dflash_use_fused_qkv_proj,
            )

            layers = getattr(self.model, "layers", ())
            disable_reason = None
            if len(layers) == 0:
                disable_reason = "no layers found"
            elif not getattr(self.model, "supports_fused_context_kv", True):
                disable_reason = "draft model does not support fused context KV"

            if disable_reason is None:
                for layer_idx, layer in enumerate(layers):
                    attn = layer.self_attn
                    eligible, reason = can_dflash_use_fused_qkv_proj(attn.qkv_proj)
                    if not eligible:
                        disable_reason = f"{reason}: layer={layer_idx}"
                        break
                    k_norm = getattr(attn, "k_norm", None)
                    if (
                        k_norm is None
                        or getattr(k_norm, "weight", None) is None
                        or getattr(k_norm, "variance_epsilon", None) is None
                    ):
                        disable_reason = f"missing k_norm: layer={layer_idx}"
                        break
                    k_scale = getattr(attn.attn, "k_scale", None)
                    v_scale = getattr(attn.attn, "v_scale", None)
                    if k_scale is not None and not math.isclose(float(k_scale), 1.0):
                        disable_reason = (
                            f"non-unit k_scale={k_scale}: layer={layer_idx}"
                        )
                        break
                    if v_scale is not None and not math.isclose(float(v_scale), 1.0):
                        disable_reason = (
                            f"non-unit v_scale={v_scale}: layer={layer_idx}"
                        )
                        break
                    if not bool(getattr(attn.rotary_emb, "is_neox_style", True)):
                        disable_reason = f"non-neox RoPE: layer={layer_idx}"
                        break

            if disable_reason is not None:
                logger.info("PSD DFlash fused KV materialization disabled: %s", disable_reason)
                return None

            first_attn = layers[0].self_attn
            helper = FusedKVMaterializeHelper(
                layers=layers,
                rotary_emb=first_attn.rotary_emb,
                num_kv_heads=first_attn.num_kv_heads,
                head_dim=first_attn.head_dim,
                device=self.device,
                max_position_hint=int(self.capacity) + int(self.window),
            )
            logger.info(
                "PSD DFlash fused KV materialization enabled: n_layers=%d, num_kv_heads=%d, head_dim=%d",
                len(layers),
                first_attn.num_kv_heads,
                first_attn.head_dim,
            )
            return helper
        except Exception as exc:
            logger.warning(
                "PSD DFlash fused KV initialization failed; falling back to sequential path: %s",
                exc,
            )
            return None

    def _materialize_context_sequential(self, hidden, positions, locations):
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

    def materialize_context(self, features, positions, locations):
        _, proj_width = _fc_dims(self.model.fc)
        hidden = (
            features
            if features.shape[-1] == proj_width
            else self.model.project_target_hidden(features)
        )
        helper = getattr(self, "_fused_kv_helper", None)
        if helper is not None:
            try:
                token_to_kv_pool = self.runner.token_to_kv_pool
                layers = self.model.layers

                def _write_layer_kv(layer_idx, cache_k, cache_v):
                    attn = layers[layer_idx].self_attn.attn
                    token_to_kv_pool.set_kv_buffer(
                        attn,
                        locations,
                        cache_k,
                        cache_v,
                        attn.k_scale,
                        attn.v_scale,
                    )

                helper.materialize(
                    ctx_hidden=hidden,
                    positions=positions,
                    write_layer_kv=_write_layer_kv,
                )
                return
            except Exception as exc:
                if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                    raise
                logger.warning(
                    "PSD DFlash fused KV materialization failed; falling back to sequential path: %s",
                    exc,
                )
                self._fused_kv_helper = None
        self._materialize_context_sequential(hidden, positions, locations)

    def __call__(self, message, values):
        if message["op"] == "reset":
            self.release(range(self.request_count))
            return {}, {}
        if message["op"] != "draft":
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
                probe_priors=message.get("probe_priors"),
                draft_cut_mode=message.get("draft_cut_mode"),
                probe_avg_lens=message.get("probe_avg_lens"),
                draft_cut_verify_grid=message.get("draft_cut_verify_grid"),
                draft_cut_base_ms=message.get("draft_cut_base_ms", 0.0),
                draft_cut_dense_head_ms=message.get("draft_cut_dense_head_ms"),
                draft_cut_paired=message.get("draft_cut_paired", False),
                draft_cut_peer_verify_ms=message.get("draft_cut_peer_verify_ms"),
                draft_cut_peer_draft_ms=message.get("draft_cut_peer_draft_ms"),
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
                probe_priors=None, draft_cut_mode=None, probe_avg_lens=None,
                draft_cut_verify_grid=None, draft_cut_base_ms=0.0,
                draft_cut_dense_head_ms=None, draft_cut_paired=False,
                draft_cut_peer_verify_ms=None, draft_cut_peer_draft_ms=None,
                wire_bin=False, sampling=None):
        from .cuda_graph import project_bounded_draft_cut

        batch = len(ids)
        depth = self.window - 1
        tokens = torch.full(
            (batch, self.window), self.mask, dtype=torch.int64, device=self.device
        )
        tokens[:, 0] = bonus
        pilot = repair = 0
        priors_t = None
        if draft_cut_budget is not None:
            pilot, repair = draft_cut_budget
            if (
                type(draft_cut_k) is not int or draft_cut_k < 0
                or probe_limits is None or probe_history is None
                or len(probe_limits) != batch or len(probe_history) != batch
                or any(type(n) is not int or not 0 <= n <= depth
                       for n in (*probe_limits, *probe_history))
                or (
                    probe_priors is not None
                    and (
                        len(probe_priors) != batch
                        or any(not (0.0 < float(x) < 1.0) for x in probe_priors)
                    )
                )
            ):
                raise ValueError("invalid per-request draft cut geometry")
        online_active = False
        online_stage1_mask = None
        online_limits_t = None
        online_capacities = None
        if (
            draft_cut_mode == "online"
            and probe_avg_lens is not None
            and probe_limits is not None
            and self.bounded_head is not None
            and self.bounded_graph is not None
        ):
            from ..block_cut.online_rk import compute_stage1_plan_from_avg_len
            online_capacities = sorted(self.bounded_head.buckets)
            online_head_ms = getattr(self.bounded_head, "head_ms", None)
            online_limits_cpu = torch.tensor(probe_limits, dtype=torch.int64)
            avg_cpu = torch.tensor(probe_avg_lens, dtype=torch.float32)
            cap_p, s1_mask_cpu, _, online_p_eval = compute_stage1_plan_from_avg_len(
                avg_cpu,
                online_limits_cpu,
                online_capacities,
                online_head_ms,
                depth=depth,
                dense_cap=batch * depth,
                dense_head_ms=draft_cut_dense_head_ms,
                pack_free_slots=True,
                dense_guard=True,
            )
            online_legal_total = int(sum(probe_limits))
            if cap_p > 0 and s1_mask_cpu is not None:
                pilot = int(cap_p)
                repair = 0
                online_limits_t = online_limits_cpu.to(self.device, non_blocking=True)
                online_stage1_mask = s1_mask_cpu.to(self.device, non_blocking=True)
                online_active = True
        sparse = online_active or (
            draft_cut_budget is not None
            and pilot > 0
            and self.bounded_head is not None
            and self.bounded_graph is not None
            and self.bounded_head.supports(pilot, repair)
            and pilot + repair <= sum(probe_limits)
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
            if probe_priors is not None:
                if torch.device(self.device).type == "cuda":
                    ppin = getattr(self, "_cut_priors_pin", None)
                    if ppin is None or ppin.shape[0] < batch:
                        ppin = torch.empty((max(batch, 128),), dtype=torch.float32, pin_memory=True)
                        self._cut_priors_pin = ppin
                    ppin.numpy()[:batch] = probe_priors
                    priors_t = ppin[:batch].to(self.device, non_blocking=True)
                else:
                    priors_t = torch.tensor(probe_priors, device=self.device, dtype=torch.float32)
            else:
                priors_t = None
            self.runner.decode_cuda_graph_runner = self.bounded_graph
        try:
            out = self.forward(
                ids=ids,
                starts=list(prefix),
                counts=[self.window] * batch,
                tokens=tokens.flatten(),
                draft=True,
                embeds=(
                    F.embedding(tokens.flatten(), self.embedding)
                    * getattr(self, "embed_scale", 1.0)
                    if getattr(self, "embed_scale", 1.0) != 1.0
                    else F.embedding(tokens.flatten(), self.embedding)
                ),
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
            if sparse and online_active:
                proposal = selector_proposer.propose_online(
                    pred_hidden,
                    anchor_token_ids=bonus,
                    limits=online_limits_t,
                    stage1_mask=online_stage1_mask,
                    cap_p=pilot,
                    verify_grid=draft_cut_verify_grid or [],
                    paired=bool(draft_cut_paired),
                    draft_base_ms=float(draft_cut_base_ms),
                    peer_verify_ms=draft_cut_peer_verify_ms,
                    peer_draft_ms=draft_cut_peer_draft_ms,
                    sampling=sampling,
                )
                pilot = proposal.pilot_rows
                repair = proposal.repair_rows_budget
                if model_gate is not None:
                    model_gate.finish_vocab_output()
                response["draft_candidate_limits"] = proposal.candidate_limits
                response["confidence"] = proposal.confidence.cpu().tolist()
                evaluated_rows = sum(proposal.candidate_limits)
                repair_rows = proposal.repair_rows_executed
            elif sparse:
                limits, history = cut_geometry.unbind()
                proposal = selector_proposer.propose_bounded(
                    pred_hidden,
                    anchor_token_ids=bonus,
                    limits=limits,
                    history=history,
                    budget=draft_cut_k,
                    pilot=pilot,
                    repair=repair,
                    priors=priors_t,
                    sampling=sampling,
                )
                repair = proposal.repair_rows_budget
                if model_gate is not None:
                    model_gate.finish_vocab_output()
                response["draft_candidate_limits"] = proposal.candidate_limits
                response["confidence"] = proposal.confidence.cpu().tolist()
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
            head_ms = selector_proposer.head_ms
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
            if online_active:
                from ..block_cut.online_rk import project_online_draft_cut
                proposed, scores, lengths, repairs, pilot, repair = project_online_draft_cut(
                    hidden,
                    self.bounded_head.project,
                    online_limits_t,
                    online_stage1_mask,
                    pilot,
                    online_capacities,
                    getattr(self.bounded_head, "head_ms", None),
                    draft_cut_verify_grid or [],
                    p_eval=online_p_eval,
                    legal_total=online_legal_total,
                    paired=bool(draft_cut_paired),
                    draft_base_ms=float(draft_cut_base_ms),
                    peer_verify_ms=draft_cut_peer_verify_ms,
                    peer_draft_ms=draft_cut_peer_draft_ms,
                )
            else:
                limits, _ = cut_geometry.unbind()
                if priors_t is None:
                    priors_t = torch.full((batch,), 0.5, device=self.device, dtype=torch.float32)
                proposed, scores, lengths, repairs = project_bounded_draft_cut(
                    hidden, self.bounded_head.project, limits, priors_t, draft_cut_k, pilot, repair,
                )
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
                torch.cuda.current_stream(self.device).synchronize()
                lay_np = lay_view.numpy()
                response["draft_candidate_limits"] = lay_np[:, 0].tolist()
                evaluated_rows = int(lay_np[:, 0].sum())
                repair_rows = int(lay_np[:, 1].sum())
                response["_bin_frames"] = {
                    "confidence": (conf_view.numpy().tobytes(), [batch, depth], "float32"),
                    "candidates": (cand_view.numpy().tobytes(), [batch, self.window], "int32"),
                }
            else:
                rows = torch.cat((layout.to(scores.dtype), scores), dim=1).cpu().tolist()
                response["draft_candidate_limits"] = [int(row[0]) for row in rows]
                response["confidence"] = [row[2:] for row in rows]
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
