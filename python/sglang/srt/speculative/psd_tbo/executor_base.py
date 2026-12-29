"""Native SGLang model executors for two-microbatch parallel block drafting.

Only the target process loads the target transformer. The drafter loads its
own transformer plus the target embedding/head weights, with independent KV
allocation. Greedy full-attention Qwen3 supports eager and CUDA Graph execution.
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..block_proposer.protocol import capabilities_for, draft_capabilities


def greedy_commit(candidate, predicted):
    """Return committed input count and newly generated outputs (incl. bonus)."""
    if not candidate or len(predicted) != len(candidate):
        raise ValueError("verify requires one prediction per candidate input")
    accepted = 0
    while accepted + 1 < len(candidate):
        if candidate[accepted + 1] != predicted[accepted]:
            break
        accepted += 1
    committed = accepted + 1
    return committed, candidate[1:committed] + [predicted[accepted]]


def draft_algorithm(owner):
    return getattr(getattr(owner, "args", None), "draft_algorithm", "dflash")


def draft_tensors(features, bonus, tokens, algorithm):
    caps = capabilities_for(algorithm)
    tensors = {"features": features, "bonus": bonus}
    if caps.is_ar_draft:
        tensors["tokens"] = tokens
        if not caps.uses_target_features:
            tensors["features"] = features.new_empty((tokens.shape[0], 0))
    return tensors


def resolve_checkpoint(path):
    if Path(path).is_dir():
        return Path(path)
    from huggingface_hub import hf_hub_download

    # A model-only cache need not include the repository's README/assets.
    return Path(hf_hub_download(path, "config.json", local_files_only=True)).parent


def load_checkpoint_tensor(path, key, *, device="cuda:0"):
    from safetensors import safe_open

    checkpoint = resolve_checkpoint(path)
    config = json.loads((checkpoint / "config.json").read_text())
    text_config = config.get("text_config", config)
    embedding = (
        "model.language_model.embed_tokens.weight"
        if config.get("model_type") in ("qwen3_5", "qwen3_5_moe", "gemma4", "muse_glimmer")
        else "model.embed_tokens.weight"
    )
    if key == "model.embed_tokens.weight" or (
        key == "lm_head.weight" and text_config.get("tie_word_embeddings", False)
    ):
        key = embedding

    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = [checkpoint / weight_map[key]] if key in weight_map else []
    else:
        shards = sorted(checkpoint.glob("*.safetensors"))
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as reader:
            if key in reader.keys():
                return reader.get_tensor(key).to(device=device, dtype=torch.bfloat16)
    raise ValueError(f"checkpoint does not contain {key}")


def _fc_dims(fc):
    in_dim = fc.in_features if hasattr(fc, "in_features") else fc.input_size
    out_dim = fc.out_features if hasattr(fc, "out_features") else fc.output_size
    return int(in_dim), int(out_dim)


class TargetFeatureProjector:
    """Project K-layer concatenated DFlash target features (K*H -> H) on target GPU.

    Mathematically identical to DFlashDraftModel.project_target_hidden:
        hidden_norm(fc(features))
    Shrinking features from K*H to H before NCCL transfer cuts wire traffic by Kx
    (5x on Qwen3, 8x on Qwen3.5) and removes the fc + hidden_norm GEMM from the
    drafter GPU. Follower TP ranks (rank > 0) never transmit features, so they
    only track the projected width without loading weights or running GEMMs.
    """

    def __init__(self, draft_model_path, *, device, rank=0):
        from safetensors import safe_open
        from sglang.srt.layers.layernorm import RMSNorm

        checkpoint = resolve_checkpoint(draft_model_path)
        config = json.loads((checkpoint / "config.json").read_text())
        eps = float(config.get("rms_norm_eps", 1e-6))
        self.rank = rank
        self.device = device
        self.fc_weight = None
        self.hidden_norm = None
        fc_keys = ("fc.weight", "encoder.fc.weight")
        norm_keys = ("hidden_norm.weight", "encoder.output_norm_enc.weight")
        if rank == 0:
            for k in fc_keys:
                try:
                    self.fc_weight = load_checkpoint_tensor(
                        draft_model_path, k, device=device
                    )
                    break
                except ValueError:
                    continue
            if self.fc_weight is None:
                raise ValueError(f"checkpoint does not contain any of {fc_keys}")
            norm_weight = None
            for k in norm_keys:
                try:
                    norm_weight = load_checkpoint_tensor(
                        draft_model_path, k, device=device
                    )
                    break
                except ValueError:
                    continue
            if norm_weight is None:
                raise ValueError(f"checkpoint does not contain any of {norm_keys}")
            self.out_features, self.in_features = (
                int(self.fc_weight.shape[0]),
                int(self.fc_weight.shape[1]),
            )
            self.hidden_norm = RMSNorm(self.out_features, eps=eps).to(
                device=device, dtype=torch.bfloat16
            )
            self.hidden_norm.weight.data.copy_(norm_weight)
        else:
            index = checkpoint / "model.safetensors.index.json"
            if index.is_file():
                weight_map = json.loads(index.read_text())["weight_map"]
                shards = sorted(
                    {
                        checkpoint / weight_map[k]
                        for k in (*fc_keys, *norm_keys)
                        if k in weight_map
                    }
                )
            else:
                shards = sorted(checkpoint.glob("*.safetensors"))
            shape = None
            has_norm = False
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as reader:
                    keys = reader.keys()
                    for k in fc_keys:
                        if k in keys:
                            shape = reader.get_slice(k).get_shape()
                            break
                    if any(k in keys for k in norm_keys):
                        has_norm = True
            if shape is None or not has_norm:
                raise ValueError(
                    f"checkpoint does not contain fc ({fc_keys}) and norm ({norm_keys})"
                )
            self.out_features, self.in_features = int(shape[0]), int(shape[1])

    def __call__(self, features):
        if features is None or features.numel() == 0:
            return features
        if features.shape[-1] == self.out_features:
            return features
        if features.shape[-1] != self.in_features:
            raise ValueError(
                f"target feature width {features.shape[-1]} does not match "
                f"draft fc.in_features {self.in_features}"
            )
        if self.rank != 0:
            return torch.empty(
                (features.shape[0], self.out_features),
                dtype=torch.bfloat16,
                device=features.device,
            )
        projected = torch.nn.functional.linear(features, self.fc_weight)
        return self.hidden_norm(projected).contiguous()


def remote_spec_kwargs(args, *, draft):
    """Keep target feature capture and draft query sizing on one native family."""
    caps = draft_capabilities(args)
    ar_draft = caps.is_ar_draft
    deep_spec = caps.uses_dspark_confidence_head
    return dict(
        speculative_algorithm=(
            (caps.algorithm.upper() if draft else None)
            if ar_draft
            else ("DSPARK" if deep_spec else "DFLASH")
        ),
        speculative_draft_model_path=(
            str(resolve_checkpoint(args.draft_model)) if draft or not ar_draft else None
        ),
        speculative_num_steps=args.block_size - 1 if ar_draft and draft else None,
        speculative_num_draft_tokens=(
            args.block_size if deep_spec or (ar_draft and draft) else None
        ),
        speculative_eagle_topk=1 if ar_draft and draft else None,
        speculative_dflash_block_size=None if deep_spec else args.block_size,
        speculative_dspark_block_size=args.block_size - 1 if deep_spec else None,
    )


class NativeExecutor:
    def __init__(self, args, *, draft, rank=0):
        from sglang.srt.distributed.parallel_state_wrapper import ParallelState
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        self.args = args
        self.graph_enabled = not getattr(
            args,
            "disable_draft_cuda_graph" if draft else "disable_target_cuda_graph",
            False,
        )
        self.tree_enabled = False
        self.last_graph = False
        self.last_graph_tokens = 0
        # Remote PSD uses compact causal verification with pruning off or auto.
        os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
        self.window = args.block_size
        self.device = torch.device("cuda", rank)
        torch.cuda.set_device(self.device)
        self.kv_offload = None
        self.request_count = (
            getattr(args, "max_running_requests", None) or 2 * args.microbatch
        )
        self.capacity = args.context_capacity
        self.capabilities = draft_capabilities(args)
        draft_algorithm = self.capabilities.algorithm
        ar_draft = self.capabilities.is_ar_draft
        self.capture_target_features = self.capabilities.uses_target_features
        tp = 1 if draft else args.target_tp
        target_path = resolve_checkpoint(args.model)
        target_cfg = json.loads((target_path / "config.json").read_text())
        target_attn_backend = (
            "triton"
            if target_cfg.get("model_type") in ("gemma4", "gemma4_text", "muse_glimmer", "muse_glimmer_text", "gpt_oss")
            else "flashinfer"
        )
        draft_attn_backend = "flashinfer"
        if getattr(args, "draft_model", None):
            draft_cfg_path = resolve_checkpoint(args.draft_model) / "config.json"
            if draft_cfg_path.is_file():
                draft_cfg = json.loads(draft_cfg_path.read_text())
                if draft_cfg.get("use_sliding_window") or (
                    "sliding_attention" in (draft_cfg.get("layer_types") or ())
                ):
                    draft_attn_backend = "triton"
        hybrid_options = {}
        self.hybrid_target = None
        if not draft:
            from .hybrid_target import hybrid_target_options

            hybrid_options = hybrid_target_options(target_path, args)
        server = ServerArgs(
            model_path=str(target_path),
            **remote_spec_kwargs(args, draft=draft),
            **hybrid_options,
            tp_size=tp,
            dtype="bfloat16",
            context_length=self.capacity,
            max_running_requests=self.request_count,
            mem_fraction_static=args.mem_fraction_static,
            disable_overlap_schedule=True,
            disable_custom_all_reduce=(
                not draft
                and tp == 2
                # SM120 RTX PRO graph IPC registration can reject custom AR.
                and torch.cuda.get_device_capability(self.device) == (12, 0)
            ),
            disable_cuda_graph=not self.graph_enabled,
            disable_prefill_cuda_graph=True,
            cuda_graph_max_bs_decode=args.microbatch,
            disable_radix_cache=True,
            skip_tokenizer_init=True,
            attention_backend=target_attn_backend,
            speculative_draft_attention_backend=draft_attn_backend,
            **(
                dict(swa_full_tokens_ratio=1.0, chunked_prefill_size=-1)
                if (target_attn_backend == "triton" or draft_attn_backend == "triton")
                else {}
            ),
            random_seed=1,
            page_size=1,
        )
        publish(server, role="scheduler")
        ps = ParallelState.trivial(
            tp_rank=rank, tp_size=tp, attn_tp_rank=rank, attn_tp_size=tp, gpu_id=rank
        )
        if draft:
            # A colocated SGLang draft reuses its target's groups. This process
            # has no target, so bootstrap an independent TP1 world first.
            from sglang.srt.configs.model_config import ModelConfig
            from sglang.srt.distributed.bootstrap import init_torch_distributed

            init_torch_distributed(
                server_args=server,
                model_config=ModelConfig.from_server_args(server),
                device="cuda",
                ps=ps,
                dist_port=args.local_port,
                is_draft_worker=False,
                local_omp_cpuid=None,
            )
        self.worker = TpModelWorker(
            server_args=server,
            gpu_id=rank,
            ps=ps,
            nccl_port=args.local_port,
            is_draft_worker=draft,
            context_length=self.capacity,
            draft_attention_backend=draft_attn_backend if draft else None,
        )
        self.runner = self.worker.model_runner
        if not draft:
            # Native SD budgets reserve both models on the target's device.
            # This target has no colocated drafter. Keep its feature-capture
            # configuration, but remove the remote draft's KV reservation.
            self.runner.spec_aux_config.eagle_draft_num_layers = None
            self.runner.spec_aux_config.dflash_draft_num_layers = None
        if draft:
            # A native colocated draft inherits a target-resolved KV budget and
            # therefore trusts MemoryPoolConfig without profiling memory again.
            # This independent draft has its own GPU: resolve the budget using
            # its actual model and mem_fraction_static before allocating KV.
            self.runner.init_kv_cache_configurator()
            config = self.runner.kv_cache_configurator._resolve_memory_pool_config(
                self.runner.pre_model_load_memory
            )
            self.worker.alloc_memory_pool(memory_pool_config=config)
        else:
            # Same automatic profiling path used by a native target server.
            self.worker.alloc_memory_pool()
        if self.runner.max_running_requests < self.request_count:
            raise RuntimeError("local KV budget cannot hold the requested concurrency")
        print(
            json.dumps(
                dict(
                    kv_pool="independent_draft" if draft else "independent_target",
                    draft_algorithm=draft_algorithm,
                    token_budget_source="native_memory_profile",
                    max_total_tokens=None,
                    allocated_tokens=self.runner.max_total_num_tokens,
                    max_running_requests=self.runner.max_running_requests,
                    context_capacity=self.capacity,
                    mem_fraction_static=args.mem_fraction_static,
                )
            ),
            flush=True,
        )
        if ar_draft and not draft:
            # Only the causal, ragged verify geometry uses the DFlash carrier.
            # No DFlash model/config/checkpoint is loaded for an AR drafter.
            # Allocate a target-only pool first; the remote drafter owns its KV.
            from sglang.srt.runtime_context import get_context
            from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

            get_context().override(
                "sbo_spectre.ar_causal_verify",
                speculative_algorithm="DFLASH",
                speculative_num_draft_tokens=self.window,
                speculative_num_steps=self.window - 1,
            )
            self.runner.spec_algorithm = SpeculativeAlgorithm.DFLASH
            if draft_algorithm == "eagle3":
                cfg = json.loads(
                    (resolve_checkpoint(args.draft_model) / "config.json").read_text()
                )
                eagle_cfg = cfg.get("eagle_config") or {}
                if not eagle_cfg.get("use_aux_hidden_state", True):
                    raise ValueError(
                        "remote SBO-spectre requires EAGLE3 auxiliary features"
                    )
                aux = self.runner.spec_aux_config
                aux.eagle_use_aux_hidden_state = True
                aux.eagle_aux_hidden_state_layer_ids = eagle_cfg.get(
                    "eagle_aux_hidden_state_layer_ids"
                )
        from .cuda_graph import (
            enlarge_prefill_plan_workspace,
            required_prefill_plan_workspace_bytes,
        )

        workspace_bytes = required_prefill_plan_workspace_bytes(args.microbatch)
        if workspace_bytes:
            from sglang.srt.environ import envs

            if envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get() < workspace_bytes:
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(workspace_bytes)
        self.worker.init_attention_backends()
        if not draft and not hybrid_options and target_attn_backend == "flashinfer":
            from sglang.srt.layers.attention.flashinfer_verify_tile64 import (
                enable_verify_tile64,
            )

            verify_backends = [self.runner.attn_backend, self.runner.decode_attn_backend]
            verify_backends.extend(self.runner.decode_attn_backend_group or [])
            for backend in {id(b): b for b in verify_backends if b is not None}.values():
                enable_verify_tile64(backend)
            print("[PSD target] FlashInfer Verify CTA_TILE_Q=64", flush=True)
        if workspace_bytes:
            # Graph capture may use a separate decode backend instance.
            backends = [self.runner.attn_backend, self.runner.decode_attn_backend]
            backends.extend(self.runner.decode_attn_backend_group or [])
            for backend in {id(b): b for b in backends if b is not None}.values():
                enlarge_prefill_plan_workspace(backend, args.microbatch)
        if hybrid_options.get("enable_linear_replayssm_spec"):
            from .hybrid_target import HybridTargetState

            self.hybrid_target = HybridTargetState(self.runner, self.request_count)
            self.rows = self.hybrid_target.rows
        else:
            self.rows = self.runner.req_to_token_pool.alloc_rows(self.request_count)
        if self.rows is None:
            raise RuntimeError("unable to allocate request rows")
        # Request-index rows are separate from the preallocated KV backing.
        # Assign KV slots from that pool only as each request grows.
        self.mapping = torch.empty(
            (self.request_count, self.capacity), device=self.device, dtype=torch.int64
        )
        self.allocation_lengths = [0] * self.request_count
        self.peak_resident_tokens = 0
        from .execution import GeometryWorkspace

        self.geometry_workspace = GeometryWorkspace(
            self.device, self.rows, self.mapping
        )
        # Register shared-slot dependencies BEFORE capturing the full model.
        # Layer copies become graph nodes; Python hooks need not run on replay.
        if not draft:
            if getattr(args, "target_kv_offload_fraction", 0.):
                from .kv_offload import TargetKVOffload

                self.kv_offload = TargetKVOffload(self, args.target_kv_offload_fraction)
            from .cuda_graph import install_target_graph_runner

            install_target_graph_runner(
                self.runner, capture_features=self.capture_target_features
            )
            self.worker.init_cuda_graphs(capture_decode_cuda_graph=self.graph_enabled)

    def release(self, ids):
        if self.kv_offload is not None:
            self.kv_offload.release(ids)
            return
        chunks = [
            self.mapping[i, : self.allocation_lengths[i]]
            for i in ids
            if self.allocation_lengths[i]
        ]
        if chunks:
            self.runner.token_to_kv_pool_allocator.free(torch.cat(chunks))
        for i in ids:
            self.allocation_lengths[i] = 0

    def ensure_capacity(self, ids, required):
        growth = [
            max(
                0,
                min(self.capacity, ((n + 63) // 64) * 64) - self.allocation_lengths[i],
            )
            for i, n in zip(ids, required)
        ]
        if not sum(growth):
            return
        allocator = self.runner.token_to_kv_pool_allocator
        allocation = allocator.alloc(sum(growth))
        if allocation is None:
            raise RuntimeError(
                f"PSD KV pool exhausted: need {sum(growth)} additional tokens, available {allocator.available_size()}"
            )
        offset = 0
        table = self.runner.req_to_token_pool.req_to_token
        for i, count in zip(ids, growth):
            if count:
                start = self.allocation_lengths[i]
                locations = allocation[offset : offset + count]
                self.mapping[i, start : start + count] = locations
                table[self.rows[i], start : start + count] = locations.to(table.dtype)
                self.allocation_lengths[i] += count
                offset += count
        if self.kv_offload is not None:
            self.kv_offload.observe_residency()
        else:
            self.peak_resident_tokens = max(self.peak_resident_tokens,
                                            sum(self.allocation_lengths))

    def geometry(self, ids, starts, counts):
        if len(ids) != len(starts) or len(ids) != len(counts):
            raise ValueError("batch geometry mismatch")
        if any(i < 0 or i >= self.request_count for i in ids):
            raise ValueError("request ID outside reserved cohort")
        if any(s < 0 or n < 1 or s + n > self.capacity for s, n in zip(starts, counts)):
            raise ValueError("request exceeds reserved context capacity")
        if self.kv_offload is not None:
            self.kv_offload.prepare(ids)
        self.ensure_capacity(ids, [s + n for s, n in zip(starts, counts)])
        workspace = getattr(self, "geometry_workspace", None)
        if workspace is not None:
            return workspace.prepare(ids, starts, counts)
        positions = torch.cat(
            [torch.arange(s, s + n, device=self.device) for s, n in zip(starts, counts)]
        )
        locations = torch.cat(
            [self.mapping[i, s : s + n] for i, s, n in zip(ids, starts, counts)]
        )
        rows = torch.tensor(
            [self.rows[i] for i in ids], device=self.device, dtype=torch.int64
        )
        return rows, positions, locations

    def _upload_seq_lens(self, seq):
        n = len(seq)
        if torch.device(self.device).type != "cuda":
            return torch.tensor(seq, device=self.device, dtype=torch.int64)
        slots = 4
        ring = getattr(self, "_seq_lens_ring", None)
        if ring is None or ring[0][0].shape[0] < n:
            cap = max(n, getattr(self, "request_count", 256), 256)
            pins = [torch.empty((cap,), dtype=torch.int64, pin_memory=True) for _ in range(slots)]
            devs = [torch.empty((cap,), dtype=torch.int64, device=self.device) for _ in range(slots)]
            evs = [torch.cuda.Event() for _ in range(slots)]
            used = [False] * slots
            ring = [pins, [p.numpy() for p in pins], devs, evs, used, 0]
            self._seq_lens_ring = ring
        pins, nps, devs, evs, used, idx = ring
        ring[5] = (idx + 1) % slots
        if used[idx] and not evs[idx].query():
            evs[idx].synchronize()
        nps[idx][:n] = seq
        out = devs[idx][:n]
        out.copy_(pins[idx][:n], non_blocking=True)
        evs[idx].record(torch.cuda.current_stream(self.device))
        used[idx] = True
        return out

    def forward(
        self,
        *,
        ids,
        starts,
        counts,
        tokens,
        prefill=False,
        draft=False,
        embeds=None,
        tree=None,
        layout=None,
        model_gate=None,
    ):
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        rows, positions, locations = self.geometry(ids, starts, counts)
        custom_mask = None
        seq = [s + n for s, n in zip(starts, counts)] if prefill else starts
        # DFlash's uniform FlashInfer graph planner consumes final KV lengths
        # on the host, while generate_attn_arg_prefill adds the window to the
        # device-side prefix. Supplying only prefix to the host can omit the
        # last split-KV partition. Match native dflash_worker_v2's contract.
        host_seq = [s + n for s, n in zip(starts, counts)] if draft else seq
        mode = ForwardMode.EXTEND if prefill else ForwardMode.TARGET_VERIFY
        capture = (
            CaptureHiddenMode.NULL
            if draft or not getattr(self, "capture_target_features", True)
            else CaptureHiddenMode.FULL
        )
        if layout is None and not prefill and not draft and tree is None:
            layout = RaggedVerifyLayout.from_verify_lens(
                verify_lens_cpu=counts,
                device=self.device,
                grid=self.verify_graph_grid() or [sum(counts)],
            )
        if layout is not None and layout.graph_num_tokens > sum(counts):
            padding = layout.graph_num_tokens - sum(counts)
            # KV slot zero is the allocator's dummy slot, never a live request.
            tokens = F.pad(tokens, (0, padding))
            positions = F.pad(positions, (0, padding))
            locations = F.pad(locations, (0, padding))
        spec = (
            None
            if prefill
            else DFlashVerifyInput(
                draft_token=tokens,
                positions=positions,
                draft_token_num=(
                    getattr(self, "query_token_num", self.window)
                    if draft
                    else (max(counts) if tree is not None else self.window)
                ),
                ragged_verify_layout=layout,
                custom_mask=custom_mask,
                is_tree=tree is not None,
                topk=2 if tree is not None else 1,
                capture_hidden_mode=capture,
            )
        )
        batch = ForwardBatch(
            forward_mode=mode,
            batch_size=len(ids),
            input_ids=tokens,
            req_pool_indices=rows,
            seq_lens=self._upload_seq_lens(seq),
            seq_lens_cpu=torch.tensor(host_seq, dtype=torch.int32),
            out_cache_loc=locations,
            seq_lens_sum=sum(host_seq),
            positions=positions,
            spec_algorithm=(
                SpeculativeAlgorithm.DSPARK
                if draft_capabilities(self).uses_dspark_confidence_head
                else SpeculativeAlgorithm.DFLASH
            ),
            spec_info=spec,
            capture_hidden_mode=capture,
            input_embeds=embeds,
            global_num_token_non_padded_cpu=len(tokens),
        )
        if prefill:
            batch.extend_num_tokens = sum(counts)
            batch.extend_seq_lens = torch.tensor(
                counts, device=self.device, dtype=torch.int32
            )
            batch.extend_prefix_lens = torch.tensor(
                starts, device=self.device, dtype=torch.int32
            )
            batch.extend_seq_lens_cpu = list(counts)
            batch.extend_prefix_lens_cpu = list(starts)
            batch.extend_logprob_start_lens_cpu = [0] * len(ids)
            batch.extend_start_loc = torch.tensor(
                [sum(counts[:i]) for i in range(len(ids))],
                device=self.device,
                dtype=torch.int32,
            )
        if tree is not None:
            from sglang.srt.speculative.block_tree_graph import prepare_tree_graph_batch

            if not prepare_tree_graph_batch(
                batch, self.runner.decode_cuda_graph_runner, counts
            ):
                batch.spec_info.ragged_verify_layout = (
                    RaggedVerifyLayout.from_verify_lens(
                        verify_lens_cpu=counts, device=self.device, grid=[sum(counts)]
                    )
                )
            layout = batch.spec_info.ragged_verify_layout
        hybrid_target = getattr(self, "hybrid_target", None)
        if hybrid_target is not None:
            hybrid_target.prepare_batch(batch, ids, starts, prefill=prefill)
        if model_gate is None:
            result = self.runner.forward(batch)
        else:
            from .async_overlap import gated_forward

            result = gated_forward(self.runner, batch, model_gate)
        if self.kv_offload is not None:
            self.kv_offload.finish_forward()
        self.last_graph = result.can_run_graph
        self.last_graph_tokens = len(batch.input_ids)
        if self.graph_enabled and not prefill and not result.can_run_graph:
            raise RuntimeError(
                "PSD decode CUDA Graph was enabled but this batch did not replay"
            )
        out = result.logits_output
        if layout is not None:
            # The native runner returns graph-size buffers. Never commit padding.
            out.next_token_logits = out.next_token_logits[: sum(counts)]
            if out.hidden_states is not None:
                out.hidden_states = out.hidden_states[: sum(counts)]
        return out

    def verify_graph_grid(self):
        graph = getattr(self.runner, "decode_cuda_graph_runner", None)
        return list(getattr(graph, "capture_num_tokens", None) or [])


