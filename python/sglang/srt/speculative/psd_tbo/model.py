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
    tensors = {"features": features, "bonus": bonus}
    if algorithm not in ("dflash", "dspark"):
        tensors["tokens"] = tokens
        if algorithm == "standalone":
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
        if config.get("model_type") in ("qwen3_5", "qwen3_5_moe")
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
        if rank == 0:
            self.fc_weight = load_checkpoint_tensor(
                draft_model_path, "fc.weight", device=device
            )
            norm_weight = load_checkpoint_tensor(
                draft_model_path, "hidden_norm.weight", device=device
            )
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
                shards = (
                    [checkpoint / weight_map["fc.weight"]]
                    if "fc.weight" in weight_map
                    else []
                )
            else:
                shards = sorted(checkpoint.glob("*.safetensors"))
            shape = None
            has_norm = False
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as reader:
                    keys = reader.keys()
                    if "fc.weight" in keys:
                        shape = reader.get_slice("fc.weight").get_shape()
                    if "hidden_norm.weight" in keys:
                        has_norm = True
            if shape is None or not has_norm:
                raise ValueError("checkpoint does not contain fc.weight and hidden_norm.weight")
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
    algorithm = getattr(args, "draft_algorithm", "dflash")
    ar_draft = algorithm not in ("dflash", "dspark")
    deep_spec = algorithm == "dspark"
    return dict(
        speculative_algorithm=(
            (algorithm.upper() if draft else None)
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
        self.tree_enabled = bool(getattr(args, "tree_budget", 0))
        self.last_graph = False
        self.last_graph_tokens = 0
        # Remote PSD uses compact causal verification with pruning off or auto.
        os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
        self.window = (
            args.tree_budget if self.tree_enabled and not draft else args.block_size
        )
        self.device = torch.device("cuda", rank)
        torch.cuda.set_device(self.device)
        self.kv_offload = None
        self.request_count = (
            getattr(args, "max_running_requests", None) or 2 * args.microbatch
        )
        self.capacity = args.context_capacity
        draft_algorithm = getattr(args, "draft_algorithm", "dflash")
        ar_draft = draft_algorithm not in ("dflash", "dspark")
        optimized = os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") != "1"
        self.capture_target_features = not (
            optimized and draft_algorithm == "standalone"
        )
        tp = 1 if draft else args.target_tp
        target_path = resolve_checkpoint(args.model)
        hybrid_options = {}
        self.hybrid_target = None
        if not draft:
            from .hybrid_target import hybrid_target_options

            hybrid_options = hybrid_target_options(target_path, args, optimized=optimized)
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
            attention_backend="flashinfer",
            speculative_draft_attention_backend="flashinfer",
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
            draft_attention_backend="flashinfer" if draft else None,
        )
        self.runner = self.worker.model_runner
        if self.tree_enabled and not draft:
            self.runner.tree_verify_budget = int(args.tree_budget)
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
        self.worker.init_attention_backends()
        if not draft and not hybrid_options:
            from sglang.srt.layers.attention.flashinfer_verify_tile64 import (
                enable_verify_tile64,
            )

            verify_backends = [self.runner.attn_backend, self.runner.decode_attn_backend]
            verify_backends.extend(self.runner.decode_attn_backend_group or [])
            for backend in {id(b): b for b in verify_backends if b is not None}.values():
                enable_verify_tile64(backend)
            print("[PSD target] FlashInfer Verify CTA_TILE_Q=64", flush=True)
        if getattr(args, "execution_mode", "psd_tbo") in ("pre_draft", "sbo_spectre"):
            from .cuda_graph import enlarge_prefill_plan_workspace

            # Graph capture may use a separate decode backend instance.
            backends = [self.runner.attn_backend, self.runner.decode_attn_backend]
            backends.extend(self.runner.decode_attn_backend_group or [])
            for backend in {id(b): b for b in backends if b is not None}.values():
                enlarge_prefill_plan_workspace(backend, args.microbatch)
        if hybrid_options:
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
        self.geometry_workspace = None
        if os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") != "1":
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
            if optimized:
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
        if tree is not None:
            from .tree_execution import tree_attention_geometry

            custom_mask, positions = tree_attention_geometry(tree, starts, counts)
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
            seq_lens=torch.tensor(seq, device=self.device, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(host_seq, dtype=torch.int32),
            out_cache_loc=locations,
            seq_lens_sum=sum(host_seq),
            positions=positions,
            spec_algorithm=(
                SpeculativeAlgorithm.DSPARK
                if draft_algorithm(self) == "dspark"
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


class RemoteDraftExecutor(NativeExecutor):
    def __init__(self, args):
        super().__init__(args, draft=True)
        from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

        self.model = self.runner.model
        cfg = parse_dflash_draft_config(
            draft_hf_config=self.runner.model_config.hf_config
        )
        if cfg.is_domino or self.model.candidate_selector is not None:
            raise ValueError("psd_tbo requires vanilla DFlash")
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
        from .cuda_graph import BoundedDraftHead, ContextKVGraphs, DraftHead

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
        self.draft_head = DraftHead(self.head, self.window, args.microbatch, fused=fused)
        self.bounded_head = None
        self.bounded_graph = None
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
        features, bonus = values["features"], values["bonus"]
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
        if "draft_cut_budget" in message:
            return self.propose(
                ids, prefix, bonus,
                model_gate=message.get("model_gate"),
                draft_cut_budget=message["draft_cut_budget"],
                draft_cut_k=message.get("draft_cut_k"),
                probe_limits=message.get("probe_limits"),
                probe_history=message.get("probe_history"),
            )
        if "model_gate" in message:
            return self.propose(ids, prefix, bonus, model_gate=message["model_gate"])
        return self.propose(ids, prefix, bonus)

    def propose(self, ids, prefix, bonus, *, model_gate=None, draft_cut_budget=None,
                draft_cut_k=None, probe_limits=None, probe_history=None):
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
        sparse = (
            draft_cut_budget is not None
            and self.bounded_head is not None and self.bounded_graph is not None
            and self.bounded_head.supports(pilot, repair)
            and pilot + repair <= sum(probe_limits)
        )
        if sparse and model_gate is not None:
            model_gate.include_vocab_output = True
        if sparse:
            cut_geometry = torch.tensor((probe_limits, probe_history), pin_memory=True)
            cut_geometry = cut_geometry.to(self.device, non_blocking=True)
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
        if sparse:
            hidden = out.hidden_states[:batch * self.window].reshape(batch, self.window, -1)[:, 1:]
            limits, history = cut_geometry.unbind()
            proposed, scores, lengths, repairs, swap_stats = project_bounded_draft_cut(
                hidden, self.bounded_head.project, limits, history, draft_cut_k, pilot, repair,
                return_swap_stats=True,
            )
            base_gain_t, demand_t, sampled_t = swap_stats
            layout = torch.stack((lengths, repairs), dim=1)
            if model_gate is not None:
                model_gate.finish_vocab_output()
            # Transfer lengths, confidence, and compact Stage-1 swap stats together.
            swap_vec = torch.cat((base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t))
            rows = torch.cat((layout.to(scores.dtype), scores), dim=1).cpu().tolist()
            swap_host = swap_vec.cpu().tolist()
            response["draft_candidate_limits"] = [int(row[0]) for row in rows]
            response["confidence"] = [row[2:] for row in rows]
            response["draft_cut_swap_stats"] = dict(
                base_gain=swap_host[0],
                repair_demand=int(round(swap_host[1])),
                cum_gains=swap_host[2:],
            )
            head_ms = getattr(self.bounded_head, "head_ms", None)
            if head_ms and not getattr(self, "_sent_head_ms", False):
                response["draft_head_ms"] = head_ms
                self._sent_head_ms = True
            evaluated_rows = sum(response["draft_candidate_limits"])
            repair_rows = sum(int(row[1]) for row in rows)
        else:
            pilot = repair = 0
            if self.last_graph:
                proposed, scores = self.draft_head.proposed[:batch], self.draft_head.confidence[:batch]
            else:
                proposed, scores = self.draft_head.compute(out.hidden_states)
            response["confidence"] = scores.cpu().tolist()
            if draft_cut_budget is not None:
                response["draft_candidate_limits"] = probe_limits
        if draft_cut_budget is not None:
            dense_rows = reference_bs * depth
            response["draft_cut_budget"] = [pilot, repair]
            response["draft_cut_counts"] = dict(
                steps=1, active_steps=int(sparse), available_rows=batch * depth,
                evaluated_rows=evaluated_rows,
                projected_rows=pilot + repair if sparse else dense_rows,
                dense_reference_rows=dense_rows, repair_rows=repair_rows,
            )
        tokens[:, 1:] = proposed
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


class TargetExecutor(NativeExecutor):
    def __init__(self, args, rank):
        super().__init__(args, draft=False, rank=rank)
        self.target_sampling_generator = None
        self.execution_optimized = os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") != "1"
        if self.execution_optimized:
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
        if draft_algorithm(self) == "dflash" and self.capture_target_features:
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
        if not self.execution_optimized or self.tree_enabled:
            raise ValueError("target KV offload requires the optimized chain executor")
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
            8 if draft_algorithm(self) not in ("dflash", "dspark") else 0
        )

    def _sample_predictions(self, logits, sampling, counts):
        if sampling is None:
            return logits.argmax(-1)

        from sglang.srt.distributed import get_tp_group

        # Draw once so that every TP rank commits an identical prefix and bonus.
        group = get_tp_group()
        if group.is_first_rank:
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
        self.release(ids)
        counts = [len(p) for p in prompts]
        tokens = torch.tensor(
            [t for p in prompts for t in p], device=self.device, dtype=torch.int64
        )
        out = self.forward(
            ids=ids, starts=[0] * len(ids), counts=counts, tokens=tokens, prefill=True
        )
        bonus = self._sample_predictions(
            out.next_token_logits, sampling, [1] * len(ids) if sampling else None
        )
        if bonus.numel() != len(ids) or (
            getattr(self, "capture_target_features", True) and out.hidden_states is None
        ):
            raise RuntimeError(
                "target prefill did not return full context features and bonus tokens"
            )
        packet = dict(op="draft", request_ids=ids, starts=[0] * len(ids), counts=counts)
        features = (
            out.hidden_states.contiguous()
            if out.hidden_states is not None
            else tokens.new_empty((sum(counts), 0), dtype=torch.bfloat16)
        )
        projector = getattr(self, "feature_projector", None)
        if projector is not None and features.numel() > 0:
            features = projector(features)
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
               prepared=None, model_gate=None, after_launch=None):
        if self.tree_enabled:
            from .tree_execution import verify_tree

            if tree_metadata is None:
                raise ValueError("tree verify requires proposal topology metadata")
            return verify_tree(self, lane, keep, candidates, tree_metadata)
        if not getattr(self, "execution_optimized", False):
            return self._verify_legacy(lane, keep, candidates)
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
        ar_draft = draft_algorithm(self) not in ("dflash", "dspark")
        hybrid_target = getattr(self, "hybrid_target", None)
        commits, generated, bonus, features, inputs, boundary = workspace.finish(
            candidates,
            self._sample_predictions(out.next_token_logits, lane.get("sampling"), keep),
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

    def _verify_legacy(self, lane, keep, candidates):
        keep = self._clip_keep(lane, keep, candidates, check_anchor=True)
        tokens = torch.cat([candidates[i, :n] for i, n in enumerate(keep)])
        start_ns = time.monotonic_ns()
        out = self.forward(
            ids=lane["ids"], starts=lane["prefix"], counts=keep, tokens=tokens
        )
        predictions = self._sample_predictions(
            out.next_token_logits, lane.get("sampling"), keep
        ).cpu().tolist()
        candidate_list = candidates.cpu().tolist()
        commits, next_bonus, features, boundary = [], [], [], []
        offset = 0
        for i, count in enumerate(keep):
            n, generated = greedy_commit(
                candidate_list[i][:count], predictions[offset : offset + count]
            )
            commits.append(n)
            next_bonus.append(generated[-1])
            boundary.append(int(n == count and count < self.window
                                and candidate_list[i][count] == generated[-1]))
            lane["output"][i].extend(generated)
            features.append(out.hidden_states[offset : offset + n])
            offset += count
        if offset != len(predictions):
            raise RuntimeError("compact verify produced unexpected logits row count")
        bonus = torch.tensor(next_bonus, device=self.device, dtype=torch.int64)
        features = torch.cat(features).contiguous()
        torch.cuda.current_stream(self.device).synchronize()
        algorithm = draft_algorithm(self)
        input_tokens = (
            torch.cat([candidates[i, :n] for i, n in enumerate(commits)]).contiguous()
            if algorithm != "dflash"
            else None
        )
        self._store_verify(lane, commits, bonus, features, input_tokens)
        result = self._verify_result(start_ns, commits, keep)
        result["per_request_boundary_accept"] = boundary
        return result
