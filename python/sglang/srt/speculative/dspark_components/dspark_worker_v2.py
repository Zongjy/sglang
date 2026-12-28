import logging
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
from typing import Callable, Optional, Protocol, runtime_checkable

import torch

from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
    is_unified_kv_triton,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.environ import envs
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    compute_position,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
    draft_is_deepseek_v4,
    resolve_runtime_config,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    make_next_draft_input,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    maybe_build_draft_sampler,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    alloc_verify_window,
    dp_global_verify_tier_num_tokens,
    idle_ragged_layout,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    verify_logits_adjustments_are_noop,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    build_grammar_vocab_mask,
    draft_tp_context,
    prepare_mamba_track_for_verify,
)
from sglang.srt.utils import (
    is_cuda,
    is_cuda_alike,
    is_npu,
    is_pin_memory_available,
)

logger = logging.getLogger(__name__)

_is_npu = is_npu()


@runtime_checkable
class _SupportsDSparkTargetHiddenProjection(Protocol):
    def set_dspark_target_hidden_projector(
        self,
        projector: Callable[[torch.Tensor], torch.Tensor],
        *,
        num_context_features: int,
    ) -> bool: ...

    def should_project_dspark_target_hidden(
        self,
        *,
        forward_mode: ForwardMode,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> bool: ...


def _configure_target_hidden_projection(
    *, target_model, draft_model, is_deepseek_v4_draft: bool
) -> bool:
    """Install the optional token-major projection before the target SP gather."""
    if is_deepseek_v4_draft:
        return False
    if not draft_model.supports_pre_gather_target_hidden_projection:
        return False
    if not isinstance(target_model, _SupportsDSparkTargetHiddenProjection):
        return False
    return bool(
        target_model.set_dspark_target_hidden_projector(
            draft_model.project_target_hidden,
            num_context_features=int(draft_model.num_context_features),
        )
    )


class DSparkWorkerV2(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        ps: ParallelState,
        nccl_port: int,
        target_worker: TpModelWorker,
        draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.ps = ps
        self.nccl_port = nccl_port
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = target_worker.device

        self._draft_is_moe = draft_is_deepseek_v4()
        self._draft_dp_context_enabled = (
            get_parallel().enable_dp_attention and not self._draft_is_moe
        )
        self._is_pd_prefill = get_disagg().disaggregation_mode == "prefill"
        self._decode_graph_allowed = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and not self._is_pd_prefill
        )
        if (
            get_parallel().enable_dp_attention
            and self._draft_is_moe
            and ps.attn_tp_size > 1
        ):
            raise ValueError(
                "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires "
                "attn_tp == 1 (set --dp-size == --tp). attn_tp > 1 corrupts the "
                "MoE-under-DP all-reduce."
            )

        with self._draft_context():
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                ps=replace(ps, pp_rank=0, pp_size=1),
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPARK",
                attention_backend_override=(
                    DSV4_DRAFT_ATTENTION_BACKEND if self._draft_is_moe else None
                ),
                draft_worker_cls=draft_worker_cls,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        self._draft_sampler = None

        # The mask token is input-only (it is embedded, never sampled), so its
        # bound is the embedding-table row count: the PADDED vocab when the
        # target pads its embedding (e.g. Inkling true vocab 200058, padded
        # 201024, mask 200064), else the plain vocab size.
        target_model_config = self.target_worker.model_runner.model_config
        target_embed_rows = (
            getattr(target_model_config.hf_text_config, "padded_vocab_size", None)
            or target_model_config.vocab_size
        )
        # muP targets declare logits_mup_width_multiplier; the draft was
        # trained against the folded head, so compute_base_logits divides.
        self.draft_model.logits_mup_width_multiplier = getattr(
            target_model_config.hf_text_config, "logits_mup_width_multiplier", None
        )
        draft_cfg = getattr(self.draft_model, "draft_config", None)
        self.draft_model.logits_output_multiplier = float(
            getattr(draft_cfg, "output_multiplier", 1.0) if draft_cfg is not None else 1.0
        )
        self.draft_model.logits_final_softcapping = (
            getattr(draft_cfg, "final_logit_softcapping", None) if draft_cfg is not None else None
        )
        self._target_is_mambaish = mambaish_config(target_model_config) is not None
        runtime_config = resolve_runtime_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            target_vocab_size=int(target_embed_rows),
        )
        self.gamma = runtime_config.gamma
        self.verify_num_draft_tokens = runtime_config.verify_num_draft_tokens
        self.sample_from_anchor = bool(self.draft_model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.speculative_num_draft_tokens = self.verify_num_draft_tokens
        self._mask_token_id = runtime_config.mask_token_id

        self._tree_decoder = None
        if get_spec().speculative_tree_budget:
            from sglang.srt.speculative.dspark_components.dspark_tree import (
                BlockTreeDecoder,
            )

            self._tree_decoder = BlockTreeDecoder(self)

        parallel = get_parallel()
        self._tp_sync = SpecTpSync(
            parallel.attn_tp_group
            if parallel.enable_dp_attention
            else parallel.tp_group
        )
        self._draft_graph_group = (
            parallel.attn_tp_group
            if self._draft_dp_context_enabled
            else parallel.tp_group
        )

        if self.ps.tp_rank == 0:
            logger.info(
                "Initialized DSpark draft runner. attention_backend=%s, model=%s, "
                "gamma=%s, verify_num_draft_tokens=%s, query_token_num=%s, "
                "sample_from_anchor=%s, mask_token_id=%s, markov_head=%s",
                bundle.resolved_attention_backend,
                self.draft_model.__class__.__name__,
                self.gamma,
                self.verify_num_draft_tokens,
                self.query_token_num,
                self.sample_from_anchor,
                self._mask_token_id,
                type(self.draft_model.markov_head).__name__,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num), device=self.device
        )

        if getattr(self.draft_model, "uses_own_vocab_modules", False):
            if self.ps.tp_rank == 0:
                logger.info(
                    "DSpark draft uses its checkpoint-local embedding and LM head."
                )
        else:
            target_model = self.target_worker.model_runner.model
            lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
            if lm_head is None or not hasattr(lm_head, "weight"):
                raise RuntimeError(
                    "DSpark requires the target model to expose `lm_head` with `weight`."
                )
            self.draft_model.attach_shared_modules(
                embed_tokens=unwrap_lora_layer(
                    self._resolve_target_embed_tokens(target_model)
                ),
                lm_head=lm_head,
            )
        self._target_hidden_projection_enabled = False

        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self.draft_model,
            gamma=self.gamma,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=self.ps.tp_rank,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._tp_sync,
        )
        if (
            get_parallel().enable_dp_attention
            and not self._draft_is_moe
            and self._verify_planner.is_compact_mode
            and self._decode_graph_allowed
        ):
            raise ValueError(
                "DSpark dense-draft compact verify under --enable-dp-attention does not "
                "yet support cuda graph (idle DP groups cannot join the token-keyed "
                "compact graph). Re-run with --disable-cuda-graph (eager is lossless), "
                "or use SGLANG_RAGGED_VERIFY_MODE=static. The dsv4 (MoE) draft supports "
                "cuda graph under DP."
            )
        self._kv_injector = TargetHiddenKvInjector(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            model_runner=self.model_runner,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
        )
        self._proposer = DraftBlockProposer(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            gamma=self.gamma,
            mask_token_id=self._mask_token_id,
            draft_block_spec_info=self._draft_block_spec_info,
            tp_sync=self._tp_sync,
            dp_moe_sync=self._draft_is_moe and get_parallel().enable_dp_attention,
        )
        self._probe_counts = None
        self._probe_previous = None
        self._probe_graphs = None
        self._joint_budget_allocator = None
        self._ablation = None
        self._probe_acc = None
        self._probe_rej = None
        self._probe_slot_rid = {}
        self._probe_slot_has_hist = set()
        self._probe_enabled = get_spec().speculative_dflash_draft_cut == "on"
        if self._probe_enabled:
            from ..dflash_draft_probe import empty_counts
            from ..psd_tbo.draft_cut import JointBudgetAllocator
            if (not self._verify_planner.uses_dflash_dcut or self.ps.tp_size not in (1, 2)
                    or get_spec().speculative_dflash_verify_cut_online_calibration
                    or get_spec().speculative_verify_cut_metrics or self._tree_decoder is not None):
                raise ValueError("Draft cut needs TP1/TP2 independent DFlash chain verification with raw confidence")
            if self.ps.tp_size > 1 and parallel.enable_dp_attention:
                raise ValueError("TP draft probe requires the same batch on all vocabulary shards")
            self._probe_counts = empty_counts()
            self._probe_actions = {}
            self._probe_includes_warmup = True
            self._joint_budget_allocator = JointBudgetAllocator(
                self.verify_num_draft_tokens, row_quantum=16, rho=0.9
            )
            from ..draft_cut_ablation import AblationConfig, DraftCutAblationController
            self._ablation_cfg = AblationConfig.from_env()
            self._ablation = (
                DraftCutAblationController(self._ablation_cfg, self.gamma)
                if self._ablation_cfg.enabled
                else None
            )
        self._verify_epilogue = None
        if (
            self._verify_planner.is_compact_mode
            and self._decode_graph_allowed
            and is_cuda()
            and self._tree_decoder is None
        ):
            self._verify_epilogue = DsparkVerifyEpilogue(
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                device=self.device,
                tp_sync=self._tp_sync,
                commit_ctx=CommitInjectCtx(
                    draft_model=self.draft_model,
                    block_pos_offsets=self._block_pos_offsets,
                    resolve_pool=lambda: self.draft_model_runner.token_to_kv_pool,
                    resolve_req_to_token=lambda: (
                        self.model_runner.req_to_token_pool.req_to_token
                    ),
                ),
            )
            self.model_runner.capture_tail_hooks.append(
                self._verify_epilogue.capture_hook
            )

        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        if self._simulate_acc_len > 0 and (
            get_spec().speculative_dflash_verify_cut_online_calibration
            or get_spec().speculative_verify_cut_metrics
        ):
            raise ValueError(
                "Online calibration requires real acceptance labels; disable simulated acceptance"
            )
        if (
            self._simulate_acc_len > 0
            and self._simulate_acc_len != 1.0
            and not self._verify_planner.is_verify_all
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN>1.0 with DSpark requires a verify-all "
                "schedule (SGLANG_RAGGED_VERIFY_MODE=static, or =compact with the "
                "uninitialized/flat SPS table): a constant simulated correct_len>0 "
                "can exceed a trimmed request's verify budget (cap-accept, or "
                "compact with a profiled SPS table) and break the cutoff/cap "
                "accounting. SGLANG_SIMULATE_ACC_LEN=1.0 yields correct_len=0 "
                "(commit is the bonus token only), which stays within every verify "
                "budget and is safe in any mode. Got mode="
                f"{self._verify_planner.mode_value!r}, simulate_acc_len="
                f"{self._simulate_acc_len}."
            )

        self._verify_executor = TargetVerifyExecutor(
            target_worker=self.target_worker,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            kv_injector=self._kv_injector,
            tp_sync=self._tp_sync,
            verify_epilogue=self._verify_epilogue,
            simulate_acc_len=self._simulate_acc_len,
        )

        self._forced_budget_frac: Optional[float] = None
        self._need_mamba_verify_commit = False
        self._sps_records = (
            deque(maxlen=200_000) if envs.SGLANG_DSPARK_ENABLE_SPS_RECORD.get() else None
        )
        self._sps_prev_stamp: Optional[float] = None
        self._sps_forward_ct = 0

        if self._is_pd_prefill and not self._draft_is_moe:
            self.draft_model.prune_to_ctx_kv_injection()

    def _resolve_target_embed_tokens(self, target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    @property
    def carries_confidence(self) -> bool:
        return self._verify_planner.carries_confidence

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def __getattr__(self, name):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def _draft_context(self):
        if self._draft_dp_context_enabled:
            return draft_tp_context(get_parallel().attn_tp_group)
        return nullcontext()

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )

    def init_attention_backends(self):
        with self._draft_context():
            self._draft_worker.init_attention_backends()
        self._target_hidden_projection_enabled = _configure_target_hidden_projection(
            target_model=self.target_worker.model_runner.model,
            draft_model=self.draft_model,
            is_deepseek_v4_draft=self._draft_is_moe,
        )
        if self._target_hidden_projection_enabled and self.ps.tp_rank == 0:
            logger.info(
                "DSpark prefill target-hidden projection runs before "
                "sequence-parallel gather."
            )
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )

    def init_cuda_graphs(self):
        capture_decode_cuda_graph = self._decode_graph_allowed
        available_mem = self._tp_sync.available_memory_gb(
            SpecTpSyncSite.DSPARK_MEM,
            self.device,
            self.gpu_id,
            group=self._draft_graph_group,
        )
        if is_cuda_alike() and capture_decode_cuda_graph:
            if available_mem < 1.0:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DSpark draft cuda graph because only %.2f GB GPU "
                    "memory is available after target backend initialization.",
                    available_mem,
                )
        with self._draft_context():
            if capture_decode_cuda_graph:
                # Keep the draft model graph enabled when folded proposal is
                # disabled, but do not capture the proposal head as a tail
                # hook. The proposer will compute base logits and the Markov
                # block eagerly from the graph's hidden states instead. Apart
                # from being the intended precision fallback, skipping the
                # unused hook avoids paying for two proposal computations.
                if envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get():
                    self._draft_sampler = self._maybe_build_draft_sampler(
                        available_memory_gb=available_mem
                    )
                    if self._draft_sampler is not None:
                        self.draft_model_runner.capture_tail_hooks.append(
                            make_draft_sampler_capture_hook(self._draft_sampler)
                        )
                self._proposer.attach_draft_sampler(self._draft_sampler)
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )
            if self._tree_decoder is not None:
                self._tree_decoder.init_tree_graphs()
            if self._probe_enabled and capture_decode_cuda_graph and is_cuda():
                from ..dflash_probe_graph import DFlashProbeGraphs

                tiers = get_exec().graph.cuda_graph_config.decode.bs
                max_probe_rows = max(tiers) * self.gamma
                probe_caps = [bs * self.verify_num_draft_tokens for bs in tiers] + [
                    c for c in (384, 640, 1280) if c < max_probe_rows
                ]
                try:
                    self._probe_graphs = DFlashProbeGraphs(
                        self.draft_model, max(tiers), self.gamma,
                        probe_caps,
                        self.draft_model_runner.model_config.hidden_size,
                        self.draft_model_runner.dtype, self.device, tp_size=self.ps.tp_size,
                    )
                except torch.cuda.OutOfMemoryError:
                    # A rank-local fallback can desynchronize captured TP collectives.
                    if self.ps.tp_size > 1:
                        raise
                    logger.warning("Insufficient memory for DFlash vocabulary graphs; using eager draft probe")
                if self._probe_graphs is None:
                    torch.cuda.empty_cache()
                else:
                    logger.info("Captured %d native DFlash probe vocabulary graphs",
                                len(self._probe_graphs.capacities))

    def _maybe_build_draft_sampler(self, *, available_memory_gb: float):
        if self._probe_enabled:
            return None
        if self._tree_decoder is not None:
            # The tree consumes backbone logits, so skip the unused chain head.
            return None
        return maybe_build_draft_sampler(
            draft_model=self.draft_model,
            gamma=self.gamma,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            device=self.device,
            tp_rank=self.ps.tp_rank,
            tp_sync=self._tp_sync,
            available_memory_gb=available_memory_gb,
            confidence_fn=(
                self._verify_planner.compute_confidence_tensor
                if self._verify_planner.carries_confidence
                else None
            ),
            out=(
                self._verify_epilogue.draft_tokens_buf
                if self._verify_epilogue is not None
                else None
            ),
        )

    def clear_cache_pool(self):
        pass

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        self._forced_budget_frac = frac
        self._verify_planner.set_forced_budget_frac(frac)

    def dump_cut_metrics(self):
        if self._probe_counts is not None:
            out = dict(
                draft_cut_counts=dict(self._probe_counts),
                draft_cut_actions=self._probe_actions.copy(),
                decode_steps=self._probe_counts["steps"],
                draft_cut_plan="bounded",
                draft_cut="on",
                draft_cut_execution="graph" if self._probe_graphs is not None else "eager",
                includes_warmup=self._probe_includes_warmup,
            )
            if self._ablation is not None:
                out["ablation_stats"] = self._ablation.dump_stats()
            return out
        return self._verify_planner.dump_cut_metrics()

    def reset_cut_metrics(self):
        if self._probe_counts is not None:
            from ..dflash_draft_probe import empty_counts
            self._probe_counts = empty_counts()
            self._probe_actions = {}
            self._probe_includes_warmup = False
        if self._ablation is not None:
            self._ablation.reset_stats()
        planner = self._verify_planner
        metrics = (
            planner._dcut_planner.metrics
            if planner._dcut_planner is not None else planner._cut_metrics
        )
        if metrics is not None:
            metrics.reset()

    def dump_online_calibration(self):
        planner = self._verify_planner._dcut_planner
        calibrator = planner.calibrator if planner is not None else None
        if calibrator is None:
            return None
        return {
            "decode_steps": calibrator.steps, "refits": calibrator.refits,
            "slope": calibrator.slope.item(),
            "position_bias": calibrator.intercepts.tolist(),
        }

    def dump_info_records(self) -> Optional[dict]:
        if self._sps_records is None:
            return None
        return {
            "mode": self._verify_planner.mode_value,
            "gamma": self.gamma,
            "verify_num_draft_tokens": self.verify_num_draft_tokens,
            "simulate_acc_len": (
                self._simulate_acc_len if self._simulate_acc_len > 0 else None
            ),
            "components": ["core", "step_cpu_time"],
            "records": list(self._sps_records),
        }

    def clear_info_records(self) -> None:
        if self._sps_records is not None:
            self._sps_records.clear()
        self._sps_prev_stamp = None

    def validate_tree_profile_case(self, config) -> None:
        if self._tree_decoder is None:
            raise ValueError("tree profile controls require a native tree decoder")
        self._tree_decoder.validate_profile_case(config)

    def set_tree_profile_case(self, config) -> None:
        self.validate_tree_profile_case(config)
        self._tree_decoder.set_profile_case(config)

    def block_accept_estimate_log_suffix(self) -> Optional[str]:
        return None

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        pass

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            self._verify_planner.note_non_decode_step()
            return self._forward_prefill(batch, on_publish)

        return self._forward_decode(batch, on_publish, grammar_barrier)

    def _forward_prefill(
        self, batch: ScheduleBatch, on_publish
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            if get_parallel().enable_dp_attention:
                self.target_worker.forward_batch_generation(
                    batch, capture_hidden_mode=CaptureHiddenMode.FULL
                )
            return self._decode_idle_result(on_publish=on_publish)

        batch_output = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.FULL
        )
        # BCG replay skips model-side Python, so re-evaluate the same pure predicate.
        target_hidden_is_projected = (
            self._target_hidden_projection_enabled
            and self.target_worker.model_runner.model.should_project_dspark_target_hidden(
                forward_mode=batch.forward_mode,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        logits_output = batch_output.logits_output
        next_token_ids = batch_output.next_token_ids
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        if logits_output.hidden_states is None:
            raise RuntimeError(
                "DSpark requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )
        if batch.extend_lens is None or batch.prefix_lens is None:
            raise RuntimeError(
                "DSpark expected extend_lens / prefix_lens in extend mode, got None."
            )
        if batch.out_cache_loc is None:
            raise RuntimeError("DSpark prefill expected out_cache_loc, but got None.")

        # Must inject before prefill returns: the scheduler may update radix
        # afterward, invalidating out_cache_loc.
        device = next_token_ids.device
        pin_memory = is_pin_memory_available(device)
        ctx_lens = torch.tensor(
            batch.extend_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        draft_seq_lens = torch.tensor(
            batch.prefix_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        positions, _ = compute_position(
            self.model_runner.prefill_attention_backend_str,
            draft_seq_lens,
            ctx_lens,
            int(sum(batch.extend_lens)),
        )
        # unified_kv injects into the SWA ring keyed by (draft req slot, position);
        # thread the per-token state_slot + the req's final position so the
        # injector keeps only the last SWA window (older prefill tokens share a
        # ring slot and would race). Cheap; only consumed under unified_kv.
        state_slot = final_pos = None
        if is_unified_kv_triton():
            repeats = ctx_lens.to(torch.int64)
            state_slot = torch.repeat_interleave(
                batch.req_pool_indices.to(device=device, dtype=torch.int64), repeats
            )
            final_pos = torch.repeat_interleave(
                (draft_seq_lens + ctx_lens - 1).to(torch.int64), repeats
            )
        self._kv_injector.inject_target_hidden(
            target_hidden=logits_output.hidden_states,
            cache_loc=batch.out_cache_loc,
            positions=positions,
            state_slot=state_slot,
            final_pos=final_pos,
            target_hidden_is_projected=target_hidden_is_projected,
        )
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None

        batch_output.next_draft_input = make_next_draft_input(
            bonus_tokens=next_token_ids,
            new_seq_lens=new_seq_lens,
        )
        return batch_output

    def _idle_verify_ragged_layout(self, batch: ScheduleBatch):
        if batch.global_num_tokens is None or not self._verify_planner.is_compact_mode:
            return None
        global_bs = max(batch.global_num_tokens)
        if global_bs <= 0:
            return None
        return idle_ragged_layout(
            tier_num_reqs=global_bs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
        )

    def _dp_verify_tier_num_tokens(self, batch: ScheduleBatch) -> Optional[int]:
        if not (
            self._draft_is_moe
            and get_parallel().enable_dp_attention
            and batch.global_num_tokens is not None
            and self._verify_planner.is_compact_mode
        ):
            return None
        return dp_global_verify_tier_num_tokens(
            global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
        )

    def _decode_idle_result(
        self,
        *,
        on_publish,
    ) -> GenerationBatchResult:
        next_draft_input = make_next_draft_input(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(
        self, batch: ScheduleBatch, on_publish, grammar_barrier=None
    ) -> GenerationBatchResult:
        if self._tree_decoder is not None and not batch.forward_mode.is_idle():
            return self._tree_decoder.decode(batch, on_publish=on_publish)
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DSpark spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        if batch.forward_mode.is_idle():
            if get_parallel().enable_dp_attention:
                if self._draft_is_moe:
                    self._proposer.run_idle_participation(batch)
                self._verify_executor.run_idle_participation(
                    batch=batch, idle_layout=self._idle_verify_ragged_layout(batch)
                )
            return self._decode_idle_result(on_publish=on_publish)

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        target_model = self.target_worker.model_runner.model
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
        )

        sampling_info = batch.sampling_info
        if (
            sampling_info is not None
            and not sampling_info.is_all_greedy
            and not self._verify_planner.uses_dflash_dcut
            and self._verify_planner.schedules_verify_budget
        ):
            # Native head uses only previous-token embeddings; its global budget
            # is lagged even without overlap. Custom heads may use the current
            # sampled token, which cannot gate its own admission losslessly.
            if getattr(self.draft_model, "compute_confidence", None) is not None:
                raise ValueError(
                    "Sampling cut with a custom confidence hook requires an audited "
                    "causal feature; use greedy or disable cut for this checkpoint"
                )
        staged_dcut_budget = None
        dcut_projected_lens = None
        dcut_staging_confidence = None
        dcut_head_delta_ms = 0.0
        probe = None
        probe_slots = None
        if (
            self._probe_enabled
            and self._verify_planner._dcut_planner.forced_budget_frac is None
            and (sampling_info is None or sampling_info.is_all_greedy)
        ):
            from ..dflash_draft_probe import empty_counts
            from ..dflash_probe_graph import NativeSerialCostAdapter
            from ..draft_distribution_confidence import max_probability

            rids = [req.rid for req in batch.reqs]
            if getattr(batch, "req_pool_indices_cpu", None) is not None:
                probe_slots = [int(x) for x in batch.req_pool_indices_cpu[:bs].tolist()]
            else:
                probe_slots = [int(req.kv.req_pool_idx) for req in batch.reqs]
            if self._probe_acc is None:
                pool_size = int(self.model_runner.req_to_token_pool.req_to_token.shape[0])
                self._probe_acc = torch.zeros(pool_size, dtype=torch.float32, device=device)
                self._probe_rej = torch.zeros(pool_size, dtype=torch.float32, device=device)
            reset_slots = []
            for slot, rid in zip(probe_slots, rids):
                if self._probe_slot_rid.get(slot) != rid:
                    self._probe_slot_rid[slot] = rid
                    self._probe_slot_has_hist.discard(slot)
                    reset_slots.append(slot)
            if reset_slots:
                reset_t = torch.tensor(reset_slots, dtype=torch.long, device=device)
                self._probe_acc.index_fill_(0, reset_t, 0.0)
                self._probe_rej.index_fill_(0, reset_t, 0.0)
            if self._ablation is not None:
                self._ablation.prepare_slots(
                    int(self.model_runner.req_to_token_pool.req_to_token.shape[0]),
                    probe_slots,
                    rids,
                    device,
                )
            known_count = sum(1 for slot in probe_slots if slot in self._probe_slot_has_hist)
            idx_slots = batch.req_pool_indices[:bs].long()
            acc_cur = self._probe_acc.index_select(0, idx_slots)
            rej_cur = self._probe_rej.index_select(0, idx_slots)
            priors_gpu = (acc_cur + 1.0) / (acc_cur + rej_cur + 2.0)

            graphs = self._probe_graphs
            if graphs is not None and bs > graphs.max_bs:
                graphs = None

            def project(rows):
                logits, _ = self.draft_model.compute_base_logits(rows)
                return logits.argmax(-1), max_probability(logits, gamma=1)

            def probe(hidden):
                nonlocal dcut_projected_lens, dcut_head_delta_ms
                if graphs is None:
                    n = bs * self.gamma
                    tok_f, q_f = project(hidden.reshape(n, -1))
                    tokens = tok_f.view(bs, self.gamma)
                    measured = q_f.view(bs, self.gamma)
                    counts = empty_counts()
                    counts.update(
                        steps=1, available_rows=n, evaluated_rows=n,
                        projected_rows=n, dense_reference_rows=n,
                    )
                elif self._ablation is not None:
                    tokens, measured, counts, dcut_head_delta_ms = (
                        self._ablation.run_probe(
                            hidden=hidden,
                            graphs=graphs,
                            dcut_planner=self._verify_planner._dcut_planner,
                            model_runner=self.model_runner,
                            idx_slots=idx_slots,
                            tp_rank=self.ps.tp_rank,
                            tp_size=self.ps.tp_size,
                        )
                    )
                else:
                    plan, k_ref, is_probe, probe_reason = (
                        self._joint_budget_allocator.plan_native_step(
                            bs,
                            bs * self.gamma,
                            known_count,
                            has_head_ms=bool(graphs.head_ms),
                            supported_buckets=graphs.head_ms,
                        )
                    )
                    tokens, measured, counts = graphs.project_budget(
                        hidden, plan[0], plan[1], k_ref, priors_gpu
                    )
                    if counts["active_steps"] and graphs.head_ms:
                        dense_cap = graphs._capacity(bs * self.gamma)
                        dense_head = graphs.head_ms.get(dense_cap, 0.0)
                        actual_head = graphs.head_ms.get(plan[0], 0.0) + (
                            graphs.head_ms.get(plan[1], 0.0) if plan[1] > 0 else 0.0
                        )
                        dcut_head_delta_ms = actual_head - dense_head
                    if is_probe:
                        best_p, best_r, best_k = 0, 0, -1
                        if self.ps.tp_rank == 0:
                            adapter = NativeSerialCostAdapter(
                                self._verify_planner._dcut_planner,
                                graphs.head_ms,
                                self.model_runner,
                                self.gamma,
                            )
                            res = self._joint_budget_allocator.observe_dense_probe(
                                measured.detach().cpu(),
                                [self.gamma] * bs,
                                priors_gpu.detach().cpu().tolist(),
                                bs=bs,
                                context=0.0,
                                committed=1.0,
                                paired=False,
                                cost=adapter,
                                probe_reason=probe_reason,
                            )
                            if res is not None:
                                (best_p, best_r), best_k = res
                        if self.ps.tp_size > 1:
                            best_p, best_r, best_k = graphs.broadcast_budget_plan(
                                best_p, best_r, best_k
                            )
                            if self.ps.tp_rank != 0 and best_k >= 0:
                                self._joint_budget_allocator.set_bucket_plan(
                                    bs, False, (best_p, best_r), best_k
                                )
                if counts["active_steps"]:
                    known = measured >= 0
                    dcut_projected_lens = known.sum(dim=1)
                    measured = measured.clamp_min(0)
                return tokens, measured, counts
        with self._draft_context():
            proposal = self._proposer.propose(
                batch=batch,
                draft_input=draft_input,
                verify_window=verify_window,
                bs=bs,
                device=device,
                target_model=target_model,
                sampling_info=sampling_info,
                probe=probe,
            )
        if self._probe_counts is not None:
            counts = proposal.probe_counts
            if counts is None:
                n = bs * self.gamma
                graph = getattr(self.draft_model_runner, "decode_cuda_graph_runner", None)
                projected = getattr(graph, "bs", bs) * self.gamma if proposal.folded else n
                counts = dict(steps=1, available_rows=n, projected_rows=projected,
                              dense_reference_rows=projected, evaluated_rows=n)
            for key, value in counts.items():
                self._probe_counts[key] += value
        draft_block_ids = proposal.draft_block_ids
        draft_block = proposal.draft_block
        draft_tokens = draft_block.draft_tokens

        confidence = proposal.confidence
        if confidence is None:
            confidence = self._verify_planner.compute_confidence_tensor(
                draft_hidden=proposal.draft_hidden,
                anchor_tokens=draft_block_ids[:, 0],
                draft_tokens=draft_tokens,
                confidence_tap=proposal.confidence_tap,
                base_logits=draft_block.corrected_logits,
                temperatures=draft_block.temperatures,
                greedy_mask=draft_block.greedy_mask,
            )

        confidence = self._verify_planner.calibrate_confidence(confidence)

        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )

        global_num_reqs = (
            max(batch.global_num_tokens)
            if self._draft_is_moe
            and get_parallel().enable_dp_attention
            and batch.global_num_tokens is not None
            else None
        )
        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=verify_token_budget,
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            staged_dcut_budget=staged_dcut_budget,
            dcut_projected_lens=dcut_projected_lens,
            dcut_staging_confidence=dcut_staging_confidence,
            dcut_exact_budget=(probe is not None),
            dcut_head_delta_ms=dcut_head_delta_ms,
        )
        if self._ablation is not None and probe is not None:
            self._ablation.observe_layout(
                layout=layout,
                confidence=confidence,
                bs=bs,
                projected_lens=dcut_projected_lens,
            )
        if self._probe_counts is not None:
            k = layout.total_verify_tokens - bs
            p = counts["evaluated_rows"] - counts["repair_rows"] if counts.get("active_steps") else 0
            action = f"{bs}:{k}:{p}"
            self._probe_actions[action] = self._probe_actions.get(action, 0) + 1
        if probe is not None and self._verify_epilogue is not None:
            self._verify_epilogue.draft_tokens_buf[:draft_tokens.numel()].copy_(draft_tokens.flatten())
        run_compact = self._verify_planner.should_run_compact(layout=layout)

        verify_ids_2d = torch.cat(
            [draft_block_ids[:, :1], draft_tokens], dim=1
        ).contiguous()

        # Must stay ahead of the target verify launch below.
        grammar_tree = (
            GrammarTree.from_linear_chain(verify_ids_2d) if batch.has_grammar else None
        )

        # A live grammar forces the eager path: the folded epilogue accepts inside
        # the cuda graph off its own buffers, where the mask below never lands.
        fold_eligible = (
            self._verify_executor.verify_epilogue is not None
            and (proposal.folded or probe is not None)
            # The epilogue's in-graph accept is greedy (accept_greedy_triton);
            # sampling batches must take the eager accept path even when the
            # draft proposal itself folded.
            and (sampling_info is None or sampling_info.is_all_greedy)
            and verify_logits_adjustments_are_noop(sampling_info)
            and self._simulate_acc_len <= 0
            and not batch.has_grammar
        )
        prepare_mamba_track_for_verify(batch)
        if True:
            if run_compact:
                target_verify, hidden_strided = self._verify_executor.run_compact(
                    batch=batch,
                    layout=layout,
                    draft_block_ids=draft_block_ids,
                    draft_tokens=draft_tokens,
                    bs=bs,
                    device=device,
                    sampling_info=sampling_info,
                    inject_gate=fold_eligible,
                )
            else:
                target_verify = self._verify_executor.run_non_compact(
                    batch=batch,
                    draft_input=draft_input,
                    verify_ids_2d=verify_ids_2d,
                    verify_window=verify_window,
                    sampling_info=sampling_info,
                )
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        if batch.has_grammar:
            # run_compact scatters its rows back to (bs * chain_len), so the mask
            # lines up with the logits on both verify paths.
            grammar_mask = build_grammar_vocab_mask(
                reqs=batch.reqs,
                tree=grammar_tree,
                sampling_info=sampling_info,
                device=logits_output.next_token_logits.device,
                barrier=grammar_barrier,
            )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        epilogue = self._verify_executor.verify_epilogue
        folded_accept = fold_eligible and run_compact and can_run_cuda_graph
        accept = self._verify_executor.accept_and_finalize(
            folded_accept=folded_accept,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            layout=layout,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
        )
        self._verify_planner.observe_acceptance(accept.correct_len, layout)
        if probe is not None and self._joint_budget_allocator is not None and probe_slots is not None:
            if layout is not None:
                k_d = (layout.verify_lens[:bs].to(torch.float32) - 1.0).clamp_min(0.0)
            else:
                k_d = torch.full((bs,), float(self.gamma), dtype=torch.float32, device=device)
            a_d = torch.minimum(
                accept.correct_len[:bs].to(torch.float32).clamp_min(0.0), k_d
            )
            valid = k_d > 0
            censored = a_d >= k_d
            idx_slots = batch.req_pool_indices[:bs].long()
            rho = self._joint_budget_allocator.rho
            cur_a = self._probe_acc.index_select(0, idx_slots)
            cur_r = self._probe_rej.index_select(0, idx_slots)
            self._probe_acc.index_copy_(0, idx_slots, torch.where(valid, rho * cur_a + a_d, cur_a))
            self._probe_rej.index_copy_(0, idx_slots, torch.where(valid, rho * cur_r + (~censored).float(), cur_r))
            for slot in probe_slots:
                self._probe_slot_has_hist.add(slot)
            if self._ablation is not None:
                self._ablation.observe_acceptance(idx_slots, k_d, a_d)
        if batch.return_logprob:
            compute_spec_logprobs(
                batch,
                logits_output,
                accept.out_tokens.reshape(-1),
                chain_stride=self.verify_num_draft_tokens,
            )

        if on_publish is not None:
            if confidence is not None and not self._verify_planner.uses_dflash_dcut:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            commit_lens=accept.commit_lens,
        )

        folded_commit = folded_accept and epilogue.folds_commit
        if not folded_commit:
            self._verify_executor.commit_hidden(
                batch=batch,
                layout=layout,
                hidden_strided=hidden_strided,
                verify_window=verify_window,
                logits_output=logits_output,
                commit_lens=accept.commit_lens,
                bs=bs,
                run_compact=run_compact,
            )
        logits_output.hidden_states = None

        if self._sps_records is not None:
            now = time.perf_counter()
            step_cpu_ms = (
                (now - self._sps_prev_stamp) * 1000.0
                if self._sps_prev_stamp is not None
                else None
            )
            self._sps_prev_stamp = now
            self._sps_forward_ct += 1
            num_verify_tokens = (
                int(layout.verify_lens[:bs].sum().item())
                if layout is not None
                else int(bs * verify_window)
            )
            self._sps_records.append(
                {
                    "forward_ct": self._sps_forward_ct,
                    "num_running_reqs": int(bs),
                    "num_verify_tokens": num_verify_tokens,
                    "step_cpu_ms": step_cpu_ms,
                }
            )

        next_draft_input = make_next_draft_input(
            bonus_tokens=accept.bonus,
            new_seq_lens=accept.new_seq_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=accept.commit_lens + accept.cap_trim_lens,
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
            dcut_verify_lens=(
                layout.verify_lens
                if self._verify_planner.uses_dflash_dcut and layout is not None
                else None
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
        )

    def _commit_target_mamba_states_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit the last accepted verify step's KDA/mamba state (chain
        layout: step index = commit_lens - 1) into the persistent caches."""
        if not self._need_mamba_verify_commit:
            return
        # Chain layout only: step index = commit_lens - 1. A tree (topk > 1)
        # layout would need the accept-index mapping the shared spec_utils
        # commit helper does.
        assert get_spec().speculative_eagle_topk in (None, 1)
        attn_backend = self.target_worker.model_runner.attn_backend

        last_correct_step_indices = commit_lens.to(torch.int64) - 1
        mamba_steps_to_track = None

        if batch.mamba_track_indices is not None:
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != seq_lens_post_verify // mamba_track_interval
            )
            tracking_point = (
                seq_lens_post_verify // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            can_track_mask = to_track_mask & (
                to_track_ith < commit_lens.to(to_track_ith.dtype)
            )
            mamba_steps_to_track = torch.where(
                can_track_mask,
                to_track_ith.to(torch.int64),
                torch.full_like(to_track_ith, -1, dtype=torch.int64),
            )

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
        )

    def get_confidence_budget_prepare(self):
        return self._verify_planner.confidence_budget_prepare()
