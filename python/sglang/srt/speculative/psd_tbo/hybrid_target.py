"""Native GDN request state for the two-lane text target executor."""

import json
from array import array

import torch

from ..block_proposer.protocol import draft_capabilities


def hybrid_target_options(checkpoint, args, *, optimized=True):
    """Select the ReplaySSM-backed packed verify path for Qwen3.5 text input."""
    config = json.loads((checkpoint / "config.json").read_text())
    model_type = config.get("model_type")
    if model_type in {"qwen3", "qwen3_moe", "llama", "gemma4", "gemma4_text", "gpt_oss"}:
        return {}
    if model_type in {"muse_glimmer", "muse_glimmer_text"}:
        return dict(language_model_only=True) if "vision_config" in config else {}
    if model_type not in {"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text", "qwen3_next"}:
        raise ValueError(f"unsupported PSD target model_type: {model_type!r}")
    if (
        not optimized
        or getattr(args, "execution_mode", "psd_tbo") != "psd_tbo"
        or getattr(args, "tree_budget", 0)
        or getattr(args, "target_kv_offload_fraction", 0)
        or draft_capabilities(args).is_ar_draft
    ):
        raise ValueError("Qwen3.5 PSD requires optimized chain TBO with resident target state")
    return dict(
        language_only="vision_config" in config,
        enable_linear_replayssm_spec=True,
        linear_replayssm_cache_len=max(16, 1 << (args.block_size - 1).bit_length()),
        linear_attn_backend="triton",
        linear_attn_verify_backend="triton",
        mamba_radix_cache_strategy="no_buffer",
    )


class HybridTargetState:
    """Bind a persistent SSM slot to each scheduler-owned PSD request row."""

    def __init__(self, runner, request_count):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.runner = runner
        self.pool = runner.req_to_token_pool
        if not isinstance(self.pool, HybridReqToTokenPool):
            raise RuntimeError("Qwen3.5 PSD did not create the native hybrid KV pool")
        self.mamba = self.pool.mamba_pool
        if self.mamba.replayssm_spec_write_pos is None:
            raise RuntimeError("Qwen3.5 PSD requires a GDN ReplaySSM verification ring")
        self.backend = runner.attn_backend
        if not self.backend.supports_ragged_verify_graph:
            raise RuntimeError("Qwen3.5 PSD requires packed GDN ReplaySSM verify support")

        # PSD owns admission and uses immutable row handles. Reserve them through
        # the native request allocator to install both KV and SSM slot mappings.
        requests = [
            Req(f"psd-target-slot-{i}", "", array("q"), SamplingParams())
            for i in range(request_count)
        ]
        self.rows = self.pool.alloc(requests)
        if self.rows is None:
            raise RuntimeError("unable to allocate hybrid PSD request rows")
        self.slot_indices = torch.stack([req.kv.mamba_pool_idx for req in requests])
        self.verify_rows = None

    def prepare_batch(self, batch, ids, starts, *, prefill):
        if self.runner.model_config.model_is_mrope:
            # Text has the same position on each rotary axis, including padding.
            batch.mrope_positions = batch.positions.unsqueeze(0).repeat(3, 1)
        if not prefill:
            if self.verify_rows is not None:
                raise RuntimeError("GDN target verify state was not committed")
            self.verify_rows = batch.req_pool_indices
            return

        fresh = [request for request, start in zip(ids, starts) if start == 0]
        if not fresh:
            return
        request_rows = [self.rows[request] for request in fresh]
        self.mamba.replayssm_spec_write_pos[request_rows] = 0
        self.mamba.replayssm_cache_base[request_rows] = 0
        self.mamba.replayssm_is_flush[request_rows] = 0
        slots = self.slot_indices[fresh]
        if self.mamba.replayssm_write_pos is not None:
            physical_slots = self.pool.translate_mamba_indices(slots)
            self.mamba.replayssm_write_pos[physical_slots] = 0
        # ModelRunner clears checkpoint and convolution slots on the same stream
        # as prefill, before the hybrid kernels observe the reused request row.
        batch.mamba_clear_indices = slots

    def commit(self, commit_lens):
        rows = self.verify_rows
        if rows is None or rows.shape != commit_lens.shape:
            raise RuntimeError("GDN target commit does not match the verified requests")
        self.backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=commit_lens - 1,
            mamba_track_indices=None,
            mamba_steps_to_track=None,
            model=self.runner.model,
            req_pool_indices=rows,
        )
        self.verify_rows = None
