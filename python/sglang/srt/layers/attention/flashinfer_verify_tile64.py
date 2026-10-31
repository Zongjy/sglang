"""FA2 tile-64 planning for the remote PSD target's short verification queries.

Only the planner is specialized. FlashInfer's existing paged kernel consumes the
result, including the recomputed split-KV, padding, and workspace offsets.
"""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper


@cache
def _planner():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec

    return gen_jit_spec(
        "sglang_psd_verify_tile64_plan_v1",
        [Path(__file__).with_suffix(".cu")],
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    ).build_and_load()


class VerifyTile64Wrapper(BatchPrefillWithPagedKVCacheWrapper):
    # Upstream plan() assigns _cached_module before calling its planner. Keeping
    # this replacement local to the wrapper avoids patching FlashInfer globals
    # or running the original planner a second time. Do not use _jit_module:
    # that also changes the run() argument ABI for custom attention variants.
    @property
    def _cached_module(self):
        return self._verify_cached_module

    @_cached_module.setter
    def _cached_module(self, module):
        if module is None:
            self._verify_cached_module = None
            return
        planner = _planner()
        self._verify_cached_module = SimpleNamespace(
            **{
                **vars(module),
                "plan": planner.plan,
                "workspace_size": planner.workspace_size,
            }
        )


def enable_verify_tile64(backend):
    """Install before graph capture; ordinary prefill and decode stay separate."""
    if getattr(backend, "verify_wrapper_cls", None) is VerifyTile64Wrapper:
        return
    if (
        getattr(backend, "prefill_backend", None) != "fa2"
        or backend.indices_updater_prefill.head_dim != 128
        or backend.indices_updater_prefill.q_data_type
        not in (torch.float16, torch.bfloat16)
        or backend.flashinfer_kv_cache_dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError(
            "PSD tile64 requires FlashInfer FA2, head_dim=128, FP16/BF16 Q/KV"
        )
    backend.verify_wrapper_cls = VerifyTile64Wrapper
    backend.prefill_wrappers_verify = [
        VerifyTile64Wrapper(backend.workspace_buffer, "NHD", backend="fa2")
        for _ in backend.prefill_wrappers_verify
    ]
    # Build outside capture, shared across the wrappers and TP processes via
    # FlashInfer's cache/lock. No installed FlashInfer source is modified.
    _planner()
