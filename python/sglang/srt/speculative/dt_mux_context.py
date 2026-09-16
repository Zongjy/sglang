"""Green-context stream for Stage-1 draft/target SM-isolation measurements.

``SGLANG_SPEC_GREENCTX_SMS=N`` carves a green context that owns N SMs and
installs its stream as the process-wide CUDA-graph capture stream. The
scheduler then uses the same stream as ``schedule_stream``, so capture and
replay both run under the restricted SM set.

This is measurement-only: both draft and verify run on the *same* restricted
stream (no ping-pong overlap). The leftover SM partition is kept alive so the
CUDA green-context object is not destroyed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.multiplex.pdmux_context import get_arch_constraints
from sglang.srt.runtime_context import set_stream

logger = logging.getLogger(__name__)

_CAPTURE_STREAM_NAME = "cuda_graph_capture"

_state: Optional["SpecGreenctxState"] = None


@dataclass(frozen=True)
class SpecGreenctxState:
    stream: Any
    sibling_stream: Any
    sm_count: int
    leftover_sm: int
    gpu_id: int


def get_spec_greenctx_state() -> Optional[SpecGreenctxState]:
    return _state


def get_spec_greenctx_stream() -> Optional[Any]:
    return None if _state is None else _state.stream


def _align_sm_split(requested: int, total: int, compute_capability) -> tuple[int, int]:
    min_per_part, multiple = get_arch_constraints(compute_capability)
    if requested >= total:
        raise ValueError(
            f"SGLANG_SPEC_GREENCTX_SMS={requested} uses the full device "
            f"({total} SMs); leave the env unset instead"
        )
    sm = max(min_per_part, requested - (requested % multiple))
    leftover = total - sm
    if leftover < min_per_part:
        leftover = min_per_part
        sm = total - leftover
        sm = sm - (sm % multiple)
        leftover = total - sm
    if sm < min_per_part or leftover < min_per_part:
        raise ValueError(
            f"cannot split {total} SMs into a greenctx of ~{requested} "
            f"(arch min_per_part={min_per_part}, multiple={multiple})"
        )
    return sm, leftover


def maybe_init_spec_greenctx_sms(*, gpu_id: int) -> Optional[Any]:
    """Create the restricted-SM stream and install it as the graph-capture stream.

    Returns the stream, or None when the env is unset/zero.
    """
    global _state
    sm_requested = int(envs.SGLANG_SPEC_GREENCTX_SMS.get() or 0)
    if sm_requested <= 0:
        _state = None
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("SGLANG_SPEC_GREENCTX_SMS requires CUDA")

    from sgl_kernel import create_greenctx_stream_by_value, get_sm_available

    total = int(get_sm_available(gpu_id))
    sm_count, leftover = _align_sm_split(
        sm_requested, total, torch.cuda.get_device_capability(gpu_id)
    )
    if sm_count != sm_requested:
        logger.warning(
            "aligned SGLANG_SPEC_GREENCTX_SMS %s -> %s (leftover %s / total %s)",
            sm_requested,
            sm_count,
            leftover,
            total,
        )

    stream, sibling = create_greenctx_stream_by_value(sm_count, leftover, gpu_id)
    _state = SpecGreenctxState(
        stream=stream,
        sibling_stream=sibling,
        sm_count=sm_count,
        leftover_sm=leftover,
        gpu_id=gpu_id,
    )
    set_stream(_CAPTURE_STREAM_NAME, stream)
    logger.info(
        "spec greenctx: gpu=%s sm=%s leftover=%s total=%s (capture+replay on this stream)",
        gpu_id,
        sm_count,
        leftover,
        total,
    )
    return stream
