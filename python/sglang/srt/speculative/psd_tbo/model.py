"""Backward-compatible re-exports for split PSD TBO target and draft executors."""

from .draft_executor import (
    DeepSpecDraftHead,
    RemoteDraftExecutor,
    RemoteDSparkDraftExecutor,
    RemoteLMHead,
)
from .executor_base import (
    NativeExecutor,
    TargetFeatureProjector,
    _fc_dims,
    draft_algorithm,
    draft_tensors,
    greedy_commit,
    load_checkpoint_tensor,
    remote_spec_kwargs,
    resolve_checkpoint,
)
from .target_executor import TargetExecutor, sparse_topk_rejection_accept

__all__ = [
    "DeepSpecDraftHead",
    "NativeExecutor",
    "RemoteDSparkDraftExecutor",
    "RemoteDraftExecutor",
    "RemoteLMHead",
    "TargetExecutor",
    "sparse_topk_rejection_accept",
    "TargetFeatureProjector",
    "_fc_dims",
    "draft_algorithm",
    "draft_tensors",
    "greedy_commit",
    "load_checkpoint_tensor",
    "remote_spec_kwargs",
    "resolve_checkpoint",
]
