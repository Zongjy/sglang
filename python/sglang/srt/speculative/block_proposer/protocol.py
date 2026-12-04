"""Capability descriptors and unified block-draft proposer protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol

import torch


@dataclass(frozen=True)
class DraftCapabilities:
    """Declarative capability flags replacing hardcoded draft_algorithm checks."""

    algorithm: str
    is_block_draft: bool = True
    uses_target_features: bool = True
    supports_target_fc_projection: bool = False
    supports_verify_cut: bool = False
    supports_draft_cut: bool = False
    supports_async_overlap: bool = False
    supports_tail_merge: bool = False
    supports_selector_walk: bool = False
    supports_sparse_rejection: bool = False
    supports_tree_draft: bool = False
    supports_sbo_spectre: bool = False
    uses_dspark_confidence_head: bool = False

    @property
    def is_ar_draft(self) -> bool:
        return not self.is_block_draft

    @property
    def is_dflash_family(self) -> bool:
        return self.algorithm in ("dflash", "dflash2")


def capabilities_for(algorithm: str, *, has_selector: bool = False) -> DraftCapabilities:
    """Resolve DraftCapabilities from algorithm name and optional model inspection."""
    algo = str(algorithm or "dflash").lower()
    if algo == "dflash2" or (algo == "dflash" and has_selector):
        return DraftCapabilities(
            algorithm="dflash2" if has_selector or algo == "dflash2" else algo,
            is_block_draft=True,
            uses_target_features=True,
            supports_target_fc_projection=True,
            supports_verify_cut=True,
            supports_draft_cut=True,
            supports_async_overlap=True,
            supports_tail_merge=True,
            supports_selector_walk=True,
            supports_sparse_rejection=True,
            supports_tree_draft=False,
            supports_sbo_spectre=False,
            uses_dspark_confidence_head=False,
        )
    if algo == "dflash":
        return DraftCapabilities(
            algorithm="dflash",
            is_block_draft=True,
            uses_target_features=True,
            supports_target_fc_projection=True,
            supports_verify_cut=True,
            supports_draft_cut=True,
            supports_async_overlap=True,
            supports_tail_merge=True,
            supports_selector_walk=False,
            supports_sparse_rejection=False,
            supports_tree_draft=True,
            supports_sbo_spectre=True,
            uses_dspark_confidence_head=False,
        )
    if algo == "dspark":
        return DraftCapabilities(
            algorithm="dspark",
            is_block_draft=True,
            uses_target_features=True,
            supports_target_fc_projection=False,
            supports_verify_cut=True,
            supports_draft_cut=False,
            supports_async_overlap=False,
            supports_tail_merge=False,
            supports_selector_walk=False,
            supports_sparse_rejection=False,
            supports_tree_draft=True,
            supports_sbo_spectre=False,
            uses_dspark_confidence_head=True,
        )
    if algo == "eagle3":
        return DraftCapabilities(
            algorithm="eagle3",
            is_block_draft=False,
            uses_target_features=True,
            supports_target_fc_projection=False,
            supports_verify_cut=False,
            supports_draft_cut=False,
            supports_async_overlap=False,
            supports_tail_merge=False,
            supports_selector_walk=False,
            supports_sparse_rejection=False,
            supports_tree_draft=False,
            supports_sbo_spectre=True,
            uses_dspark_confidence_head=False,
        )
    if algo == "standalone":
        return DraftCapabilities(
            algorithm="standalone",
            is_block_draft=False,
            uses_target_features=False,
            supports_target_fc_projection=False,
            supports_verify_cut=False,
            supports_draft_cut=False,
            supports_async_overlap=False,
            supports_tail_merge=False,
            supports_selector_walk=False,
            supports_sparse_rejection=False,
            supports_tree_draft=False,
            supports_sbo_spectre=True,
            uses_dspark_confidence_head=False,
        )
    raise ValueError(f"Unsupported draft algorithm: {algorithm!r}")


def draft_capabilities(owner_or_args: Any, *, model: Any = None) -> DraftCapabilities:
    """Resolve DraftCapabilities from an executor/args object and optional draft model."""
    args = getattr(owner_or_args, "args", owner_or_args)
    algo = getattr(args, "draft_algorithm", "dflash")
    m = model if model is not None else getattr(owner_or_args, "model", None)
    has_selector = getattr(m, "candidate_selector", None) is not None
    return capabilities_for(algo, has_selector=has_selector)


@dataclass
class BlockDraftProposal:
    """Structured output returned by any BlockDraftProposer implementation."""

    tokens: torch.Tensor  # [B, depth] proposed draft token IDs (excluding anchor)
    confidence: torch.Tensor  # [B, depth] per-slot acceptance confidence in [0, 1]
    candidate_limits: list[int]  # per-request number of projected draft slots
    candidate_ids: Optional[torch.Tensor] = None  # [B, depth, K] for selector/sparse rejection
    q_rows: Optional[torch.Tensor] = None  # [B, depth, K] sparse proposal distribution
    pilot_rows: int = 0
    repair_rows_budget: int = 0
    repair_rows_executed: int = 0
    swap_host: Optional[list[float]] = None


class BlockDraftProposer(Protocol):
    """Protocol implemented by independent (DFlash v1) and selector (DFlash2) proposers."""

    capabilities: DraftCapabilities

    def supports_bounded(self, pilot: int, repair: int) -> bool: ...

    @property
    def head_ms(self) -> Optional[dict[int, float]]: ...

    def propose_dense(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        probe_limits: Optional[list[int]] = None,
        sampling: Optional[list[Any]] = None,
        captured: bool = False,
    ) -> BlockDraftProposal: ...

    def propose_bounded(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        limits: torch.Tensor,
        history: torch.Tensor,
        budget: int,
        pilot: int,
        repair: int,
        repair_ctx: Optional[dict[str, Any]] = None,
        sampling: Optional[list[Any]] = None,
    ) -> BlockDraftProposal: ...
