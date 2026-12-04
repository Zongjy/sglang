"""DFlash v1 independent per-slot block drafter implementing BlockDraftProposer."""

from __future__ import annotations

from typing import Any, Optional

import torch

from ..block_cut.frontier import (
    lookup_head_ms,
    project_bounded_draft_cut,
    select_tbo_repair_budget,
)
from .protocol import BlockDraftProposal, DraftCapabilities, capabilities_for


class IndependentBlockProposer:
    """Projects DFlash v1 hidden states independently per draft slot.

    Wraps a dense DraftHead (captured or eager) and an optional BoundedDraftHead
    for two-stage prefix pruning with same-step cost-optimal repair selection.
    """

    def __init__(
        self,
        *,
        draft_head: Any,
        bounded_head: Any = None,
        window: int = 16,
        capabilities: Optional[DraftCapabilities] = None,
    ) -> None:
        self.draft_head = draft_head
        self.bounded_head = bounded_head
        self.window = int(window)
        self.capabilities = capabilities or capabilities_for("dflash")

    @property
    def head_ms(self) -> Optional[dict[int, float]]:
        return getattr(self.bounded_head, "head_ms", None)

    def supports_bounded(self, pilot: int, repair: int) -> bool:
        if self.bounded_head is None:
            return False
        return bool(self.bounded_head.supports(pilot, repair))

    def propose_dense(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        probe_limits: Optional[list[int]] = None,
        sampling: Optional[list[Any]] = None,
        captured: bool = False,
    ) -> BlockDraftProposal:
        del anchor_token_ids, sampling
        batch = hidden.shape[0] // self.window if hidden.ndim == 2 else hidden.shape[0]
        depth = self.window - 1
        if captured:
            proposed = self.draft_head.proposed[:batch]
            scores = self.draft_head.confidence[:batch]
        else:
            flat_hidden = hidden if hidden.ndim == 2 else hidden.reshape(-1, hidden.shape[-1])
            proposed, scores = self.draft_head.compute(flat_hidden)
        limits = list(probe_limits) if probe_limits is not None else [depth] * batch
        return BlockDraftProposal(
            tokens=proposed,
            confidence=scores,
            candidate_limits=limits,
        )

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
    ) -> BlockDraftProposal:
        del anchor_token_ids, sampling
        batch, depth, _ = hidden.shape
        total_legal = int(limits.sum().item())
        cached_swap: dict[str, Any] = {}
        repair_selector = None

        if isinstance(repair_ctx, dict) and self.head_ms:
            head_ms_map = self.head_ms
            buckets = getattr(self.bounded_head, "buckets", None)
            max_dense = min(int(repair_ctx.get("dense_rows", total_legal)), total_legal)
            quantum = int(repair_ctx.get("quantum", 32))

            def _select_same_step(base_gain_t, demand_t, sampled_t):
                swap_vec = torch.cat(
                    (base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t)
                )
                swap_host = swap_vec.cpu().tolist()
                cached_swap["host"] = swap_host
                chosen = select_tbo_repair_budget(
                    swap_host[0],
                    int(round(swap_host[1])),
                    swap_host[2:],
                    pilot_rows=pilot,
                    dense_rows=max_dense,
                    stage1_ms=float(repair_ctx.get("stage1_ms", 0.0)),
                    head_ms_fn=lambda r: lookup_head_ms(head_ms_map, r),
                    peer_verify_ms=float(repair_ctx.get("peer_verify_ms", 0.0)),
                    aux_ms=float(repair_ctx.get("aux_ms", 0.0)),
                    quantum=quantum,
                    supported_buckets=buckets,
                )
                if pilot + chosen > total_legal:
                    chosen = 0
                cached_swap["repair"] = chosen
                return chosen

            repair_selector = _select_same_step

        proposed, scores, lengths, repairs, swap_stats = project_bounded_draft_cut(
            hidden,
            self.bounded_head.project,
            limits,
            history,
            budget,
            pilot,
            repair,
            return_swap_stats=True,
            repair_selector=repair_selector,
        )
        actual_repair = int(cached_swap.get("repair", repair))
        base_gain_t, demand_t, sampled_t = swap_stats
        if "host" in cached_swap:
            swap_host = cached_swap["host"]
        else:
            swap_vec = torch.cat(
                (base_gain_t.reshape(1), demand_t.float().reshape(1), sampled_t)
            )
            swap_host = swap_vec.cpu().tolist()

        layout = torch.stack((lengths, repairs), dim=1).cpu().tolist()
        cand_limits = [int(row[0]) for row in layout]
        repair_exec = sum(int(row[1]) for row in layout)
        return BlockDraftProposal(
            tokens=proposed,
            confidence=scores,
            candidate_limits=cand_limits,
            pilot_rows=pilot,
            repair_rows_budget=actual_repair,
            repair_rows_executed=repair_exec,
            swap_host=swap_host,
        )
