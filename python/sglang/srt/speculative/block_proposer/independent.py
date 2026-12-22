"""DFlash v1 independent per-slot block drafter implementing BlockDraftProposer."""

from __future__ import annotations

from typing import Any, Optional

import torch

from ..block_cut.frontier import project_bounded_draft_cut
from .protocol import BlockDraftProposal, DraftCapabilities, capabilities_for


class IndependentBlockProposer:
    """Projects DFlash v1 hidden states independently per draft slot."""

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
        return BlockDraftProposal(tokens=proposed, confidence=scores, candidate_limits=limits)

    def propose_bounded(
        self,
        hidden: torch.Tensor,
        *,
        anchor_token_ids: torch.Tensor,
        limits: torch.Tensor,
        priors: torch.Tensor,
        budget: int,
        pilot: int,
        repair: int,
        sampling: Optional[list[Any]] = None,
    ) -> BlockDraftProposal:
        del anchor_token_ids, sampling
        proposed, scores, lengths, repairs = project_bounded_draft_cut(
            hidden, self.bounded_head.project, limits, priors, budget, pilot, repair
        )
        layout = torch.stack((lengths, repairs), dim=1).cpu().tolist()
        cand_limits = [int(row[0]) for row in layout]
        repair_exec = sum(int(row[1]) for row in layout)
        return BlockDraftProposal(
            tokens=proposed,
            confidence=scores,
            candidate_limits=cand_limits,
            pilot_rows=pilot,
            repair_rows_budget=int(repair),
            repair_rows_executed=repair_exec,
        )
