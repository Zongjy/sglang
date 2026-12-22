"""Block-draft proposer abstractions (DFlash v1 independent + DFlash2 selector)."""

from .independent import IndependentBlockProposer
from .protocol import (
    BlockDraftProposal,
    BlockDraftProposer,
    DraftCapabilities,
    capabilities_for,
    draft_capabilities,
)
from .selector import (
    BoundedTopKHead,
    SelectorBlockProposer,
    calibrated_selector_confidence,
    pre_sample_selector_confidence,
    compute_topk_and_lse,
    ragged_prefix_selector_walk,
)

__all__ = [
    "BlockDraftProposal",
    "BlockDraftProposer",
    "BoundedTopKHead",
    "DraftCapabilities",
    "IndependentBlockProposer",
    "SelectorBlockProposer",
    "calibrated_selector_confidence",
    "pre_sample_selector_confidence",
    "capabilities_for",
    "compute_topk_and_lse",
    "draft_capabilities",
    "ragged_prefix_selector_walk",
]
