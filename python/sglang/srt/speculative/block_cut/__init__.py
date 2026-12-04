"""Shared verify-cut, draft-cut frontier, and acceptance calibration primitives."""

from .calibration import HostOnlineAcceptanceCalibrator, OnlineAcceptanceCalibrator
from .frontier import (
    DRAFT_CUT_ROW_QUANTUM,
    active_frontier_repair_mask,
    active_frontier_swap_stats,
    boundary_probe_mask,
    boundary_probe_rows,
    empty_counts,
    impute_tail_confidence,
    lookup_head_ms,
    project_bounded_boundaries,
    project_bounded_draft_cut,
    select_repair_budget,
    select_tbo_repair_budget,
)
from .verify_budget import (
    axis_interpolate,
    best_period_budget,
    chain_keep,
    earliest_tie,
    interpolate,
    rank_chain,
    ranked_gains,
)

__all__ = [
    "DRAFT_CUT_ROW_QUANTUM",
    "HostOnlineAcceptanceCalibrator",
    "OnlineAcceptanceCalibrator",
    "active_frontier_repair_mask",
    "active_frontier_swap_stats",
    "axis_interpolate",
    "best_period_budget",
    "boundary_probe_mask",
    "boundary_probe_rows",
    "chain_keep",
    "earliest_tie",
    "empty_counts",
    "impute_tail_confidence",
    "interpolate",
    "lookup_head_ms",
    "project_bounded_boundaries",
    "project_bounded_draft_cut",
    "rank_chain",
    "ranked_gains",
    "select_repair_budget",
    "select_tbo_repair_budget",
]
