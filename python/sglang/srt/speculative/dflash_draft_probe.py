"""Backward-compatible re-exports from speculative.block_cut.frontier."""

from .block_cut.frontier import (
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

__all__ = [
    "DRAFT_CUT_ROW_QUANTUM",
    "active_frontier_repair_mask",
    "active_frontier_swap_stats",
    "boundary_probe_mask",
    "boundary_probe_rows",
    "empty_counts",
    "impute_tail_confidence",
    "lookup_head_ms",
    "project_bounded_boundaries",
    "project_bounded_draft_cut",
    "select_repair_budget",
    "select_tbo_repair_budget",
]
