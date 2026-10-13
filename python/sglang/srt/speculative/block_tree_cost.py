"""CPU-only cost tables for block draft trees; chain SPS tables are incompatible."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "block_tree_cost_v1"
SHARED_FORMAT = "block_tree_cost_v2"
REQUIRED_METADATA = (
    "model",
    "draft_model",
    "gamma",
    "target_tp",
    "executor",
    "tree_budget",
    "branch_cap",
    "policy",
    "calibration_a",
    "calibration_b",
    "backend",
)


@dataclass(frozen=True)
class TreeCostTable:
    metadata: dict
    rows: tuple[dict, ...]
    proposal_budget: int | None = None
    shared_verify: bool = False
    _index: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        index = {}
        for row in self.rows:
            key = (
                0
                if self.shared_verify and row["stage"] == "verify"
                else row.get("proposal_budget", self.metadata["tree_budget"]),
                row["stage"],
            )
            contexts = index.setdefault(key, {}).setdefault(row["batch_size"], {})
            contexts.setdefault(row["context"], []).append(row)
        for batches in index.values():
            for contexts in batches.values():
                for points in contexts.values():
                    points.sort(key=lambda row: row["verify_tokens"])
        object.__setattr__(self, "_index", index)

    def lookup(
        self,
        batch_size,
        context,
        verify_tokens,
        stage="verify",
        *,
        proposal_budget=None,
    ):
        """Nearest measured request/context geometry, linear token interpolation.

        Extrapolation is rejected: a larger tree needs a larger measured envelope.
        Costs are in milliseconds, and verify_tokens includes all request roots.
        """
        if batch_size < 1 or context < 1 or verify_tokens < batch_size:
            raise ValueError("invalid tree cost lookup geometry")
        proposal = (
            proposal_budget or self.proposal_budget or self.metadata["tree_budget"]
        )
        if self.proposal_budget is not None and proposal != self.proposal_budget:
            raise ValueError(
                "tree cost proposal budget differs from the loaded runtime view"
            )
        if self.shared_verify:
            if verify_tokens > batch_size * proposal:
                raise ValueError("tree query exceeds its proposal envelope")
            if stage == "cycle":
                return sum(
                    self.lookup(
                        batch_size,
                        context,
                        verify_tokens,
                        part,
                        proposal_budget=proposal,
                    )
                    for part in ("draft", "verify")
                )
            key = (0 if stage == "verify" else proposal, stage)
            if key not in self._index:
                raise ValueError(
                    f"tree cost table has no {stage!r} timings for proposal_budget={proposal}"
                )
            # Preserve the per-request cap while interpolating the measured
            # request/context axes. Clamp those axes; never extrapolate caps.
            cap = verify_tokens / batch_size

            def at_batch(batch):
                contexts = self._index[key][batch]

                def at_context(ctx):
                    rows = contexts[ctx]
                    if stage == "draft":
                        return rows[0]["milliseconds"]
                    values = {
                        r["verify_tokens"] / batch: r["milliseconds"] for r in rows
                    }
                    if not min(values) <= cap <= max(values):
                        raise ValueError("tree verify cap outside measured range")
                    return _interpolate(values, cap, values.__getitem__)

                return _interpolate(contexts, context, at_context)

            return _interpolate(self._index[key], batch_size, at_batch)
        batches = self._index.get((proposal, stage))
        if not batches:
            raise ValueError(
                f"tree cost table has no {stage!r} timings for proposal_budget={proposal}"
            )
        batch = min(batches, key=lambda b: (abs(b - batch_size), b))
        # Preserve the per-request cap when a partially filled runtime batch
        # falls between profiled batch sizes. Raw total tokens would spuriously
        # extrapolate even for a measured cap on a different request count.
        query_tokens = verify_tokens * batch / batch_size
        contexts = batches[batch]
        ctx = min(contexts, key=lambda c: (abs(c - context), c))
        rows = contexts[ctx]
        if (
            query_tokens < rows[0]["verify_tokens"]
            or query_tokens > rows[-1]["verify_tokens"]
        ):
            raise ValueError(
                f"tree {stage} tokens {verify_tokens} outside measured range "
                f"[{rows[0]['verify_tokens']}, {rows[-1]['verify_tokens']}] "
                f"at nearest batch={batch}, context={ctx}; cap-normalized tokens={query_tokens}"
            )
        for row in rows:
            if query_tokens == row["verify_tokens"]:
                return row["milliseconds"]
        for left, right in zip(rows, rows[1:]):
            if left["verify_tokens"] < query_tokens < right["verify_tokens"]:
                weight = (query_tokens - left["verify_tokens"]) / (
                    right["verify_tokens"] - left["verify_tokens"]
                )
                return left["milliseconds"] + weight * (
                    right["milliseconds"] - left["milliseconds"]
                )
        raise ValueError("tree cost interpolation failed")

    def select(
        self,
        tree,
        *,
        context,
        cycle_mode="serial",
        candidate_budgets=None,
        verify_token_grid=None,
    ):
        """Select a uniform root-inclusive ancestor-closed prefix by MAT/cycle cost."""
        if cycle_mode not in ("serial", "parallel"):
            raise ValueError("tree cycle mode must be serial or parallel")
        survival = _as_list(tree.survival)
        counts = _as_list(tree.node_lens)
        if not survival or len(survival) != len(counts):
            raise ValueError("invalid tree survival/count geometry")
        batch = len(counts)
        proposal = len(survival[0])
        if proposal > self.metadata["tree_budget"]:
            raise ValueError("runtime proposal exceeds tree cost envelope")
        maximum = proposal
        budgets = (
            candidate_budgets
            if candidate_budgets is not None
            else range(1, maximum + 1)
        )
        rewards = [0.0] * (maximum + 1)
        for probs, count in zip(survival, counts):
            running = 0.0
            for cap in range(1, maximum + 1):
                if cap <= int(count):
                    running += float(probs[cap - 1])
                rewards[cap] += running
        stages = {
            stage for proposal_size, stage in self._index if proposal_size == proposal
        }
        if self.shared_verify:
            stages = {"draft", "verify"}
        # Native tree execution carries padded slots too, including invalid nodes.
        full_tokens = batch * len(survival[0])
        full_draft = (
            self.lookup(batch, context, full_tokens, "draft", proposal_budget=proposal)
            if "draft" in stages
            else None
        )
        best, score = None, -math.inf
        for cap in sorted(set(budgets)):
            if not isinstance(cap, int) or cap < 1 or cap > maximum:
                raise ValueError("invalid candidate tree budget")
            tokens = batch * cap
            if verify_token_grid:
                from bisect import bisect_left

                index = bisect_left(verify_token_grid, tokens)
                if index == len(verify_token_grid):
                    continue
                # Profiles are indexed by selected nodes and already include
                # padding. Charge the largest uniform cap in this same graph
                # bucket, so trimming nodes without shrinking the graph is not
                # credited with a fictitious forward saving.
                charged_cap = min(maximum, verify_token_grid[index] // batch)
                tokens = batch * charged_cap
            expected = rewards[cap]
            try:
                # A measured full cycle already contains draft, verify and commit.
                if "cycle" in stages:
                    cost = self.lookup(
                        batch, context, tokens, "cycle", proposal_budget=proposal
                    )
                    if full_draft is not None:
                        cost += full_draft - self.lookup(
                            batch, context, tokens, "draft", proposal_budget=proposal
                        )
                else:
                    verify = self.lookup(
                        batch, context, tokens, "verify", proposal_budget=proposal
                    )
                    draft = full_draft
                    if draft is None:
                        raise ValueError(
                            "tree table requires draft or full-cycle timings"
                        )
                    cost = (
                        draft + verify if cycle_mode == "serial" else max(draft, verify)
                    )
            except ValueError:
                continue  # An unprofiled cap is not a valid scheduling choice.
            if not math.isfinite(cost) or cost <= 0:
                continue  # Noisy cycle/draft corrections must not create free work.
            if expected / cost > score:
                best, score = cap, expected / cost
        if best is None:
            raise ValueError("tree cost table covers none of the candidate budgets")
        return best


def _as_list(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _interpolate(axis, query, evaluate):
    """Linear interpolation inside measured geometry, clamping at its ends."""
    points = sorted(axis)
    lower = max((p for p in points if p <= query), default=points[0])
    upper = min((p for p in points if p >= query), default=points[-1])
    if lower == upper:
        return evaluate(lower)
    weight = (query - lower) / (upper - lower)
    return evaluate(lower) * (1 - weight) + evaluate(upper) * weight


def _shared_rows(data, metadata):
    """Normalize v2's one draft curve per proposal and one shared verify curve."""
    if metadata.get("timing_layout") != "precut_v2":
        raise ValueError("shared verify tables require precut_v2 timing boundaries")
    reference = metadata.get("verify_reference_budget")
    if type(reference) is not int or reference != metadata["tree_budget"]:
        raise ValueError("shared verify reference must equal the largest proposal")
    source = data.get("rows")
    if not isinstance(source, list) or not source:
        raise ValueError("tree cost table has no measured rows")
    rows, proposals, verify_geometry = [], set(), {}
    for row in source:
        if not isinstance(row, dict):
            raise ValueError("invalid shared tree cost row")
        if row.get("stage") == "verify":
            if row.get("source_proposal_budget") != reference:
                raise ValueError(
                    "shared verify row has a mismatched reference proposal"
                )
            row = {**row, "proposal_budget": reference}
            key = (row.get("batch_size"), row.get("context"))
            verify_geometry.setdefault(key, []).append(row.get("verify_tokens"))
        elif row.get("stage") == "draft":
            proposal, batch = row.get("proposal_budget"), row.get("batch_size")
            if type(proposal) is not int or type(batch) is not int:
                raise ValueError("invalid shared draft geometry")
            proposals.add(proposal)
            # This internal index is an envelope, not the cap used to measure it.
            row = {**row, "verify_tokens": batch * proposal}
        else:
            raise ValueError("shared tables contain only draft and verify rows")
        rows.append(row)
    if reference not in proposals or not verify_geometry:
        raise ValueError("shared table requires draft measurements and a verify curve")
    for (batch, context), tokens in verify_geometry.items():
        if type(batch) is not int or any(type(t) is not int for t in tokens):
            raise ValueError("invalid shared verify geometry")
        if min(tokens) != batch or max(tokens) != batch * reference:
            raise ValueError(
                "shared verify curve must cover root-only through full reference cap"
            )
    return rows, proposals


def load_tree_cost_table(path, *, expected_metadata=None):
    """Load only native tree schema and validate the complete measurement identity."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("format") not in (FORMAT, SHARED_FORMAT):
        raise ValueError(
            f"expected {FORMAT} or {SHARED_FORMAT}; legacy chain/SPS tables cannot calibrate tree verification"
        )
    metadata = data.get("metadata")
    if not isinstance(metadata, dict) or any(
        key not in metadata for key in REQUIRED_METADATA
    ):
        raise ValueError("tree cost table is missing required metadata")
    for key in ("gamma", "target_tp", "tree_budget", "branch_cap"):
        if type(metadata[key]) is not int or metadata[key] < 1:
            raise ValueError(f"invalid tree cost metadata {key}")
    for key in ("calibration_a", "calibration_b"):
        if type(metadata[key]) not in (int, float) or not math.isfinite(metadata[key]):
            raise ValueError(f"invalid tree cost metadata {key}")
    if metadata["calibration_a"] <= 0:
        raise ValueError("tree calibration a must be positive")
    if metadata.get("root_inclusive", True) is not True:
        raise ValueError("tree cost node budgets must include the root")
    for key in ("model", "draft_model", "executor", "policy", "backend"):
        if not isinstance(metadata[key], str) or not metadata[key]:
            raise ValueError(f"invalid tree cost metadata {key}")
    for key, expected in (expected_metadata or {}).items():
        actual = metadata.get(
            key, "custom_mask_eager" if key == "target_verify" else None
        )
        matches = (
            actual >= expected
            if key == "tree_budget" and isinstance(actual, int)
            else actual == expected
        )
        if not matches:
            raise ValueError(
                f"tree cost metadata mismatch for {key}: table={actual!r}, runtime={expected!r}"
            )
    shared = data["format"] == SHARED_FORMAT
    source, measured_proposals = (
        _shared_rows(data, metadata) if shared else (data.get("rows"), None)
    )
    if not isinstance(source, list) or not source:
        raise ValueError("tree cost table has no measured rows")
    rows, seen = [], set()
    for row in source:
        if not isinstance(row, dict):
            raise ValueError("invalid tree cost row")
        for key in ("batch_size", "context", "verify_tokens"):
            if type(row.get(key)) is not int or row[key] < 1:
                raise ValueError(f"invalid tree cost row {key}")
        if row["verify_tokens"] < row["batch_size"]:
            raise ValueError("tree verify_tokens must include every root")
        proposal = row.get("proposal_budget", metadata["tree_budget"])
        if type(proposal) is not int or not 1 <= proposal <= metadata["tree_budget"]:
            raise ValueError("invalid row proposal_budget")
        if row["verify_tokens"] > row["batch_size"] * proposal:
            raise ValueError("tree verify_tokens exceeds the profiled node envelope")
        if row.get("stage") not in ("verify", "draft", "cycle"):
            raise ValueError("invalid tree cost timing stage")
        milliseconds = row.get("milliseconds")
        if (
            type(milliseconds) not in (float, int)
            or not math.isfinite(milliseconds)
            or milliseconds <= 0
        ):
            raise ValueError("tree cost timings must be finite and positive")
        key = (
            proposal,
            row["batch_size"],
            row["context"],
            row["verify_tokens"],
            row["stage"],
        )
        if key in seen:
            raise ValueError(f"duplicate tree cost measurement: {key}")
        seen.add(key)
        rows.append({**row, "proposal_budget": proposal})
    runtime_proposal = (expected_metadata or {}).get("tree_budget")
    measured_proposals = (
        measured_proposals if shared else {row["proposal_budget"] for row in rows}
    )
    if runtime_proposal is not None and runtime_proposal not in measured_proposals:
        raise ValueError(
            f"tree cost table has no measurements for runtime proposal_budget={runtime_proposal}"
        )
    return TreeCostTable(dict(metadata), tuple(rows), runtime_proposal, shared)


def select_uniform_tree_budget(
    tree, table, *, context, cycle_mode="serial", candidate_budgets=None
):
    return table.select(
        tree,
        context=context,
        cycle_mode=cycle_mode,
        candidate_budgets=candidate_budgets,
    )
