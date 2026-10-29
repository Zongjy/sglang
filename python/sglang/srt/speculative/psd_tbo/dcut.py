"""Measured cross-host costs and confidence-based PSD budget selection (CPU)."""

import math
import statistics
from bisect import bisect_left, bisect_right

PROFILE_FORMAT = "psd_tbo_dcut_cost"


def interpolate(points, x):
    """Linear interpolation; nonnegative slope extrapolation outside probes."""
    points = sorted(points)
    if len(points) == 1:
        return points[0][1]
    hi = min(max(bisect_right([p[0] for p in points], x), 1), len(points) - 1)
    (x0, y0), (x1, y1) = points[hi - 1 : hi + 1]
    slope = (y1 - y0) / (x1 - x0)
    if x < points[0][0] or x > points[-1][0]:
        slope = max(0, slope)
    return max(0.001, y0 + slope * (x - x0))


def _axis(keys, x, value):
    """Evaluate only adjacent knots, preserving interpolate's clamp order."""
    if len(keys) == 1:
        return value(keys[0])
    hi = min(max(bisect_right(keys, x), 1), len(keys) - 1)
    x0, x1 = keys[hi - 1 : hi + 1]
    y0, y1 = value(x0), value(x1)
    slope = (y1 - y0) / (x1 - x0)
    if x < keys[0] or x > keys[-1]:
        slope = max(0, slope)
    return max(0.001, y0 + slope * (x - x0))


class CostModel:
    def __init__(self, profile):
        if profile.get("format") != PROFILE_FORMAT:
            raise ValueError(
                "auto requires a PSD stage-cost profile; original serial SPS tables are incompatible"
            )
        self.profile = profile
        self.scales = {}
        grid = profile.get("verify_graph_tokens", [])
        if grid != sorted(set(grid)) or any(type(n) is not int or n <= 0 for n in grid):
            raise ValueError("invalid verify graph grid")
        for kind in ("verify", "draft", "overlap_draft"):
            if not profile.get(kind):
                raise ValueError(f"empty {kind} cost profile")
            keys = set()
            for row in profile[kind]:
                key = (row["batch_size"], row["context"], row["length"])
                if key in keys or any(
                    not math.isfinite(x) or x <= 0 for x in (*key, row["milliseconds"])
                ):
                    raise ValueError("invalid or duplicate cost profile sample")
                keys.add(key)

        self._tables, self._knots, self._buckets, self._bounds = {}, {}, {}, {}
        for kind in ("verify", "draft", "overlap_draft"):
            table = {}
            for r in profile[kind]:
                table.setdefault(r["batch_size"], {}).setdefault(r["context"], {})[
                    r["length"]
                ] = r["milliseconds"]
            self._tables[kind] = table
            self._knots[kind] = (
                sorted(table),
                {b: sorted(cs) for b, cs in table.items()},
                {(b, c): sorted(ls) for b, cs in table.items() for c, ls in cs.items()},
            )
            # Keep the original set iteration order, including nearest-knot ties.
            self._buckets[kind] = (
                tuple({r["batch_size"] for r in profile[kind]}),
                tuple({r["context"] for r in profile[kind]}),
            )
            self._bounds[kind] = [
                (min(r[f] for r in profile[kind]), max(r[f] for r in profile[kind]))
                for f in ("batch_size", "context", "length")
            ]

    @staticmethod
    def executed_positions_for_grid(positions, grid):
        if not grid:
            return positions
        index = bisect_left(grid, positions)
        if index == len(grid):
            raise ValueError("verify budget exceeds captured graph capacity")
        return grid[index]

    def executed_positions(self, positions):
        return self.executed_positions_for_grid(
            positions, self.profile.get("verify_graph_tokens", [])
        )

    def raw(self, kind, batch_size, context, length):
        table = self._tables[kind]
        batches, contexts, lengths = self._knots[kind]
        return _axis(
            batches,
            batch_size,
            lambda b: _axis(
                contexts[b],
                context,
                lambda c: _axis(lengths[b, c], length, table[b][c].__getitem__),
            ),
        )

    def bucket(self, kind, batch_size, context):
        batches, contexts = self._buckets[kind]
        return (
            kind,
            min(batches, key=lambda b: abs(b - batch_size)),
            min(contexts, key=lambda c: abs(c - context)),
        )

    def predict(self, kind, batch_size, context, length):
        return self.raw(kind, batch_size, context, length) * self.scales.get(
            self.bucket(kind, batch_size, context), 1.0
        )

    def observe(self, kind, batch_size, context, length, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            raise ValueError("invalid measured stage time")
        key = self.bucket(kind, batch_size, context)
        observed = milliseconds / self.raw(kind, batch_size, context, length)
        previous = self.scales.get(key, 1.0)
        # Bound individual outliers; keep following sustained context/shape drift.
        observed = min(previous * 2, max(previous / 2, observed))
        self.scales[key] = 0.9 * previous + 0.1 * observed

    def outside_profile(self, kind, batch_size, context, length):
        return any(
            value < low or value > high
            for value, (low, high) in zip(
                (batch_size, context, length), self._bounds[kind]
            )
        )

    def select(
        self,
        confidence,
        limits,
        context,
        peer,
        margin=1.0,
        *,
        survival=None,
        objective="tbo_period",
        overhead_ms=0.0,
    ):
        """Maximize expected MAT/max(V,D) using TBO contention costs by default.

        Each budget selects the globally highest prefix-survival probabilities.
        Limits cap verification BEFORE scoring, including final request rounds.
        SBO uses 'period': maximize MAT/(max(V,D)+overhead) without imposing
        V>=D. D is the independent RPC at the current feature count. Target
        receive waits are already hidden under V; only residual cycle overhead
        belongs outside max(V,D). 'verify' is retained only as an internal
        historical reference: maximize MAT/V subject to V>=margin*D.
        TBO's standard 'tbo_period' uses the SAME contention model but has
        no V>=D feasibility restriction.
        Serial execution uses MAT/(V+D), with the independent measured draft RPC.
        """
        bs = len(confidence)
        if (
            objective not in ("verify", "tbo_period", "period", "serial")
            or not math.isfinite(overhead_ms)
            or overhead_ms < 0
        ):
            raise ValueError("invalid auto objective or overhead")
        if objective in ("period", "serial") and peer is None:
            raise ValueError("pipeline period requires a draft geometry")
        if survival is not None and len(survival) != bs:
            raise ValueError("invalid survival rows")
        if not bs or len(limits) != bs or any(n < 1 for n in limits):
            raise ValueError("invalid request lengths for auto")
        window = len(confidence[0]) + 1
        ranked = []
        for i, row in enumerate(confidence):
            if len(row) != window - 1:
                raise ValueError("inconsistent confidence shape")
            cumulative = 1.0
            if survival is not None and len(survival[i]) != len(row):
                raise ValueError("invalid survival shape")
            for depth, p in enumerate(row, 1):
                if not math.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError("invalid draft confidence")
                if survival is None:
                    cumulative *= p
                else:
                    value = survival[i][depth - 1]
                    if not math.isfinite(value) or not 0 <= value <= cumulative:
                        raise ValueError("survival must be nonincreasing probabilities")
                    cumulative = value
                if depth < limits[i]:
                    ranked.append((-cumulative, depth, i))
        ranked.sort()  # Depth makes ties prefix-closed.
        verify_curve = (
            [(k, self.predict("verify", bs, context, k)) for k in range(1, window + 1)]
            if not self.profile.get("verify_graph_tokens")
            else []
        )
        base_draft = self.predict("draft", *peer) if peer is not None else 0.0
        reference_draft = self.predict(
            "draft", bs, context, self.profile.get("overlap_committed", min(4, window))
        )

        def draft_cost(length):
            if objective in ("period", "serial") or peer is None:
                return base_draft
            # Preserve TBO's measured contention model. SBO charges independent
            # D and measures residual cycle overhead separately.
            return max(
                base_draft,
                base_draft
                + self.predict("overlap_draft", bs, context, length)
                - reference_draft,
            )

        draft_curve = (
            [(k, draft_cost(k)) for k in range(1, window + 1)]
            if not self.profile.get("verify_graph_tokens")
            else []
        )
        graph_costs = {}
        if self.profile.get("verify_graph_tokens"):
            grid = self.profile["verify_graph_tokens"]
            # Include the bucket containing the final legal budget, even when padded.
            first, last = bisect_left(grid, bs), bisect_left(grid, bs + len(ranked))
            if last == len(grid):
                raise ValueError("verify budget exceeds captured graph capacity")
            for positions in grid[first : last + 1]:
                length = positions / bs
                verify_ms = self.predict("verify", bs, context, length)
                draft_ms = draft_cost(length)
                graph_costs[positions] = (verify_ms, draft_ms)
        gains = [float(bs)]
        for negative, _, _ in ranked:
            gains.append(gains[-1] - negative)
        best, fallback = None, None

        def period_cost(verify_ms, draft_ms):
            stages = verify_ms + draft_ms if objective == "serial" else max(verify_ms, draft_ms)
            return stages + overhead_ms

        def candidate(index, executed, verify_ms, draft_ms):
            gain = gains[index]
            return dict(
                verify_positions=bs + index,
                verify_graph_tokens=executed,
                expected_mat=gain / bs,
                estimated_verify_ms=verify_ms,
                estimated_draft_ms=draft_ms,
                objective_mat_per_ms=gain / bs / verify_ms,
                estimated_period_ms=period_cost(verify_ms, draft_ms),
                feasible=verify_ms >= margin * draft_ms,
            )

        def earliest_tie(lo, hi, denominator):
            # Match exhaustive strict-'>' tie breaking, including float rounding
            # and zero survival tails; gain alone is not a sufficient tie test.
            score = gains[hi] / bs / denominator
            while lo < hi:
                mid = (lo + hi) // 2
                if gains[mid] / bs / denominator < score:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        if graph_costs:
            # All positions in one captured graph bucket have identical V/D.
            # Nonnegative prefix gains attain the maximum at its last legal K.
            lo = 0
            for executed, (verify_ms, draft_ms) in graph_costs.items():
                hi = min(len(ranked), executed - bs)
                period = period_cost(verify_ms, draft_ms)
                if verify_ms >= margin * draft_ms:
                    c = candidate(
                        earliest_tie(lo, hi, verify_ms), executed, verify_ms, draft_ms
                    )
                    if (
                        best is None
                        or c["objective_mat_per_ms"] > best["objective_mat_per_ms"]
                    ):
                        best = c
                c = candidate(
                    earliest_tie(lo, hi, period), executed, verify_ms, draft_ms
                )
                if (
                    fallback is None
                    or c["expected_mat"] / period
                    > fallback["expected_mat"] / fallback["estimated_period_ms"]
                ):
                    fallback = c
                lo = hi + 1
        else:
            # Eager execution has a different cost at each budget.
            for index in range(len(ranked) + 1):
                positions = bs + index
                executed = self.executed_positions(positions)
                if graph_costs:
                    verify_ms, draft_ms = graph_costs[executed]
                else:
                    verify_ms = interpolate(verify_curve, positions / bs)
                    draft_ms = (
                        interpolate(draft_curve, positions / bs)
                        if peer is not None
                        else 0.0
                    )
                c = candidate(index, executed, verify_ms, draft_ms)
                if c["feasible"] and (
                    best is None
                    or c["objective_mat_per_ms"] > best["objective_mat_per_ms"]
                ):
                    best = c
                if (
                    fallback is None
                    or c["expected_mat"] / c["estimated_period_ms"]
                    > fallback["expected_mat"] / fallback["estimated_period_ms"]
                ):
                    fallback = c
        if objective in ("period", "serial", "tbo_period"):
            selected = fallback
            reason = ("max_mat_per_serial_step" if objective == "serial"
                      else "max_mat_per_tbo_period" if objective == "tbo_period"
                      else "max_mat_per_period")
        else:
            selected = best or fallback
            reason = (
                "no_peer"
                if peer is None
                else "feasible" if best is not None else "no_feasible_budget"
            )
        if objective in ("verify", "tbo_period"):
            hard = best or fallback
            selected.update(
                hard_budget=hard["verify_positions"],
                period_budget=fallback["verify_positions"],
                period_model_gain=(fallback["expected_mat"] / fallback["estimated_period_ms"])
                    / (hard["expected_mat"] / hard["estimated_period_ms"]) - 1.0,
            )
        keep = [1] * bs
        for _, _, request in ranked[: selected["verify_positions"] - bs]:
            keep[request] += 1
        selected["keep"] = keep
        selected.update(
            reason=reason,
            overlap_margin=margin,
            selected_ratio=selected["verify_positions"] / (bs * window),
            draft_outside_profile=peer is not None
            and self.outside_profile("draft", *peer),
            verify_outside_profile=self.outside_profile(
                "verify", bs, context, selected["verify_graph_tokens"] / bs
            ),
            candidate_count=len(ranked) + 1,
            objective=objective,
            estimated_overhead_ms=overhead_ms,
            objective_mat_per_period_ms=selected["expected_mat"]
            / selected["estimated_period_ms"],
        )
        selected.update(
            estimated_unblocked_draft_ms=base_draft,
            peer_geometry=peer,
            verify_context=context,
        )
        if objective in ("period", "serial"):
            selected["draft_time_basis"] = "unblocked_rpc"
        return selected


def measured_row(batch_size, context, length, samples):
    return dict(
        batch_size=batch_size,
        context=context,
        length=length,
        milliseconds=statistics.median(samples),
        samples_ms=samples,
    )
