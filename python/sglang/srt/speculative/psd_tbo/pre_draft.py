"""Single-batch overlap with a budget of likely DFlash acceptance boundaries."""

import time

import torch

from .acceptance import AcceptanceCalibration
from .dcut import CostModel
from .pre_draft_budget import largest_fitting_budget
from .sbo import CandidateWindow, SingleBatchScheduler, padded
from .scheduler import select_batch, shared, stop_at_eos


def top_boundaries(survival, keep, branches):
    """Rank exact committed-input counts, including the root.

    Earlier exits get the difference of successive prefix survivals. The
    final exit gets all remaining mass because verification ends at keep.
    """
    if not 1 <= keep <= len(survival) + 1 or branches < 1:
        raise ValueError("invalid pre_draft boundary budget")
    mass = []
    previous = 1.0
    for committed, probability in enumerate(survival[:keep - 1], 1):
        mass.append((previous - probability, committed))
        previous = probability
    mass.append((previous, keep))
    return [n for _, n in sorted(mass, key=lambda item: (-item[0], item[1]))[:branches]]


def pre_draft_packet(packet, tensors, anchors, boundaries):
    return (
        dict(packet, op="pre_draft", branch_positions=boundaries),
        dict(tensors, anchors=anchors),
    )


def select_branch(rows, scores, boundaries, committed, bonus):
    """Reuse the selected branch with the true, target-verified bonus.

    Vanilla DFlash predicts the bonus in its first mask. The subsequent
    tokens remain hypotheses and always go through target verification.
    """
    if committed not in boundaries:
        return None
    branch = boundaries.index(committed)
    row = rows[branch]
    return CandidateWindow(
        (bonus, *row[1:]), tuple(scores[branch]),
        offset=committed, repaired=row[0] != bonus,
    )


class PreDraftScheduler(SingleBatchScheduler):
    """Verify one full request set while drafting its most likely continuations."""

    def __init__(self, executor, client, args, rank, events, profile=None):
        adaptive = args.pre_draft_branches == "auto"
        if (args.verify_cut == "auto" or adaptive) and profile is None:
            raise ValueError("automatic pre_draft branches or verify cut require a calibrated cost profile")
        super().__init__(executor, client, args, rank, events)
        self.cost = CostModel(profile) if profile is not None else None
        self.branch_costs = {}
        if adaptive:
            branch_tables = profile["pre_draft_branch_costs"]
            self.branch_costs = {
                n: CostModel(dict(profile, **branch_tables[str(n)]))
                for n in args.pre_draft_branch_grid
            }
        self.overlap_margin = max(1.10, args.auto_overlap_margin)
        self.acceptance = AcceptanceCalibration(getattr(args, "acceptance_records", ()))
        self.overhead_ms = 0.0
        self.reset_metrics()
        self.includes_warmup = True

    def reset_metrics(self):
        if self.pending is not None or self.batch is not None:
            return False
        self.stats = dict(
            steps=0,
            branches_precomputed=0,
            branch_budget_histogram={},
            precompute_skipped_steps=0,
            precompute_exposed_steps=0,
            precompute_exposed_ms=0.0,
            branch_hits=0,
            branch_misses=0,
            predicted_bonus_matches=0,
            draft_query_positions=0,
            draft_rpc_ms=0.0,
            verify_wall_ms=0.0,
            select_wall_ms=0.0,
            fill_rpcs=0,
            fill_draft_ms=0.0,
            repair_rpcs=0,
            repair_draft_ms=0.0,
            cycle_wall_ms=0.0,
            scheduler_overhead_ms=0.0,
            predicted_commits=0.0,
            predicted_period_ms=0.0,
            actual_commits=0,
            verify_positions=0,
            available_positions=0,
            max_request_keep=0,
            budget_reasons={},
        )
        self.includes_warmup = False
        return True

    def metrics(self):
        attempts = self.stats["branch_hits"] + self.stats["branch_misses"]
        return dict(
            super().metrics(),
            execution_mode="pre_draft",
            verify_cut=self.args.verify_cut,
            auto_objective="max_mat_per_period" if self.args.verify_cut == "auto" else None,
            overlap_margin=self.overlap_margin if self.branch_costs else None,
            draft_semantics="featureless_anchor_top_boundaries",
            pre_draft_branches=self.args.pre_draft_branches,
            branch_hit_rate=self.stats["branch_hits"] / attempts if attempts else None,
            includes_warmup=self.includes_warmup,
            acceptance_calibration=self.acceptance.records(),
            quality_profile=getattr(self.args, "quality_profile", None),
            cost_profile=self.cost.profile if self.cost else None,
        )

    def _submit_fresh(self, indices):
        if self.rank == 0:
            subset = select_batch(self.batch, indices)
            packet = dict(subset["packet"], release_slots=self.release_slots)
            self.future = self.client.submit(packet, subset["tensors"])
        self.release_slots = []

    def _select_budget(self, geometry, keep):
        available = max(keep)
        if not self.branch_costs:
            shape = self.args.pre_draft_branch_grid[0]
            return min(shape, available), shape, None
        bs, context, committed = geometry
        verify_length = self.cost.executed_positions(sum(keep)) / bs
        verify_ms = self.cost.predict("verify", bs, context, verify_length)
        estimates = {}
        for shape, model in self.branch_costs.items():
            independent = model.predict("draft", bs, context, committed)
            reference = model.predict("draft", bs, context, model.profile["overlap_committed"])
            paired = model.predict("overlap_draft", bs, context, verify_length)
            estimates[shape] = max(independent, paired + independent - reference)
        count, shape = largest_fitting_budget(estimates, available, verify_ms, self.overlap_margin)
        return count, shape, (verify_length, estimates.get(shape))

    def dispatch(self):
        if self.pending is not None or self.batch is None:
            return False
        batch = self.batch
        missing = [i for i, slot in enumerate(batch["ids"]) if slot not in self.windows]
        if missing:
            self.pending = dict(phase="fill", indices=missing)
            self._submit_fresh(missing)
            return True

        started = time.monotonic_ns()
        windows = [self.windows[slot] for slot in batch["ids"]]
        batch["output_limits"] = [self.members[slot]["limit"] for slot in batch["ids"]]
        limits = [
            min(len(candidate.tokens), limit - len(output))
            for candidate, limit, output in zip(
                windows, batch["output_limits"], batch["output"]
            )
        ]
        if any(n < 1 for n in limits):
            raise RuntimeError("finished request reached pre_draft")
        width = self.args.block_size
        context = sum(batch["prefix"]) / len(windows)
        packet_counts = batch["packet"]["counts"]
        geometry = len(windows), context, sum(packet_counts) / len(windows)
        plan = None
        if self.rank == 0:
            survivals = [self.acceptance.survival(c) for c in windows]
            decision = None
            if self.args.verify_cut == "auto":
                decision = self.cost.select(
                    [padded(c.confidence, width - 1, 0.0) for c in windows],
                    limits,
                    context,
                    geometry,
                    survival=[padded(s, width - 1, 0.0) for s in survivals],
                    objective="period",
                    overhead_ms=self.overhead_ms,
                )
            keep = decision["keep"] if decision else limits
            count, shape, estimates = self._select_budget(geometry, keep)
            boundaries = [
                top_boundaries(s, n, count) for s, n in zip(survivals, keep)
            ] if count else []
            plan = keep, boundaries, decision, count, shape, estimates
        keep, boundaries, decision, count, shape, estimates = shared(plan, self.rank)
        self.stats["select_wall_ms"] += (time.monotonic_ns() - started) / 1e6
        self.stats["branches_precomputed"] += sum(map(len, boundaries))
        histogram = self.stats["branch_budget_histogram"]
        histogram[str(count)] = histogram.get(str(count), 0) + 1
        self.pending = dict(
            phase="overlap", started_ns=started, windows=windows,
            limits=limits, keep=keep, boundaries=boundaries, decision=decision,
            geometry=geometry, branch_shape=shape, estimates=estimates,
            output_lengths=[len(output) for output in batch["output"]],
        )
        if not boundaries:
            return True
        if self.rank == 0:
            anchors = torch.tensor(
                [padded(c.tokens[:max(boundaries[i])], width, 0) for i, c in enumerate(windows)],
                device=self.executor.device, dtype=torch.int64,
            )
            packet, tensors = pre_draft_packet(
                dict(batch["packet"], release_slots=self.release_slots),
                batch["tensors"], anchors, boundaries,
            )
            self.future = self.client.submit(packet, tensors)
        self.release_slots = []
        return True

    def verify(self):
        pending = self.pending
        if pending is None or pending["phase"] != "overlap" or "result" in pending:
            return False
        batch = self.batch
        windows = pending["windows"]
        candidates = torch.tensor(
            [padded(c.tokens, self.args.block_size, 0) for c in windows],
            device=self.executor.device, dtype=torch.int64,
        )
        result = self.executor.verify(batch, pending["keep"], candidates)
        pending["result"] = result
        commits = result["per_request_commits"]
        keep = result["per_request_keep"]
        pending["bonuses"] = [output[-1] for output in batch["output"]]
        for slot, window, n, k, limit in zip(batch["ids"], windows, commits, keep, pending["limits"]):
            self.record_verify(self.members[slot], n, k, limit, limit)
            if self.rank == 0:
                self.acceptance.observe(window, k, n)
        stop_at_eos(self.members, batch, pending["output_lengths"], self.eos_token_ids)
        self.stats["steps"] += 1
        self.stats["actual_commits"] += sum(commits)
        self.stats["verify_positions"] += sum(keep)
        self.stats["available_positions"] += sum(pending["limits"])
        self.stats["max_request_keep"] = max(self.stats["max_request_keep"], max(keep))
        self.stats["verify_wall_ms"] += result["verify_wall_ms"]
        decision = pending["decision"]
        if decision is not None:
            self.stats["predicted_commits"] += decision["expected_mat"] * len(windows)
            self.stats["predicted_period_ms"] += decision["estimated_period_ms"]
            reasons = self.stats["budget_reasons"]
            reasons[decision["reason"]] = reasons.get(decision["reason"], 0) + 1
        if self.rank == 0 and self.cost is not None:
            bs, context, _ = pending["geometry"]
            self.cost.observe(
                "verify", bs, context, result["verify_graph_tokens"] / bs,
                result["verify_wall_ms"],
            )
        if not pending["boundaries"]:
            self.stats["precompute_skipped_steps"] += 1
            self._refresh_or_finish(self._active_indices())
        return True

    def _active_indices(self):
        return [
            i for i, slot in enumerate(self.batch["ids"])
            if not self.members[slot]["stopped"]
            and self.members[slot]["rid"] not in self.cancelled
            and len(self.batch["output"][i]) < self.members[slot]["limit"]
        ]

    def _refresh_or_finish(self, indices):
        if indices:
            self.pending.update(phase="repair", indices=indices)
            self._submit_fresh(indices)
        else:
            self._finish_round()

    def _finish_round(self, repair=False):
        pending = self.pending
        cycle_ms = (time.monotonic_ns() - pending["started_ns"]) / 1e6
        self.stats["cycle_wall_ms"] += cycle_ms
        decision = pending["decision"]
        if decision is not None:
            estimate = pending["estimates"]
            draft_floor = (
                estimate[1] if estimate else decision["estimated_unblocked_draft_ms"]
            )
            floor = max(pending["result"]["verify_wall_ms"], draft_floor or 0.0)
            repair_ms = pending.get("repair_ms", 0.0) if repair else 0.0
            self.charge_overhead(max(0.0, cycle_ms - floor - repair_ms))
        self.emit_tokens(self.batch)
        self.batch = self.release_finished(self.batch)
        self.pending = self.future = None

    def accept_ready(self, payload):
        if payload is None:
            return False
        pending = self.pending
        response, rows = payload
        scores = response["confidence"]
        rpc_ms = (response["target_rpc_end_ns"] - response["target_rpc_start_ns"]) / 1e6
        self.stats["draft_rpc_ms"] += rpc_ms
        phase = pending["phase"]
        if phase in ("fill", "repair"):
            indices = pending["indices"]
            if len(indices) != len(rows) or len(rows) != len(scores):
                raise RuntimeError("fresh DFlash result has incorrect request count")
            for index, row, score in zip(indices, rows, scores):
                self.windows[self.batch["ids"][index]] = CandidateWindow(tuple(row), tuple(score))
            self.stats[f"{phase}_rpcs"] += 1
            self.stats[f"{phase}_draft_ms"] += rpc_ms
            if phase == "repair":
                pending["repair_ms"] = rpc_ms
                self._finish_round(repair=True)
            else:
                self.batch = self.release_finished(self.batch)
                self.pending = self.future = None
            return True

        result = pending["result"]
        boundaries = pending["boundaries"]
        if response["branch_positions"] != boundaries or len(rows) != len(boundaries) or len(rows) != len(scores):
            raise RuntimeError("pre_draft response does not match requested boundaries")
        self.stats["draft_query_positions"] += response["draft_query_positions"]
        shape = pending["branch_shape"]
        if response["draft_branch_shape"] != shape:
            raise RuntimeError("pre_draft executed an unexpected branch shape")
        spill_ms = max(0.0, (response["target_rpc_end_ns"] - result["verify_end_ns"]) / 1e6)
        self.stats["precompute_exposed_steps"] += int(spill_ms > 0)
        self.stats["precompute_exposed_ms"] += spill_ms
        if self.rank == 0 and self.branch_costs:
            bs, context, committed = pending["geometry"]
            verify_length, _ = pending["estimates"]
            model = self.branch_costs[shape]
            independent = model.predict("draft", bs, context, committed)
            reference = model.predict("draft", bs, context, model.profile["overlap_committed"])
            late_start_ms = max(
                0.0, (response["target_rpc_start_ns"] - result["verify_start_ns"]) / 1e6
            )
            model.observe("overlap_draft", bs, context, verify_length,
                          max(0.001, rpc_ms + late_start_ms - independent + reference))
        self.note_rpc_window(
            result["verify_start_ns"], result["verify_end_ns"],
            response["target_rpc_start_ns"], response["target_rpc_end_ns"],
        )
        misses = []
        for i in self._active_indices():
            slot = self.batch["ids"][i]
            committed = result["per_request_commits"][i]
            bonus = pending["bonuses"][i]
            window = select_branch(rows[i], scores[i], boundaries[i], committed, bonus)
            if window is None:
                misses.append(i)
            else:
                self.windows[slot] = window
                self.stats["branch_hits"] += 1
                self.stats["predicted_bonus_matches"] += int(not window.repaired)
        self.stats["branch_misses"] += len(misses)
        self._refresh_or_finish(misses)
        return True
