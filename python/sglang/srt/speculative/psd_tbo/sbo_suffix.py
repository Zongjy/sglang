"""SBO-suffix: verify buffered proposals while refreshing them remotely."""

import time

import torch

from .acceptance import AcceptanceCalibration
from .dcut import CostModel
from .sbo import CandidateWindow, SingleBatchScheduler, padded
from .scheduler import shared, stop_at_eos


class SboSuffixScheduler(SingleBatchScheduler):
    """One full request set, one draft RPC, and one target verify per step."""

    def __init__(self, executor, client, args, rank, events, profile=None):
        if args.dcut != "auto" or profile is None:
            raise ValueError(
                "SBO-suffix requires cut with automatic selection and a calibrated cost profile"
            )
        super().__init__(executor, client, args, rank, events)
        self.cost = CostModel(profile)
        self.acceptance = AcceptanceCalibration(getattr(args, "acceptance_records", ()))
        # With K<=W//2, even full acceptance leaves W-K>=K positions in the
        # concurrent draft for the next step. An explicit cap permits experiments
        # outside this conservative steady-state bound; exhaustion still uses AR.
        self.verify_cap = getattr(args, "sbo_suffix_verify_cap", 0) or args.block_size // 2
        if not 1 <= self.verify_cap <= args.block_size:
            raise ValueError("SBO-suffix verify cap must be in [1, block_size]")
        self.overhead_ms = 0.0
        self.stopping = False
        self.stats = dict(
            steps=0,
            buffered_requests=0,
            anchor_only_requests=0,
            fresh_reused=0,
            old_reused=0,
            draft_rpc_ms=0.0,
            verify_wall_ms=0.0,
            fresh_repaired=0,
            fresh_exhausted=0,
            fill_steps=0,
            fill_draft_ms=0.0,
            cycle_wall_ms=0.0,
            scheduler_overhead_ms=0.0,
            predicted_commits=0.0,
            actual_commits=0,
            verify_positions=0,
            available_positions=0,
            schedulable_positions=0,
            predicted_verify_ms=0.0,
            predicted_draft_ms=0.0,
            predicted_period_ms=0.0,
            budget_reasons={},
            max_request_keep=0,
        )

    def metrics(self):
        return dict(
            super().metrics(),
            verify_cap=self.verify_cap,
            auto_objective="max_mat_per_period",
            acceptance_calibration=self.acceptance.records(),
            quality_profile=getattr(self.args, "quality_profile", None),
            cost_profile=self.cost.profile,
        )

    def dispatch(self):
        if self.pending is not None or self.batch is None:
            return False
        batch = self.batch
        self.pending = dict(
            started_ns=time.monotonic_ns(),
            fill=not any(slot in self.drafted for slot in batch["ids"]),
            ids=list(batch["ids"]),
            prefixes=list(batch["prefix"]),
            bonus=batch["bonus"].cpu().tolist(),
            output_lengths=[len(output) for output in batch["output"]],
            geometry=(
                len(batch["ids"]),
                sum(batch["prefix"]) / len(batch["ids"]),
                sum(batch["packet"]["counts"]) / len(batch["ids"]),
            ),
        )
        self.pending["bootstrap"] = self.pending["fill"]
        packet = dict(batch["packet"], release_slots=self.release_slots)
        if self.rank == 0:
            self.future = self.client.submit(packet, batch["tensors"])
        self.release_slots = []
        self.verified = False
        return True

    def verify(self):
        if self.pending is None or self.verified or self.pending["fill"]:
            return False
        batch, pending = self.batch, self.pending
        if batch["ids"] != pending["ids"]:
            raise RuntimeError("request set changed during draft/verify overlap")
        window = self.args.block_size
        rows, scores, survivals, available, used_windows = [], [], [], [], []
        for slot, anchor in zip(batch["ids"], pending["bonus"]):
            candidate = self.windows.get(slot)
            if candidate is not None and candidate.tokens[0] != anchor:
                candidate = None
                self.windows.pop(slot, None)
            if candidate is None:
                rows.append(padded([anchor], window, 0))
                scores.append(padded((), window - 1, 0.0))
                available.append(1)
                used_windows.append(CandidateWindow((anchor,), ()))
                survivals.append(padded((), window - 1, 0.0))
            else:
                rows.append(padded(candidate.tokens, window, 0))
                scores.append(padded(candidate.confidence, window - 1, 0.0))
                available.append(len(candidate.tokens))
                used_windows.append(candidate)
                survivals.append(
                    padded(
                        self.acceptance.survival(candidate)
                        if self.rank == 0
                        else candidate.confidence,
                        window - 1,
                        0.0,
                    )
                )
        batch["output_limits"] = [self.members[slot]["limit"] for slot in batch["ids"]]
        limits = [
            min(n, self.verify_cap, limit - len(output))
            for n, limit, output in zip(
                available, batch["output_limits"], batch["output"]
            )
        ]
        if any(n < 1 for n in limits):
            raise RuntimeError("finished request reached verifier")
        decision = None
        if self.rank == 0:
            peer = pending["geometry"]
            if pending["bootstrap"]:
                # Price a steady decode step, not the initial prompt ingestion.
                peer = (
                    *peer[:2],
                    self.cost.profile.get("overlap_committed", min(4, window)),
                )
            decision = self.cost.select(
                scores,
                limits,
                sum(batch["prefix"]) / len(batch["ids"]),
                peer,
                survival=survivals,
                objective="period",
                overhead_ms=self.overhead_ms,
            )
        decision = shared(decision, self.rank)
        pending["unblocked_draft_ms"] = decision["estimated_unblocked_draft_ms"]
        keep = decision["keep"]
        candidates = torch.tensor(rows, device=self.executor.device, dtype=torch.int64)
        result = self.executor.verify(batch, keep, candidates)
        self.verified_inputs = {}
        for i, (slot, n, kept, eligible) in enumerate(
            zip(
                batch["ids"],
                result["per_request_commits"],
                result["per_request_keep"],
                limits,
            )
        ):
            request = self.members[slot]
            raw_available = min(
                available[i], request["limit"] - pending["output_lengths"][i]
            )
            self.record_verify(request, n, kept, eligible, raw_available)
            self.stats["available_positions"] += raw_available
            self.stats["schedulable_positions"] += eligible
            self.stats["verify_positions"] += kept
            if self.rank == 0:
                self.acceptance.observe(used_windows[i], kept, n)
            self.stats["actual_commits"] += n
            generated = batch["output"][i][pending["output_lengths"][i] :]
            if len(generated) != n:
                raise RuntimeError("target output/committed input count differs")
            inputs = [pending["bonus"][i]] + generated[:-1]
            self.verified_inputs[slot] = (inputs, generated[-1])
            old = self.windows.get(slot)
            aligned = old.advance(inputs, generated[-1]) if old else None
            if aligned:
                self.windows[slot] = aligned
                self.stats["old_reused"] += 1
            else:
                self.windows.pop(slot, None)
        stop_at_eos(self.members, batch, pending["output_lengths"], self.eos_token_ids)
        self.stats["steps"] += 1
        self.stats["buffered_requests"] += sum(n > 1 for n in available)
        self.stats["anchor_only_requests"] += sum(n == 1 for n in available)
        self.stats["verify_wall_ms"] += result["verify_wall_ms"]
        pending["verify_start_ns"] = result["verify_start_ns"]
        pending["verify_end_ns"] = result["verify_end_ns"]
        if self.rank == 0:
            self.stats["last_decision"] = decision
            reasons = self.stats["budget_reasons"]
            reasons[decision["reason"]] = reasons.get(decision["reason"], 0) + 1
            self.stats["predicted_verify_ms"] += decision["estimated_verify_ms"]
            self.stats["predicted_draft_ms"] += decision["estimated_draft_ms"]
            self.stats["predicted_period_ms"] += decision["estimated_period_ms"]
            self.stats["max_request_keep"] = max(
                self.stats["max_request_keep"], max(keep)
            )
            self.stats["predicted_commits"] += decision["expected_mat"] * len(
                batch["ids"]
            )
            self.cost.observe(
                "verify",
                len(batch["ids"]),
                sum(pending["prefixes"]) / len(batch["ids"]),
                result["verify_graph_tokens"] / len(batch["ids"]),
                result["verify_wall_ms"],
            )
        self.emit_tokens(batch)
        self.verified = True
        return True

    def accept_ready(self, payload):
        if payload is None:
            return False
        if self.pending is None or (not self.verified and not self.pending["fill"]):
            raise RuntimeError("draft result arrived without matching target step")
        response, rows = payload
        pending = self.pending
        filling = pending["fill"]
        if len(rows) != len(pending["ids"]) or len(response["confidence"]) != len(rows):
            raise RuntimeError("draft result has incorrect request count")
        for i, slot in enumerate(pending["ids"]):
            row, confidence = rows[i], response["confidence"][i]
            if len(row) != self.args.block_size or row[0] != pending["bonus"][i]:
                raise RuntimeError("draft result has incorrect candidate window")
            fresh = CandidateWindow(tuple(row), tuple(confidence))
            self.drafted.add(slot)
            if filling:
                self.windows[slot] = fresh
                continue
            inputs, bonus = self.verified_inputs[slot]
            aligned = fresh.advance(inputs, bonus)
            if aligned is None:
                self.stats["fresh_exhausted"] += 1
            else:
                self.stats["fresh_reused"] += 1
                self.stats["fresh_repaired"] += int(aligned.repaired)
                # Prefer the most recent context over an older, longer tail.
                self.windows[slot] = aligned
        draft_ms = (
            response["target_rpc_end_ns"] - response["target_rpc_start_ns"]
        ) / 1e6
        self.stats["draft_rpc_ms"] += draft_ms
        if filling:
            self.stats["fill_steps"] += 1
            self.stats["fill_draft_ms"] += draft_ms
            pending["fill"] = False
            self.verify()
            self.note_rpc_window(0, 0, 0, 0)
        else:
            self.note_rpc_window(
                pending["verify_start_ns"],
                pending["verify_end_ns"],
                response["target_rpc_start_ns"],
                response["target_rpc_end_ns"],
            )
        # The actual RPC includes target-induced receive waits. Charge only time
        # outside max(actual verify, independent D) as residual cycle overhead.
        cycle_ms = (time.monotonic_ns() - pending["started_ns"]) / 1e6
        self.stats["cycle_wall_ms"] += cycle_ms
        if not filling:
            verify_ms = (pending["verify_end_ns"] - pending["verify_start_ns"]) / 1e6
            self.charge_overhead(
                max(0.0, cycle_ms - max(verify_ms, pending["unblocked_draft_ms"]))
            )
        self.batch = self.release_finished(self.batch)
        self.pending = None
        self.future = None
        self.verified = False
        self.verified_inputs = {}
        return True
