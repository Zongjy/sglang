"""Single batch overlap (SBO): verify buffered proposals while refreshing them remotely."""

import time
from collections import deque
from dataclasses import dataclass

import torch

from .acceptance import AcceptanceCalibration
from .dcut import CostModel
from .scheduler import merge_batches, select_batch, shared, stop_at_eos


@dataclass(frozen=True)
class CandidateWindow:
    tokens: tuple[int, ...]
    confidence: tuple[float, ...]
    offset: int = 0
    repaired: bool = False

    def __post_init__(self):
        if not self.tokens or len(self.confidence) != len(self.tokens) - 1:
            raise ValueError("candidate window has inconsistent lengths")

    def advance(self, committed_inputs, next_bonus, *, strict=False):
        """Rebase absolute positions and install the true bonus.

        Vanilla DFlash has no bonus-conditioned head: subsequent token IDs
        remain stale proposals, never committed output. Target must reverify
        them under the new prefix. ``strict`` is only a quality-test control.
        """
        count = len(committed_inputs)
        if count < 1 or count >= len(self.tokens) - 1:
            return None
        matches = (
            self.tokens[:count] == tuple(committed_inputs)
            and self.tokens[count] == next_bonus
        )
        if strict and not matches:
            return None
        return CandidateWindow(
            (next_bonus,) + self.tokens[count + 1 :],
            self.confidence[count:],
            offset=self.offset + count,
            repaired=self.repaired or not matches,
        )


class SingleBatchOverlapScheduler:
    """One full request set, one draft RPC, and one target verify per step."""

    def __init__(self, executor, client, args, rank, events, profile=None):
        if args.dcut != "auto" or profile is None:
            raise ValueError("PSD-SBO requires Cut-auto and a calibrated cost profile")
        self.executor, self.client, self.args, self.rank, self.events = (
            executor,
            client,
            args,
            rank,
            events,
        )
        self.batch = None
        self.free = list(range(executor.request_count))
        self.members = {}
        self.waiting = deque()
        self.cancelled = set()
        self.windows = {}
        self.drafted = set()
        self.future = None
        self.pending = None
        self.verified_inputs = {}
        self.verified = False
        self.release_slots = []
        self.cost = CostModel(profile)
        self.acceptance = AcceptanceCalibration(getattr(args, "acceptance_records", ()))
        # The sampler's own stop set, so a PSD request ends where the sglang
        # engine's would; only requests that did not ask for ignore_eos use it.
        self.eos_token_ids = frozenset(executor.runner.model_config.hf_eos_token_id)
        # With K<=W//2, even full acceptance leaves W-K>=K positions in the
        # concurrent draft for the next step. An explicit cap permits experiments
        # outside this conservative steady-state bound; exhaustion still uses AR.
        self.verify_cap = getattr(args, "sbo_verify_cap", 0) or args.block_size // 2
        if not 1 <= self.verify_cap <= args.block_size:
            raise ValueError("SBO verify cap must be in [1, block_size]")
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

    def emit(self, event):
        if self.rank == 0:
            self.events.put(event)

    def controls(self, messages):
        for message in messages:
            kind = message["type"]
            if kind == "request":
                self.waiting.append(message)
            elif kind == "cancel":
                if any(
                    r["rid"] == message["rid"] for r in self.members.values()
                ) or any(r["rid"] == message["rid"] for r in self.waiting):
                    self.cancelled.add(message["rid"])
            elif kind == "stop":
                self.stopping = True
            elif kind == "stats":
                self.emit(
                    dict(
                        type="metrics",
                        nonce=message["nonce"],
                        values=dict(
                            self.stats,
                            verify_cap=self.verify_cap,
                            auto_objective="max_mat_per_period",
                            acceptance_calibration=self.acceptance.records(),
                            quality_profile=getattr(self.args, "quality_profile", None),
                            cost_profile=self.cost.profile,
                        ),
                    )
                )
            else:
                raise ValueError(f"unknown engine command: {kind}")

    def emit_tokens(self, batch):
        for i, slot in enumerate(batch["ids"]):
            request = self.members[slot]
            if request["rid"] in self.cancelled:
                continue
            output = batch["output"][i]
            if len(output) > request["limit"]:
                raise RuntimeError("decoder exceeded max_new_tokens")
            count = request["verify_ct"]
            meta = dict(
                completion_tokens=len(output),
                prompt_tokens=len(request["tokens"]),
                spec_verify_ct=count,
                spec_num_correct_drafts=request["correct"],
                spec_accept_length=(
                    (request["correct"] + count) / count if count else None
                ),
                spec_dcut_keep_ratio=(
                    request["kept"] / request["eligible"] if count else None
                ),
                spec_candidate_available_ratio=(
                    request["available"] / (count * self.args.block_size)
                    if count
                    else None
                ),
                finish_reason=(
                    {"type": "length", "length": request["limit"]}
                    if len(output) == request["limit"]
                    else {"type": "stop", "length": len(output)}
                    if request["stopped"]
                    else None
                ),
            )
            self.emit(
                dict(
                    type="tokens",
                    rid=request["rid"],
                    output_ids=list(output),
                    meta_info=meta,
                )
            )

    def release_finished(self, batch):
        keep = []
        for i, slot in enumerate(batch["ids"]):
            request = self.members[slot]
            cancelled = request["rid"] in self.cancelled
            if (
                cancelled
                or request["stopped"]
                or len(batch["output"][i]) >= request["limit"]
            ):
                self.cancelled.discard(request["rid"])
                self.windows.pop(slot, None)
                self.drafted.discard(slot)
                self.executor.release([slot])
                self.release_slots.append(slot)
                del self.members[slot]
                self.free.append(slot)
            else:
                keep.append(i)
        return select_batch(batch, keep)

    def prefill(self):
        if self.pending is not None:
            return False
        self.waiting = deque(r for r in self.waiting if r["rid"] not in self.cancelled)
        self.cancelled.intersection_update(r["rid"] for r in self.members.values())
        if not self.waiting or not self.free:
            return False
        requests, slots = [], []
        total_tokens = 0
        while self.free and self.waiting:
            tokens = self.waiting[0]["tokens"]
            if requests and total_tokens + len(tokens) > 8192:
                break
            slot = self.free.pop(0)
            request = self.waiting.popleft()
            total_tokens += len(tokens)
            request.update(
                verify_ct=0,
                correct=0,
                kept=0,
                eligible=0,
                available=0,
                stopped=False,
            )
            self.members[slot] = request
            requests.append(request)
            slots.append(slot)
        added = self.executor.prefill(slots, [r["tokens"] for r in requests])
        stop_at_eos(self.members, added, [0] * len(added["ids"]), self.eos_token_ids)
        self.emit_tokens(added)
        added = self.release_finished(added)
        if added is not None:
            self.batch = merge_batches(self.batch, added)
        return True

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
                rows.append([anchor] + [0] * (window - 1))
                scores.append([0.0] * (window - 1))
                available.append(1)
                used_windows.append(CandidateWindow((anchor,), ()))
                survivals.append([0.0] * (window - 1))
            else:
                rows.append(
                    list(candidate.tokens) + [0] * (window - len(candidate.tokens))
                )
                scores.append(
                    list(candidate.confidence)
                    + [0.0] * (window - len(candidate.tokens))
                )
                available.append(len(candidate.tokens))
                used_windows.append(candidate)
                survivals.append(
                    (
                        self.acceptance.survival(candidate)
                        if self.rank == 0
                        else list(candidate.confidence)
                    )
                    + [0.0] * (window - len(candidate.tokens))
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
            request["verify_ct"] += 1
            request["correct"] += n - 1
            request["kept"] += kept
            request["eligible"] += eligible
            raw_available = min(
                available[i], request["limit"] - pending["output_lengths"][i]
            )
            request["available"] += raw_available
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
        overlap_ns = (
            0
            if filling
            else max(
                0,
                min(pending["verify_end_ns"], response["target_rpc_end_ns"])
                - max(pending["verify_start_ns"], response["target_rpc_start_ns"]),
            )
        )
        self.stats["rpc_verify_overlap_ms"] = (
            self.stats.get("rpc_verify_overlap_ms", 0.0) + overlap_ns / 1e6
        )
        self.stats["target_wait_draft_ms"] = self.stats.get(
            "target_wait_draft_ms", 0.0
        ) + (
            0
            if filling
            else max(0, response["target_rpc_end_ns"] - pending["verify_end_ns"]) / 1e6
        )
        # The actual RPC includes target-induced receive waits. Charge only time
        # outside max(actual verify, independent D) as residual cycle overhead.
        cycle_ms = (time.monotonic_ns() - pending["started_ns"]) / 1e6
        self.stats["cycle_wall_ms"] += cycle_ms
        if not filling:
            verify_ms = (pending["verify_end_ns"] - pending["verify_start_ns"]) / 1e6
            overhead = max(
                0.0, cycle_ms - max(verify_ms, pending["unblocked_draft_ms"])
            )
            self.stats["scheduler_overhead_ms"] += overhead
            self.overhead_ms = 0.95 * self.overhead_ms + 0.05 * overhead
        self.batch = self.release_finished(self.batch)
        self.pending = None
        self.future = None
        self.verified = False
        self.verified_inputs = {}
        return True
