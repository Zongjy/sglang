"""SBO-spectre roll-forward using autoregressive or multi-anchor DFlash drafters.

While the target verifies a spine, the drafter predicts AFTER its last token.
Full acceptance and a matching predicted bonus retain the continuation;
otherwise the ordinary/parallel recovery policy repairs the request.
"""

import math
import time

import torch

from .dcut import CostModel
from .sbo import CandidateWindow, SingleBatchScheduler, padded
from .scheduler import select_batch, shared, stop_at_eos
from .sbo_spectre_draft import sbo_spectre_packet


def retry_threshold(value):
    """CLI value: 'auto' or a finite failure ratio in [0, 1]."""
    if value == "auto":
        return None
    ratio = float(value)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("SBO-spectre retry ratio must be auto or a number in [0, 1]")
    return ratio


def critical_fallback_ratio(draft_ms, verify_ms, accepted_length, parallel_draft_ms=None):
    """SBO-spectre recovery threshold (SPECTRE Eq. 3) with a measured block cost.

    Compare L/(D+V) with [r+(1-r)*L]/max(P,V), where P is pre-draft
    cost and defaults to D. This reduces to the paper's threshold when
    P=D<=V, and also charges a slower drafter or spine repair. L<=1
    cannot amortize serial refresh, so keep making AR progress in parallel.
    """
    parallel_draft_ms = draft_ms if parallel_draft_ms is None else parallel_draft_ms
    if any(not math.isfinite(x) or x < 0 for x in (draft_ms, verify_ms, parallel_draft_ms)):
        raise ValueError("invalid SBO-spectre stage cost")
    if not math.isfinite(accepted_length) or accepted_length < 1:
        raise ValueError("invalid SBO-spectre accepted length")
    if accepted_length <= 1 or draft_ms + verify_ms == 0:
        return 1.0
    return max(0.0, min(
        1.0,
        accepted_length
        * (draft_ms + verify_ms - max(parallel_draft_ms, verify_ms))
        / ((draft_ms + verify_ms) * (accepted_length - 1)),
    ))


class SboSpectreScheduler(SingleBatchScheduler):
    def __init__(self, executor, client, args, rank, events, profile=None):
        super().__init__(executor, client, args, rank, events)
        if args.dcut not in ("off", "auto"):
            raise ValueError("SBO-spectre supports D-Cut off or auto")
        self.verify_cap = args.block_size
        self.draft_algorithm = getattr(args, "draft_algorithm", "dflash")
        self.draft_semantics = "featureless_anchor_rollforward" if self.draft_algorithm == "dflash" else "ar_rollforward"
        self.retry_ratio = args.sbo_spectre_retry_fail_ratio
        self.retry_min_count = args.sbo_spectre_retry_min_count
        self.no_draft_ratio = args.sbo_spectre_no_draft_ratio
        self.cost = CostModel(profile) if profile is not None else None
        if (self.retry_ratio is None or args.dcut == "auto") and self.cost is None:
            raise ValueError("automatic SBO-spectre policy requires a cost profile")
        self.accepted_length = float(self.verify_cap)
        self.verify_length = float(self.verify_cap)
        self.overhead_ms = 0.0
        self.round_started_ns = None
        self.round_mode = "parallel"
        self.accepted_all = {}
        self.stats = dict(
            steps=0,
            parallel_steps=0,
            ordinary_steps=0,
            bootstrap_refreshes=0,
            refresh_rpcs=0,
            refreshed_requests=0,
            refresh_wall_ms=0.0,
            buffered_requests=0,
            anchor_only_requests=0,
            batch_ar_steps=0,
            continuation_reused=0,
            rollback_requests=0,
            rejected_requests=0,
            mismatched_continuations=0,
            featureless_anchor_positions=0,
            draft_mask_positions=0,
            draft_query_positions=0,
            draft_graph_rpcs=0,
            draft_plan_host_ms=0.0,
            actual_commits=0,
            verify_positions=0,
            verify_wall_ms=0.0,
            draft_rpc_ms=0.0,
            target_wait_draft_ms=0.0,
            cycle_wall_ms=0.0,
            rpc_verify_overlap_ms=0.0,
            available_positions=0,
            cut_positions=0,
            keep_histogram={},
            auto_steps=0,
            predicted_commits=0.0,
            predicted_period_ms=0.0,
            scheduler_overhead_ms=0.0,
            ar_context_forward_tokens=0,
            ar_recurrent_forward_tokens=0,
            ar_reused_kv_tokens=0,
            target_feature_tokens=0,
            target_feature_received_tokens=0,
            ar_eagle_rollforward_requests=0,
            ar_eagle_target_refresh_requests=0,
        )

    def metrics(self):
        return dict(
            super().metrics(),
            execution_mode="sbo_spectre",
            draft_algorithm=self.draft_algorithm,
            adaptation="dflash_featureless_anchor_rollforward" if self.draft_algorithm == "dflash" else "ar_predraft_rollforward",
            draft_query_width=self.verify_cap + self.args.block_size if self.draft_algorithm == "dflash" else self.args.block_size,
            draft_weights="unchanged",
            draft_attention="causal_anchors_bidirectional_masks" if self.draft_algorithm == "dflash" else "causal_ar",
            eagle_feature_policy=getattr(self.args, "sbo_spectre_eagle_feature_policy", "rollback") if self.draft_algorithm == "eagle3" else None,
            verify_cap=self.verify_cap,
            dcut=self.args.dcut,
            auto_objective="max_mat_per_period" if self.args.dcut == "auto" else None,
            confidence_basis="draft_softmax_prefix_product",
            retry_fail_ratio=self.retry_ratio,
            retry_min_batch_size=self.retry_min_count,
            no_draft_ratio=self.no_draft_ratio,
            accepted_length_estimate=self.accepted_length,
            verify_length_estimate=self.verify_length,
            cost_profile=self.cost.profile if self.cost else None,
        )

    def _decision(self, batch, missing):
        bs = len(batch["ids"])
        context = sum(batch["prefix"]) / bs
        decision = dict(failed=len(missing), batch_size=bs, ratio=len(missing) / bs)
        if self.retry_ratio is None:
            committed = sum(batch["packet"]["counts"]) / bs
            draft_ms = self.cost.predict("draft", bs, context, committed)
            # Cut-auto's measured verification length also informs recovery;
            # charging every cut as a full block biases the ordinary/AR choice.
            positions = self.cost.executed_positions(math.ceil(bs * self.verify_length))
            verify_ms = self.cost.predict("verify", bs, context, positions / bs)
            threshold = critical_fallback_ratio(
                draft_ms, verify_ms, self.accepted_length,
                self.cost.predict("overlap_draft", bs, context, self.verify_length)
                if self.draft_algorithm != "dflash" else None,
            )
            decision.update(draft_ms=draft_ms, verify_ms=verify_ms)
        else:
            threshold = self.retry_ratio
        # Match the reference implementation: its min-count guard is a batch
        # size guard (bs > min_count), despite the original CLI help wording.
        decision.update(
            threshold=threshold,
            ordinary=bool(missing)
            and bs > self.retry_min_count
            and len(missing) / bs > threshold,
        )
        return decision

    def dispatch(self):
        if self.pending is not None or self.batch is None:
            return False
        self.batch = self.release_finished(self.batch)
        if self.batch is None:
            self.round_started_ns = None
            self.round_mode = "parallel"
            return False
        batch = self.batch
        anchors = batch["bonus"].cpu().tolist()
        missing = []
        for i, (slot, anchor) in enumerate(zip(batch["ids"], anchors)):
            window = self.windows.get(slot)
            if window is None or window.tokens[0] != anchor:
                self.windows.pop(slot, None)
                missing.append(i)
        decision = self._decision(batch, missing) if self.rank == 0 else None
        decision = shared(decision, self.rank)
        self.stats["last_decision"] = decision
        bootstrap = not any(slot in self.drafted for slot in batch["ids"])
        refresh = bool(missing) and (bootstrap or decision["ordinary"])
        if self.round_started_ns is None:
            self.round_started_ns = time.monotonic_ns()
        if refresh:
            selected = select_batch(batch, missing)
            self.round_mode = "ordinary"
            self.stats["bootstrap_refreshes"] += int(bootstrap)
        else:
            selected = batch
        batch_ar = (
            not refresh and len(missing) / len(batch["ids"]) > self.no_draft_ratio
        )
        overlap_started_ns = time.monotonic_ns()
        budget = None
        if refresh:
            spines = [[b] for b in selected["bonus"].cpu().tolist()]
            available = [1] * len(spines)
        else:
            rows, scores, available, limits = [], [], [], []
            for i, slot in enumerate(batch["ids"]):
                window = self.windows.get(slot)
                row = list(window.tokens) if window else [anchors[i]]
                remaining = self.members[slot]["limit"] - len(batch["output"][i])
                count = min(len(row), self.verify_cap, remaining)
                if count < 1:
                    raise RuntimeError("finished request reached SBO-spectre verifier")
                rows.append(row)
                scores.append(
                    padded(
                        window.confidence if window else (),
                        self.verify_cap - 1,
                        0.0,
                    )
                )
                limits.append(1 if batch_ar else count)
                available.append(min(len(row), remaining))
            # Select once, before launching the RPC. Both devices must use
            # exactly this prefix, including ragged cuts and final-token caps.
            if self.args.dcut == "auto":
                if self.rank == 0:
                    bs = len(batch["ids"])
                    context = sum(batch["prefix"]) / bs
                    budget = self.cost.select(
                        scores,
                        limits,
                        context,
                        (bs, context, sum(batch["packet"]["counts"]) / bs),
                        objective="period",
                        overhead_ms=self.overhead_ms,
                    )
                budget = shared(budget, self.rank)
                limits = budget["keep"]
                self.stats["last_budget"] = budget
            spines = [row[:count] for row, count in zip(rows, limits)]
        keep = [len(row) for row in spines]
        self.pending = dict(
            phase="refresh" if refresh else "overlap",
            ids=list(selected["ids"]),
            bonus=selected["bonus"].cpu().tolist(),
            prefixes=list(selected["prefix"]),
            output_lengths=[len(x) for x in selected["output"]],
            geometry=(
                len(selected["ids"]),
                sum(selected["prefix"]) / len(selected["ids"]),
                sum(selected["packet"]["counts"]) / len(selected["ids"]),
            ),
            mode=self.round_mode,
            batch_ar=batch_ar,
            spines=spines,
            keep=keep,
            available=available,
            budget=budget,
            overlap_started_ns=overlap_started_ns,
        )
        packet = dict(selected["packet"], release_slots=self.release_slots)
        if self.rank == 0:
            anchor_tokens = torch.tensor(
                [padded(row, self.verify_cap, 0) for row in spines],
                device=self.executor.device,
                dtype=torch.int64,
            )
            packet, tensors = sbo_spectre_packet(
                packet, selected["tensors"], anchor_tokens, keep, self.pending["phase"]
            )
            self.future = self.client.submit(packet, tensors)
        if self.draft_algorithm == "dflash":
            self.stats["featureless_anchor_positions"] += sum(keep)
            self.stats["draft_mask_positions"] += len(keep) * self.args.block_size
        self.release_slots = []
        self.verified = False
        return True

    def verify(self):
        pending = self.pending
        if pending is None or pending["phase"] != "overlap" or self.verified:
            return False
        batch = self.batch
        if batch["ids"] != pending["ids"]:
            raise RuntimeError("request set changed during SBO-spectre overlap")
        keep, available = pending["keep"], pending["available"]
        self.stats["available_positions"] += sum(available)
        for count in keep:
            histogram = self.stats["keep_histogram"]
            histogram[str(count)] = histogram.get(str(count), 0) + 1
        if pending["budget"] is not None:
            budget = pending["budget"]
            self.stats["cut_positions"] += (
                budget["candidate_count"] + len(keep) - 1 - sum(keep)
            )
            self.stats["auto_steps"] += 1
            self.stats["predicted_commits"] += budget["expected_mat"] * len(keep)
            self.stats["predicted_period_ms"] += budget["estimated_period_ms"]
        batch["output_limits"] = [self.members[s]["limit"] for s in batch["ids"]]
        # Verify exactly the feature-less spine already sent to the drafter.
        rows = [padded(row, self.args.block_size, 0) for row in pending["spines"]]
        result = self.executor.verify(
            batch,
            keep,
            torch.tensor(rows, device=self.executor.device, dtype=torch.int64),
        )
        self.verified_inputs, self.accepted_all = {}, {}
        spec_commits, spec_requests, spec_positions = 0, 0, 0
        for i, slot in enumerate(batch["ids"]):
            n, kept = result["per_request_commits"][i], result["per_request_keep"][i]
            request = self.members[slot]
            self.record_verify(
                request, n, kept, min(self.verify_cap, available[i]), available[i]
            )
            generated = batch["output"][i][pending["output_lengths"][i] :]
            if len(generated) != n:
                raise RuntimeError("SBO-spectre output/commit count differs")
            self.verified_inputs[slot] = (
                [pending["bonus"][i]] + generated[:-1],
                generated[-1],
            )
            self.accepted_all[slot] = n == kept
            self.stats["actual_commits"] += n
            self.stats["verify_positions"] += kept
            self.stats["buffered_requests"] += int(kept > 1)
            self.stats["anchor_only_requests"] += int(kept == 1)
            if kept > 1:
                spec_commits += n
                spec_requests += 1
                spec_positions += kept
        if spec_requests:
            observed = spec_commits / spec_requests
            self.accepted_length = 0.9 * self.accepted_length + 0.1 * observed
            self.verify_length = (
                0.9 * self.verify_length + 0.1 * spec_positions / spec_requests
            )
        stop_at_eos(self.members, batch, pending["output_lengths"], self.eos_token_ids)
        self.stats["steps"] += 1
        self.stats[pending["mode"] + "_steps"] += 1
        self.stats["batch_ar_steps"] += int(pending["batch_ar"])
        self.stats["verify_wall_ms"] += result["verify_wall_ms"]
        pending["verify_start_ns"] = result["verify_start_ns"]
        pending["verify_end_ns"] = result["verify_end_ns"]
        if self.rank == 0 and self.cost:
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
        pending = self.pending
        if pending is None or (pending["phase"] == "overlap" and not self.verified):
            raise RuntimeError("draft result arrived without matching SBO-spectre step")
        response, rows = payload
        if response.get("draft_semantics") != self.draft_semantics:
            raise RuntimeError("SBO-spectre requires the multi-anchor roll-forward drafter" if self.draft_algorithm == "dflash" else "SBO-spectre requires its AR roll-forward drafter")
        if self.draft_algorithm != "dflash" and response.get("draft_algorithm") != self.draft_algorithm:
            raise RuntimeError("SBO-spectre drafter algorithm differs from the requested backend")
        if response.get("anchor_lens") != pending["keep"]:
            raise RuntimeError("SBO-spectre draft used a different verification spine")
        if len(rows) != len(pending["ids"]) or len(response["confidence"]) != len(rows):
            raise RuntimeError("SBO-spectre draft result has incorrect request count")
        for i, slot in enumerate(pending["ids"]):
            row = rows[i]
            if len(row) != self.args.block_size:
                raise RuntimeError(
                    "SBO-spectre draft result has incorrect candidate window"
                )
            candidate = CandidateWindow(tuple(row), tuple(response["confidence"][i]))
            self.drafted.add(slot)
            if pending["phase"] == "refresh":
                if row[0] != pending["bonus"][i]:
                    raise RuntimeError("SBO-spectre refresh changed the committed bonus")
                self.windows[slot] = candidate
                continue
            inputs, bonus = self.verified_inputs[slot]
            valid = (
                self.accepted_all[slot]
                and inputs == pending["spines"][i]
                and row[0] == bonus
            )
            if not self.accepted_all[slot]:
                self.stats["rejected_requests"] += 1
            elif not valid:
                self.stats["mismatched_continuations"] += 1
            if not valid:
                self.windows.pop(slot, None)
                self.stats["rollback_requests"] += 1
            else:
                # The entire block is beyond the verified spine. Nothing is
                # rebased or sliced away: row[0] is the matched next bonus.
                self.windows[slot] = candidate
                self.stats["continuation_reused"] += 1
        draft_ms = (
            response["target_rpc_end_ns"] - response["target_rpc_start_ns"]
        ) / 1e6
        self.stats["draft_rpc_ms"] += draft_ms
        self.stats["draft_query_positions"] += response.get("draft_query_positions", 0)
        self.stats["draft_graph_rpcs"] += int(response.get("draft_graph", False))
        self.stats["draft_plan_host_ms"] += response.get("draft_plan_host_ms", 0.0)
        for name in ("ar_context_forward_tokens", "ar_recurrent_forward_tokens", "ar_reused_kv_tokens", "target_feature_tokens", "target_feature_received_tokens", "ar_eagle_rollforward_requests", "ar_eagle_target_refresh_requests"):
            self.stats[name] += response.get(name, 0)
        if pending["phase"] == "refresh":
            self.stats["refresh_rpcs"] += 1
            self.stats["refreshed_requests"] += len(rows)
            self.stats["refresh_wall_ms"] += draft_ms
            if self.rank == 0 and self.cost:
                self.cost.observe("draft", *pending["geometry"], draft_ms)
        else:
            if pending["budget"] is not None:
                overlap_cycle_ms = (
                    time.monotonic_ns() - pending["overlap_started_ns"]
                ) / 1e6
                verify_ms = (pending["verify_end_ns"] - pending["verify_start_ns"]) / 1e6
                self.charge_overhead(
                    max(
                        0.0,
                        overlap_cycle_ms
                        - max(verify_ms, pending["budget"]["estimated_unblocked_draft_ms"]),
                    )
                )
            self.note_rpc_window(
                pending["verify_start_ns"],
                pending["verify_end_ns"],
                response["target_rpc_start_ns"],
                response["target_rpc_end_ns"],
            )
            self.stats["cycle_wall_ms"] += (
                time.monotonic_ns() - self.round_started_ns
            ) / 1e6
            self.batch = self.release_finished(self.batch)
            self.round_started_ns = None
            self.round_mode = "parallel"
        self.pending = self.future = None
        self.verified = False
        self.verified_inputs, self.accepted_all = {}, {}
        return True
