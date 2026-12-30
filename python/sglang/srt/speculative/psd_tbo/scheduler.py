import os
"""Two-lane online admission, completion, and slot reuse for remote DFlash."""

import queue
import time
from collections import deque
from concurrent.futures import wait
from copy import copy
from functools import partial

import torch
import torch.distributed as dist

from ..dflash_draft_probe import empty_counts
from .calibration import calibrate
from .cuda_graph import execution_config
from .dcut import CostModel
from .draft_cut import JointBudgetAllocator, OnlineDraftCutController
from .target_executor import TargetExecutor
from .tail_merge import (
    TailLane,
    choose_serial_vs_tbo,
    choose_tail_merge,
    plan_lane_rebalance,
)
from .transport import MAX_PACKET_BYTES, tensor_bytes


def packet_bytes(batch):
    if batch is None:
        return 0
    return tensor_bytes(batch["tensors"])


def observe_rpc(stats, response, packet, elapsed_ms):
    phase = "prefill" if any(start == 0 for start in packet["starts"]) else "decode"
    row = stats["rpc_io"][phase]
    row["calls"] += 1
    row["rpc_ms"] += elapsed_ms
    row["rpc_max_ms"] = max(row["rpc_max_ms"], elapsed_ms)
    for key in ("upload_bytes", "download_bytes"):
        row[key] += response.get(key, 0)
    for key, value in response.get("rpc_profile", {}).items():
        if key in ("upload_ms", "draft_process_ms", "download_ms") and value is not None:
            row[key] += value
            row[key + "_samples"] += 1


def rpc_io_metrics(stats):
    result = {}
    for phase, row in stats["rpc_io"].items():
        out = dict(row)
        out["mean_rpc_ms"] = row["rpc_ms"] / row["calls"] if row["calls"] else None
        out["mean_upload_mib"] = row["upload_bytes"] / row["calls"] / 1024**2 if row["calls"] else None
        for key in ("upload_ms", "draft_process_ms", "download_ms"):
            count = row[key + "_samples"]
            out["mean_" + key] = row[key] / count if count else None
        result[phase] = out
    return result


def apply_controls(scheduler, messages):
    for message in messages:
        kind = message["type"]
        if kind == "request":
            scheduler.waiting.append(message)
        elif kind == "cancel":
            if any(
                request["rid"] == message["rid"]
                for request in scheduler.members.values()
            ) or any(request["rid"] == message["rid"] for request in scheduler.waiting):
                scheduler.cancelled.add(message["rid"])
        elif kind == "stop":
            scheduler.stopping = True
        elif kind == "stats":
            scheduler.emit(
                dict(type="metrics", nonce=message["nonce"], values=scheduler.metrics())
            )
        elif kind == "reset_metrics":
            scheduler.emit(dict(
                type="metrics", nonce=message["nonce"],
                values=dict(updated=scheduler.reset_metrics()),
            ))
        else:
            raise ValueError(f"unknown engine command: {kind}")


def shared(value, rank):
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return value
    values = [value if rank == 0 else None]
    dist.broadcast_object_list(values, src=0, group=group.cpu_group)
    return values[0]


def stop_at_eos(members, batch, starts, eos_token_ids):
    """Truncate EOS-stopping requests at their first committed EOS token.

    `starts[i]` is the index this step's committed tokens begin at. The slot is
    released in the same step, so the truncated KV tail is never read again.
    """
    discarded = 0
    for i, start in enumerate(starts):
        request = members[batch["ids"][i]]
        if request["stopped"] or request["ignore_eos"]:
            continue
        output = batch["output"][i]
        for index in range(start, len(output)):
            if output[index] in eos_token_ids:
                discarded += len(output) - index - 1
                batch["output"][i] = output[: index + 1]
                request["stopped"] = True
                break
    return discarded


def select_batch(batch, indices):
    """Select requests and their variable-length committed feature segments."""
    if not indices:
        return None
    packet = batch["packet"]
    n = len(batch["ids"])
    if len(indices) == n and all(indices[i] == i for i in range(n)):
        # Fast path: keep all requests in order without pageable H2D list indexing
        # (which implicitly synchronizes with the default CUDA stream) or split+cat.
        bonus = batch["bonus"].contiguous().clone()
        tensors = {
            "features": batch["tensors"]["features"].contiguous().clone(),
            "bonus": bonus,
        }
        if "tokens" in batch["tensors"]:
            tensors["tokens"] = batch["tensors"]["tokens"].contiguous().clone()
        return dict(
            ids=list(batch["ids"]),
            prefix=list(batch["prefix"]),
            bonus=bonus,
            output=list(batch["output"]),
            packet=dict(
                packet,
                request_ids=list(batch["ids"]),
                starts=list(packet["starts"]),
                counts=list(packet["counts"]),
            ),
            tensors=tensors,
        )
    chunks = torch.split(batch["tensors"]["features"], packet["counts"])
    if batch["bonus"].is_cuda:
        idx_tensor = torch.tensor(indices, dtype=torch.int64, pin_memory=True).to(
            batch["bonus"].device, non_blocking=True
        )
        bonus = batch["bonus"].index_select(0, idx_tensor).contiguous()
    else:
        bonus = batch["bonus"][indices].contiguous()
    token_chunks = (
        torch.split(batch["tensors"]["tokens"], packet["counts"])
        if "tokens" in batch["tensors"]
        else None
    )
    return dict(
        ids=[batch["ids"][i] for i in indices],
        prefix=[batch["prefix"][i] for i in indices],
        bonus=bonus,
        output=[batch["output"][i] for i in indices],
        packet=dict(
            packet,
            request_ids=[batch["ids"][i] for i in indices],
            starts=[packet["starts"][i] for i in indices],
            counts=[packet["counts"][i] for i in indices],
        ),
        tensors={
            "features": torch.cat([chunks[i] for i in indices]).contiguous(),
            "bonus": bonus,
            **(
                {"tokens": torch.cat([token_chunks[i] for i in indices]).contiguous()}
                if token_chunks is not None
                else {}
            ),
        },
    )


def merge_batches(left, right):
    if left is None:
        result = right
    else:
        bonus = torch.cat([left["bonus"], right["bonus"]])
        result = dict(
            ids=left["ids"] + right["ids"],
            prefix=left["prefix"] + right["prefix"],
            bonus=bonus,
            output=left["output"] + right["output"],
            packet=dict(
                left["packet"],
                request_ids=left["ids"] + right["ids"],
                starts=left["packet"]["starts"] + right["packet"]["starts"],
                counts=left["packet"]["counts"] + right["packet"]["counts"],
            ),
            tensors={
                "features": torch.cat(
                    [left["tensors"]["features"], right["tensors"]["features"]]
                ),
                "bonus": bonus,
                **(
                    {
                        "tokens": torch.cat(
                            [left["tensors"]["tokens"], right["tensors"]["tokens"]]
                        )
                    }
                    if "tokens" in left["tensors"]
                    else {}
                ),
            },
        )
    return result


class TwoMicroBatchScheduler:
    def __init__(self, executor, client, args, rank, events, profile=None):
        if getattr(args, "verify_cut", "off") not in ("off", "auto"):
            raise ValueError("D-Cut mode must be off or auto")
        self.executor, self.client, self.args, self.rank, self.events = (
            executor,
            client,
            args,
            rank,
            events,
        )
        self.pending_packet_bytes = args.pending_packet_mib * 1024**2
        self.prefill_token_budget = args.prefill_token_budget
        lane_count = 2
        self.batches = [None] * lane_count
        self.ready = [None] * lane_count
        dc_algo = os.environ.get("SGLANG_PSD_DRAFT_CUT_ALGO", "v2_online").strip().lower()
        if rank == 0 and getattr(args, "draft_cut", "off") == "on":
            self.draft_cut = (
                JointBudgetAllocator(args.block_size, rho=0.9)
                if dc_algo == "probe"
                else OnlineDraftCutController(args.block_size, hist_t=4)
            )
        else:
            self.draft_cut = None
        self._last_draft_plan = [None] * lane_count
        self._pending_probe_meta = [None] * lane_count
        split = (executor.request_count + lane_count - 1) // lane_count
        self.free = [list(range(i * split, min((i + 1) * split, executor.request_count)))
                     for i in range(lane_count)]
        self._tail_slot_width = split
        self.members = {}
        allocator = getattr(executor.runner, "token_to_kv_pool_allocator", None)
        self.kv_token_capacity = (
            int(allocator.available_size()) if allocator is not None else None
        )
        self.kv_reservations = {}
        self.kv_reserved_tokens = 0
        self.peak_kv_reserved_tokens = 0
        self.peak_active_requests = 0
        self.waiting = deque()
        self.cancelled = set()
        self.async_overlap = getattr(args, "async_overlap", None)
        # Both auxiliary scheduling modes support the same tail policy.
        self.tail_merge_enabled = self.async_overlap is not None
        self.aux_gate = None
        self.deferred_handoff = None
        self.handoff_stream = torch.cuda.Stream(device=executor.device) if self.async_overlap == "on" else None
        self.pending_lane = None
        self.future = None
        self.turn = 0
        self.cost = CostModel(profile) if profile else None
        # The sampler's own stop set, so a PSD request ends where the sglang
        # engine's would; only requests that did not ask for ignore_eos use it.
        self.eos_token_ids = frozenset(executor.runner.model_config.hf_eos_token_id)
        self.pending_had_prefill = False
        self.partial_prompt = None
        self.prefill_admission = None
        from .admission import build_min_free_slots_delayer

        spec_algo = getattr(getattr(executor, "runner", None), "spec_algorithm", None)
        caps = getattr(executor, "capabilities", None)
        if spec_algo is not None and hasattr(spec_algo, "is_dflash_family"):
            is_dflash_family = bool(spec_algo.is_dflash_family())
        elif caps is not None and hasattr(caps, "is_dflash_family"):
            is_dflash_family = bool(caps.is_dflash_family())
        else:
            is_dflash_family = getattr(args, "draft_algorithm", "dflash") in (
                "dflash",
                "dflash2",
                "dspark",
            )
        self.min_free_slots_delay, self.min_free_slots_delayer = (
            build_min_free_slots_delayer(
                getattr(args, "min_free_slots_delay", None),
                min(args.microbatch, self._tail_slot_width),
                is_dflash_family=is_dflash_family,
            )
        )
        self.pending_choices = []
        self.pending_verifies = []
        self.release_slots = []
        self.stopping = False
        self.confidence_source = None
        self.kv_offload = None
        if getattr(args, "target_kv_offload_fraction", 0.):
            self.kv_offload = executor.enable_kv_offload(args.target_kv_offload_fraction)
        self.reset_metrics()
        self.includes_warmup = True

    def reset_metrics(self):
        """Clear counters only after draining; preserve learned cost scales and KV pools."""
        if (self.members or self.waiting or self.future is not None
                or self.pending_lane is not None or any(b is not None for b in self.batches)
                or any(b is not None for b in self.ready)):
            return False
        if getattr(self, "kv_offload", None) is not None:
            self.kv_offload.reset_metrics()
        if hasattr(self.executor, "peak_resident_tokens"):
            self.executor.peak_resident_tokens = sum(self.executor.allocation_lengths)
        self.stats = dict(
            cut_select_wall_ms=0.0,
            aux_exposed_steps=0,
            aux_draft_wait_ms=0.0,
            aux_target_wait_ms=0.0,
            aux_staged_steps=0,
            aux_deferred_handoffs=0,
            cut_plan_async_steps=0,
            cut_plan_async_ms=0.0,
            cut_plan_verify_overlap_ms=0.0,
            feedback_boosted_rounds=0,
            feedback_candidate_rounds=0,
            feedback_extra_positions=0,
            feedback_extra_commits=0,
            feedback_donated_positions=0,
            feedback_donor_lost_commits=0,
            goodput_candidate_rounds=0,
            goodput_admitted_rounds=0,
            goodput_released_rounds=0,
            goodput_abandoned_rounds=0,
            goodput_extra_positions=0,
            goodput_donated_positions=0,
            goodput_extra_commits=0.0,
            goodput_donor_lost_commits=0.0,
            goodput_unspent_positions=0,
            goodput_rescued_finished_ct=0,
            goodput_rescued_flip_ct=0,
            boundary_accept_rounds=0,
            oracle_extra_commits=0,
            selected_verify_below_draft_steps=0,
            lane_stats={str(i): dict(verify_steps=0, request_rounds=0, commits=0,
                                    verify_ms=0.0, draft_rpc_ms=0.0, draft_calls=0)
                        for i in range(len(self.batches))},
            predicted_commits=0.0,
            predicted_verify_ms=0.0,
            verify_prediction_abs_error_ms=0.0,
            cut_reason_histogram={},
            steps=0,
            request_verify_rounds=0,
            verify_wall_ms=0.0,
            draft_rpc_ms=0.0,
            actual_commits=0,
            eos_discarded_tokens=0,
            verify_positions=0,
            verify_graph_tokens=0,
            target_cuda_graph_steps=0,
            keep_histogram={},
            cut_steps=0,
            trimmed_verify_positions=0,
            eligible_verify_positions=0,
            draft_lane_calls={str(i): 0 for i in range(len(self.batches))},
            draft_rpc_wall_overlap_steps=0,
            draft_rpc_wall_overlap_ms=0.0,
            draft_cut_counts=empty_counts(),
            draft_cut_actions={},
            verify_batch_histogram={},
            active_seconds_by_count={},
            kv_admission_blocked_checks=0,
            packet_budget_dispatches=0,
            peak_draft_packet_bytes=0,
            prefill_copy_bytes_avoided=0,
            prefill_batches=0,
            prefill_max_chunk_tokens=0,
            prefill_continuations=0,
            rpc_io={phase: dict(calls=0, rpc_ms=0., rpc_max_ms=0.,
                               upload_bytes=0, download_bytes=0,
                               upload_ms=0., upload_ms_samples=0,
                               draft_process_ms=0., draft_process_ms_samples=0,
                               download_ms=0., download_ms_samples=0)
                    for phase in ("prefill", "decode")},
        )
        if getattr(self, "tail_merge_enabled", False):
            self._tail_merge_state = "paired"
            self._tail_merge_armed = False
            self._tail_merge_last_sizes = None
            self._tail_pending_rpc = None
            self._tail_paired_rpc = [None, None]
            self._tail_merge_choice = None
            self._rebalance_cooldown = 0
            self._rebalance_plan = None
            self.stats["tail_merge"] = dict(
                merges=0, restores=0, rebalances=0, last_merge=None
            )
        self.activity_time = time.monotonic()
        self.peak_active_requests = 0
        self.peak_kv_reserved_tokens = 0
        self.includes_warmup = False
        return True

    def record_activity(self):
        now = time.monotonic()
        if self.members:
            key = str(len(self.members))
            histogram = self.stats["active_seconds_by_count"]
            histogram[key] = histogram.get(key, 0.0) + now - self.activity_time
        self.activity_time = now

    def lane_order(self):
        return [(self.turn + i) % len(self.batches) for i in range(len(self.batches))]

    def metrics(self):
        self.record_activity()
        activity = self.stats["active_seconds_by_count"]
        busy_seconds = sum(activity.values())
        return dict(
            self.stats,
            async_overlap=getattr(self, "async_overlap", None),
            draft_cut=getattr(self.args, "draft_cut", "off"),
            draft_cut_plan=(
                "bounded" if getattr(self.args, "draft_cut", "off") == "on" else None
            ),
            verify_cut_policy="cut",
            lane_count=len(self.batches),
            verify_cut_objective=(
                "off" if getattr(self.args, "verify_cut", "off") != "auto"
                else ("serial_sum" if os.environ.get("SGLANG_PSD_OBJECTIVE", "").strip().lower() == "serial_sum" else "tbo_period")
            ),
            busy_seconds=busy_seconds,
            mean_active_requests_while_busy=(
                sum(int(n) * seconds for n, seconds in activity.items()) / busy_seconds
                if busy_seconds else None
            ),
            includes_warmup=self.includes_warmup,
            mean_verify_batch_size=(
                self.stats["request_verify_rounds"] / self.stats["steps"]
                if self.stats["steps"] else None
            ),
            execution_mode=self.args.execution_mode,
            execution=execution_config(self.args),
            model=getattr(self.args, "model", None),
            draft_model=getattr(self.args, "draft_model", None),
            block_size=self.args.block_size,
            tree_policy=getattr(self.args, "tree_policy", None),
            overlap_timer="target verify and draft RPC wall interval intersection; includes communication and queueing",
            cut_plan_overlap_timer="async CUT planning intersected with the peer target verify host interval",
            verify_cut=getattr(self.args, "verify_cut", "off"),
            target_tp=getattr(self.args, "target_tp", None),
            draft_tp=1,
            confidence_source=self.confidence_source,
            cost_profile=self.cost.profile if self.cost is not None else None,
            keep_histogram=dict(self.stats["keep_histogram"]),
            kv_token_capacity=self.kv_token_capacity,
            kv_reserved_tokens=self.kv_reserved_tokens,
            physical_kv_reserved_tokens=self.physical_kv_reservation(),
            target_kv_offload=(self.kv_offload.metrics() if self.kv_offload is not None
                               else dict(enabled=False)),
            target_kv_resident_peak_tokens=(self.kv_offload.stats["peak_resident_tokens"]
                                           if self.kv_offload is not None
                                           else self.executor.peak_resident_tokens),
            peak_kv_reserved_tokens=self.peak_kv_reserved_tokens,
            active_requests=len(self.members),
            peak_active_requests=self.peak_active_requests,
            pending_packet_byte_budget=self.pending_packet_bytes,
            prefill_token_budget=self.prefill_token_budget,
            min_free_slots_delay=getattr(self, "min_free_slots_delay", None),
            rpc_io=rpc_io_metrics(self.stats),
            rpc_profiling_enabled=bool(getattr(self.client, "profile_rpc", False)),
            rpc_io_timer="Opt-in CUDA stream phases: upload/download include handoff and "
                         "synchronization; draft_process includes context KV and proposal. "
                         "Phase durations need not sum to host RPC wall time.",
            verify_graph_grid=getattr(self.executor, "verify_graph_grid", lambda: [])(),
            verify_timer="host forward and commit submission; packet completion uses CUDA producer events",
        )

    def emit(self, value):
        if self.rank == 0:
            self.events.put(value)

    def controls(self, messages):
        apply_controls(self, messages)
        if getattr(self, "deferred_handoff", None) and (self.cancelled or self.stopping):
            self.finish_handoff(dispatch=False)

    def accept_ready(self, payload):
        if payload is None:
            return
        lane = self.pending_lane
        response, tokens = payload
        draft_ms = (
            response["target_rpc_end_ns"] - response["target_rpc_start_ns"]
        ) / 1e6
        # Exposed mode deliberately parks the remote worker around replay.
        # Keep the wall time in diagnostics, and train CUT only on actual work.
        draft_wait = response.get("aux_draft_wait_ms", 0.0)
        if draft_wait:
            self.stats["aux_draft_wait_ms"] += draft_wait
        draft_service_ms = max(0.001, draft_ms - draft_wait)
        self.stats["draft_rpc_ms"] += draft_ms
        observe_rpc(self.stats, response, self.batches[lane]["packet"], draft_ms)
        lane_stats = self.stats["lane_stats"][str(lane)]
        lane_stats["draft_rpc_ms"] += draft_ms
        lane_stats["draft_calls"] += 1
        for begin, end in self.pending_verifies:
            overlap_ns = max(
                0,
                min(end, response["target_rpc_end_ns"])
                - max(begin, response["target_rpc_start_ns"]),
            )
            self.stats["draft_rpc_wall_overlap_steps"] += int(overlap_ns > 0)
            self.stats["draft_rpc_wall_overlap_ms"] += overlap_ns / 1e6
        duration = 0.0
        if "cut_decision" in response:
            start, end = response["cut_plan_start_ns"], response["cut_plan_end_ns"]
            duration = (end - start) / 1e6
            self.stats["cut_plan_async_steps"] += 1
            self.stats["cut_plan_async_ms"] += duration
            self.stats["cut_select_wall_ms"] += duration
            self.stats["cut_plan_verify_overlap_ms"] += sum(
                max(0, min(end, stop) - max(start, begin)) / 1e6
                for begin, stop in self.pending_verifies
            )
            if self.cost is not None and self.rank == 0 and hasattr(self.cost, "observe_aux_post"):
                self.cost.observe_aux_post(duration + response.get("stage_verify_ms", 0.0))
        if getattr(self, "_tail_pending_rpc", None) is not None:
            if not self.pending_had_prefill:
                self._tail_paired_rpc[lane] = (
                    self._tail_pending_rpc, draft_service_ms, duration
                )
            self._tail_pending_rpc = None
        self.pending_verifies = []
        choices, self.pending_choices = self.pending_choices, []
        # Always ingest measured draft_head_ms (even when step 1 runs dense!).
        if (
            self.cost is not None
            and self.rank == 0
            and "draft_head_ms" in response
            and hasattr(self.cost, "set_draft_head_ms")
        ):
            self.cost.set_draft_head_ms(response["draft_head_ms"])
        # Update the VC cost model using both dense and cut proposals.
        dense = tuple(response.get("draft_cut_budget", (0, 0))) == (0, 0)
        if (
            isinstance(getattr(self, "draft_cut", None), OnlineDraftCutController)
            and hasattr(self, "_last_draft_plan")
            and "draft_cut_budget" in response
        ):
            p_done, r_done = response["draft_cut_budget"]
            self._last_draft_plan[lane] = (int(p_done), int(r_done))
        probe_meta = None
        if hasattr(self, "_pending_probe_meta"):
            probe_meta = self._pending_probe_meta[lane]
            self._pending_probe_meta[lane] = None
        plan_done = tuple(response.get("draft_cut_budget", (0, 0)))
        can_observe_cut = (
            not dense
            and len(plan_done) == 2
            and bool(getattr(self.cost, "draft_head_ms", None))
        )
        if self.cost is not None and self.rank == 0 and (dense or can_observe_cut):
            pure_decode = all(self.batches[lane]["packet"]["starts"])
            geom = self.draft_geometry(lane)
            saved_head_ms = 0.0
            if can_observe_cut:
                dense_pred = self.cost.predict_draft(*geom)
                cut_pred = self.cost.predict_draft(*geom, draft_plan=plan_done)
                saved_head_ms = max(0.0, dense_pred - cut_pred)
            equiv_dense_ms = draft_service_ms + saved_head_ms
            if pure_decode and not self.pending_had_prefill:
                self.cost.observe("draft", *geom, equiv_dense_ms)
            if (
                dense
                and isinstance(getattr(self, "draft_cut", None), JointBudgetAllocator)
                and probe_meta is not None
                and probe_meta.get("is_probe")
                and "confidence" in response
            ):
                self.draft_cut.observe_dense_probe(
                    response["confidence"],
                    probe_meta["limits"],
                    probe_meta["priors"],
                    bs=probe_meta["bs"],
                    context=probe_meta["context"],
                    committed=probe_meta["committed"],
                    paired=probe_meta["paired"],
                    cost=self.cost,
                    include_aux=(getattr(self, "async_overlap", None) == "on"),
                    probe_reason=probe_meta.get("probe_reason"),
                )
        if isinstance(tokens, torch.Tensor):
            candidates = tokens.to(device=self.executor.device, dtype=torch.int64)
            candidates.record_stream(torch.cuda.current_stream(self.executor.device))
        elif isinstance(tokens, tuple) and len(tokens) == 3 and tokens[0] == "_bin_cand":
            import numpy as np

            arr = np.frombuffer(tokens[1], dtype=np.int32).reshape(tokens[2])
            bs, w = arr.shape
            if torch.device(self.executor.device).type == "cuda":
                pin = getattr(self, "_r1_cand_pin", None)
                if pin is None or pin.shape[0] < bs or pin.shape[1] < w:
                    cap = max(bs, 128)
                    pin = torch.empty((cap, w), dtype=torch.int64, pin_memory=True)
                    self._r1_cand_pin = pin
                    self._r1_cand_ring = [
                        torch.empty((cap, w), dtype=torch.int64, device=self.executor.device)
                        for _ in range(3)
                    ]
                    self._r1_cand_idx = 0
                pin.numpy()[:bs, :w] = arr
                dst = self._r1_cand_ring[self._r1_cand_idx][:bs, :w]
                self._r1_cand_idx = (self._r1_cand_idx + 1) % 3
                dst.copy_(pin[:bs, :w], non_blocking=True)
                candidates = dst
            else:
                candidates = torch.from_numpy(arr.astype(np.int64))
        else:
            candidates = torch.tensor(
                tokens, device=self.executor.device, dtype=torch.int64
            )
        if (
            self.rank != 0
            and "prepared_verify" not in response
            and "cut_decision" in response
            and getattr(self, "async_overlap", None) is not None
            and hasattr(self.executor, "stage_verify")
            and getattr(self.executor, "lane_workspaces", None) is not None
        ):
            response["prepared_verify"] = self.executor.stage_verify(
                lane, candidates, response["cut_decision"]["keep"]
            )
        if "prepared_verify" in response:
            self.stats["aux_staged_steps"] += 1
        self.ready[lane] = response, candidates
        self.pending_lane = None
        self.future = None

    def draft_geometry(self, lane):
        batch = self.batches[lane]
        size = len(batch["ids"])
        return size, sum(batch["prefix"]) / size, sum(batch["packet"]["counts"]) / size

    def _tail_lane(self, lane, peer_size):
        size, context, committed = self.draft_geometry(lane)
        batch = self.batches[lane]
        advancement = verify = 0.0
        remaining = 0
        for slot, output in zip(batch["ids"], batch["output"]):
            request = self.members[slot]
            left = max(0, request["limit"] - len(output))
            rounds = max(1, request["verify_ct"])
            advancement += min(left, 1 + request["correct"] / rounds)
            verify += min(left, max(1, request["kept"] / rounds))
            remaining += left
        sample = self._tail_paired_rpc[lane]
        if sample is not None and sample[0] == (size, peer_size):
            _, rpc_ms, cut_ms = sample
        else:
            rpc_ms, cut_ms = None, 0.0
        row_ratio = (
            self._last_draft_row_ratio[lane]
            if getattr(self, "draft_cut", None) is not None
            and hasattr(self, "_last_draft_row_ratio")
            else 1.0
        )
        aux_ms = (
            getattr(self.cost, "aux_post_ms", 0.0)
            if getattr(self, "async_overlap", None) == "on"
            and getattr(self, "cost", None) is not None
            else 0.0
        )
        return TailLane(
            batch_size=size,
            context=context,
            draft_context_tokens=committed,
            verify_tokens=verify / size,
            expected_advance=advancement,
            remaining_tokens=remaining,
            paired_rpc_ms=rpc_ms,
            cut_ms=cut_ms,
            draft_row_ratio=row_ratio,
            aux_ms=aux_ms,
        )

    def _tail_merge_sizes(self):
        left, right = self.batches
        if left is None or right is None:
            return None
        sizes = len(left["ids"]), len(right["ids"])
        if sum(sizes) > min(self.args.microbatch, self._tail_slot_width):
            return None
        if not all(left["packet"]["starts"]) or not all(right["packet"]["starts"]):
            return None
        if packet_bytes(left) + packet_bytes(right) > MAX_PACKET_BYTES:
            return None
        return sizes

    def _tail_quiescent(self):
        return (
            self.pending_lane is None
            and self.future is None
            and all(ready is None for ready in self.ready)
            and self.deferred_handoff is None
            and self.aux_gate is None
        )

    def _lane_remaining_work(self, lane):
        batch = self.batches[lane]
        if batch is None:
            return []
        work = []
        for idx, (slot, output) in enumerate(zip(batch["ids"], batch["output"])):
            request = self.members[slot]
            left = max(0, request["limit"] - len(output))
            rounds = max(1, request.get("verify_ct", 0))
            adv = max(1.0, 1.0 + request.get("correct", 0) / rounds)
            work.append((idx, left / adv))
        return work

    def _should_stay_serial_with_waiting(self, waiting_count):
        if self.cost is None or not hasattr(self.cost, "max_profiled_batch"):
            return False
        max_lane = min(self.args.microbatch, self._tail_slot_width)
        total = len(self.members) + waiting_count
        if total <= 0 or total > max_lane:
            return False
        batch = self.batches[0]
        if batch is not None and batch["ids"]:
            _, context, committed = self.draft_geometry(0)
            verify_tokens = sum(
                max(1.0, self.members[slot].get("kept", 4) / max(1, self.members[slot].get("verify_ct", 0)))
                for slot in batch["ids"]
            ) / len(batch["ids"])
        else:
            context, committed, verify_tokens = 256.0, 4.0, 4.0
        row_ratio = (
            self._last_draft_row_ratio[0]
            if getattr(self, "draft_cut", None) is not None
            and hasattr(self, "_last_draft_row_ratio")
            else 1.0
        )
        aux_ms = (
            getattr(self.cost, "aux_post_ms", 0.0)
            if getattr(self, "async_overlap", None) == "on"
            else 0.0
        )
        return (
            choose_serial_vs_tbo(
                self.cost,
                total,
                context,
                committed,
                verify_tokens,
                draft_row_ratio=row_ratio,
                aux_ms=aux_ms,
            )
            is not None
        )

    def _restore_tail_lanes(self):
        batch = self.batches[0]
        if batch is not None:
            home = [[], []]
            for index, slot in enumerate(batch["ids"]):
                home[slot // self._tail_slot_width].append(index)
            self.batches = [select_batch(batch, indices) for indices in home]
        self.turn = 0
        self._tail_merge_state = "paired"
        self._tail_merge_last_sizes = None
        self.stats["tail_merge"]["restores"] += 1

    def _execute_rebalance(self, plan):
        src, dst, move_indices = plan
        src_batch = self.batches[src]
        if src_batch is None or not move_indices:
            return False
        move_set = set(move_indices)
        if any(idx >= len(src_batch["ids"]) for idx in move_set):
            return False
        stay_indices = [i for i in range(len(src_batch["ids"])) if i not in move_set]
        moved = select_batch(src_batch, move_indices)
        dst_batch = self.batches[dst]
        max_lane = min(self.args.microbatch, self._tail_slot_width)
        dst_size = len(dst_batch["ids"]) if dst_batch is not None else 0
        if dst_size + len(move_indices) > max_lane:
            return False
        if packet_bytes(dst_batch) + packet_bytes(moved) > MAX_PACKET_BYTES:
            return False
        self.batches[src] = select_batch(src_batch, stay_indices)
        self.batches[dst] = merge_batches(dst_batch, moved)
        stats = self.stats["tail_merge"]
        stats["rebalances"] = stats.get("rebalances", 0) + 1
        self._rebalance_cooldown = 16
        return True

    def maybe_merge_tail(self):
        if not getattr(self, "tail_merge_enabled", False):
            return False
        if getattr(self, "partial_prompt", None) is not None:
            # Its slot is reserved but does not yet belong to a decode batch.
            return False
        state = self._tail_merge_state
        if state == "paired" and (not self._tail_merge_armed or self.cost is None):
            return False
        waiting_reqs = [request for request in self.waiting if request["rid"] not in self.cancelled]
        waiting = bool(waiting_reqs)

        if state == "merged":
            if not self.members:
                self._tail_merge_state = "paired"
                self._tail_merge_last_sizes = None
                return True
            if not waiting:
                return False
            stay_serial = False
            if self.rank == 0:
                stay_serial = self._should_stay_serial_with_waiting(len(waiting_reqs))
            stay_serial = shared(stay_serial, self.rank)
            if stay_serial:
                return False
            self._tail_merge_state = "split_pending"
            state = "split_pending"

        if state in ("merge_pending", "rebalance_pending") and (waiting or self.cancelled):
            self._tail_merge_state = "paired"
            self._tail_merge_choice = None
            self._rebalance_plan = None
            self._tail_merge_last_sizes = None
            return True

        if state == "paired":
            if waiting or self.cancelled or self.deferred_handoff is not None:
                return False
            sizes = self._tail_merge_sizes()
            if sizes is not None and sizes != self._tail_merge_last_sizes:
                self._tail_merge_last_sizes = sizes
                choice = None
                if self.rank == 0:
                    choice = choose_tail_merge(
                        self.cost, self._tail_lane(0, sizes[1]), self._tail_lane(1, sizes[0])
                    )
                choice = shared(choice, self.rank)
                if choice is not None:
                    self._tail_merge_choice = choice
                    self._tail_merge_state = "merge_pending"
                    state = "merge_pending"

            # Zero-cost collapse when one lane is already empty and the remaining lane fits.
            if (
                state == "paired"
                and hasattr(self.cost, "max_profiled_batch")
                and ((self.batches[0] is None) != (self.batches[1] is None))
            ):
                active_lane = 0 if self.batches[0] is not None else 1
                active_batch = self.batches[active_lane]
                max_lane = min(self.args.microbatch, self._tail_slot_width)
                if (
                    len(active_batch["ids"]) <= max_lane
                    and len(active_batch["ids"]) <= self.cost.max_profiled_batch("serial_verify")
                    and all(active_batch["packet"]["starts"])
                ):
                    self._tail_merge_choice = dict(reason="single_lane_collapse", switch_ms=0.0)
                    self._tail_merge_state = "merge_pending"
                    state = "merge_pending"

            # Cross-lane rebalancing when staying paired with a significant imbalance.
            if state == "paired" and getattr(self, "_rebalance_cooldown", 0) == 0:
                rebalance = None
                if self.rank == 0:
                    left_b, right_b = self.batches
                    left_ok = left_b is None or all(left_b["packet"]["starts"])
                    right_ok = right_b is None or all(right_b["packet"]["starts"])
                    if left_ok and right_ok:
                        rebalance = plan_lane_rebalance(
                            self._lane_remaining_work(0),
                            self._lane_remaining_work(1),
                            max_lane_size=min(self.args.microbatch, self._tail_slot_width),
                        )
                rebalance = shared(rebalance, self.rank)
                if rebalance is not None:
                    self._rebalance_plan = rebalance
                    self._tail_merge_state = "rebalance_pending"
                    state = "rebalance_pending"
                else:
                    return False
            elif state == "paired":
                return False

        # Keep accepting RPCs and verifying ready packets, but pause dispatch
        # and admission until there is no prepared layout tied to either lane.
        progressed = self.deferred_handoff is not None
        if progressed:
            self.finish_handoff(dispatch=False)
        if not self._tail_quiescent():
            return progressed

        if state == "split_pending":
            self._restore_tail_lanes()
            return True

        if state == "rebalance_pending":
            plan, self._rebalance_plan = self._rebalance_plan, None
            self._tail_merge_state = "paired"
            if plan is not None:
                self._execute_rebalance(plan)
            return True

        choice, self._tail_merge_choice = self._tail_merge_choice, None
        sizes = self._tail_merge_sizes()
        self._tail_merge_state = "paired"
        if sizes is None:
            # Handle single-lane collapse to lane 0.
            if (self.batches[0] is None) != (self.batches[1] is None):
                active_lane = 0 if self.batches[0] is not None else 1
                self.batches = [self.batches[active_lane], None]
                self.turn = 0
                self._tail_merge_state = "merged"
                self._tail_merge_armed = False
                stats = self.stats["tail_merge"]
                stats["merges"] += 1
                stats["last_merge"] = dict(choice=choice, batch_sizes=(len(self.batches[0]["ids"]), 0))
            return True
        self.batches = [merge_batches(*self.batches), None]
        self.turn = 0
        self._tail_merge_state = "merged"
        self._tail_merge_armed = False
        stats = self.stats["tail_merge"]
        stats["merges"] += 1
        stats["last_merge"] = dict(
            choice=choice, decision_batch_sizes=self._tail_merge_last_sizes, batch_sizes=sizes
        )
        return True

    def kv_reservation(self, request):
        # Reserve each request's possible lifetime KV, including the verify
        # suffix and NativeExecutor.ensure_capacity's 64-token growth. This
        # host budget does not allocate any device KV before it is needed.
        tokens = len(request["tokens"]) + request["limit"] + self.executor.window
        return ((tokens + 63) // 64) * 64

    def physical_kv_reservation(self, extra_slot=None, extra_request=None):
        if not getattr(self.kv_offload, "layerwise", False):
            return self.kv_reserved_tokens
        reservations = dict(self.kv_reservations)
        if extra_slot is not None:
            reservations[extra_slot] = self.kv_reservation(extra_request)
        if not reservations:
            return 0
        return self.kv_offload.reservation_tokens(reservations)

    def can_admit_next(self, lane=None):
        if not self.waiting:
            return False
        reservation = self.kv_reservation(self.waiting[0])
        if self.kv_token_capacity is None:
            return True
        if reservation > self.kv_token_capacity:
            raise ValueError(
                f"request requires {reservation} KV tokens but target capacity "
                f"is {self.kv_token_capacity} tokens"
            )
        if getattr(self.kv_offload, "layerwise", False):
            lanes = range(len(self.free)) if lane is None else [lane]
            fits = any(self.free[i] and self.physical_kv_reservation(
                self.free[i][0], self.waiting[0]) <= self.kv_token_capacity for i in lanes)
            if not fits:
                self.stats["kv_admission_blocked_checks"] += 1
            return fits
        fits = self.kv_reserved_tokens + reservation <= self.kv_token_capacity
        if not fits:
            self.stats["kv_admission_blocked_checks"] += 1
        return fits

    def prefill_request_bytes(self, request):
        size = len(request["tokens"]) * self.executor.context_bytes_per_token + 8
        if size > self.pending_packet_bytes:
            raise ValueError(
                f"single prompt requires {size} context packet bytes, above the "
                f"{self.pending_packet_bytes}-byte pending budget; "
                "this prompt requires chunked context synchronization"
            )
        return size

    def prefill_fits(self, lane):
        if not self.waiting:
            return False
        size = packet_bytes(self.batches[lane]) + self.prefill_request_bytes(self.waiting[0])
        return size <= self.pending_packet_bytes

    def _prefill_slot_ready(self, lane, width, total_free):
        delayer = getattr(self, "min_free_slots_delayer", None)
        if delayer is None:
            return True
        batch = self.batches[lane]
        running_bs = len(batch["ids"]) if batch is not None else 0
        allocatable = min(width - running_bs, total_free)
        return not delayer.should_delay(
            running_bs=running_bs,
            num_allocatable_reqs=allocatable,
        )

    def _prefill_lane(self):
        if self.partial_prompt is not None:
            slot = self.partial_prompt.slot
            lane = self.partial_prompt.lane
            # Verify may have enlarged the existing lane's feature packet
            # since the previous chunk. Drain it before completing the prompt.
            size = packet_bytes(self.batches[lane])
            if size + self.prefill_request_bytes(self.members[slot]) > self.pending_packet_bytes:
                return None
            return lane
        if not self.waiting or not any(self.free):
            return None
        state = getattr(self, "_tail_merge_state", "paired")
        if state not in ("paired", "merged"):
            return None
        width = min(self.args.microbatch, self._tail_slot_width)
        total_free = sum(len(pool) for pool in self.free)
        choices = (0,) if state == "merged" else self.lane_order()
        eligible = [
            lane for lane in choices
            if lane != self.pending_lane and self.ready[lane] is None
            and (self.batches[lane] is None or len(self.batches[lane]["ids"]) < width)
            and self.prefill_fits(lane) and self.can_admit_next(lane)
            and self._prefill_slot_ready(lane, width, total_free)
        ]
        return min(
            eligible,
            key=lambda i: len(self.batches[i]["ids"]) if self.batches[i] is not None else 0,
            default=None,
        )

    def can_defer_handoff(self, lane):
        # Never defer dispatch() into after_launch(): queuing channel.send()
        # (NCCL) after the target verify CUDA Graph has already launched onto
        # GPU0 starves the feature upload behind the full-GPU verify graph
        # (43-105ms on 27B TP=2), serializing the remote draft step. Dispatching
        # before verify lets the feature packet leave GPU0 immediately for ~100%
        # true target/draft overlap while keeping async CUT planning, verify
        # staging, and tail merge active.
        return False

    def finish_handoff(self, *, dispatch=True):
        lane, phase, ready = self.deferred_handoff
        self.deferred_handoff = None
        # Only the scheduler thread changes lane ownership. The private stream
        # can compact and send lane A while the compute stream verifies B.
        with torch.cuda.stream(self.handoff_stream):
            self.handoff_stream.wait_event(ready)
            for tensor in self.batches[lane]["tensors"].values():
                tensor.record_stream(self.handoff_stream)
            self.emit_tokens(lane, phase)
            self.release_finished(lane)
            if dispatch:
                self.dispatch()
        if self.pending_lane != lane:
            torch.cuda.current_stream(self.executor.device).wait_stream(self.handoff_stream)

    def _plan_draft_cut(self, lane, batch, packet, *, paired):
        controller = getattr(self, "draft_cut", None)
        if controller is None:
            return
        bs, context, _ = self.draft_geometry(lane)
        requests = [self.members[slot] for slot in batch["ids"]]
        depth = self.args.block_size - 1
        limits = tuple(
            min(depth, max(0, req["limit"] - len(output) - 1))
            for req, output in zip(requests, batch["output"])
        )
        cost = getattr(self, "cost", None)
        head_ms = getattr(cost, "draft_head_ms", None) or {}
        eff_paired = bool(paired and not self.cancelled)
        if isinstance(controller, OnlineDraftCutController):
            committed = (
                sum(batch["packet"]["counts"]) / bs
                if bs > 0 and batch.get("packet") and batch["packet"].get("counts")
                else 1.0
            )
            peer_verify_ms = None
            peer_draft_ms = None
            peer_lane = 1 - lane
            if eff_paired and len(self.ready) > peer_lane and self.ready[peer_lane] is not None:
                peer_resp = self.ready[peer_lane][0]
                peer_dec = peer_resp.get("cut_decision") if isinstance(peer_resp, dict) else None
                if peer_dec is not None and peer_dec.get("estimated_verify_ms") is not None:
                    peer_verify_ms = float(peer_dec["estimated_verify_ms"])
                if cost is not None and self.batches[peer_lane] is not None:
                    peer_geom = self.draft_geometry(peer_lane)
                    peer_plan = (
                        self._last_draft_plan[peer_lane]
                        if hasattr(self, "_last_draft_plan") and len(self._last_draft_plan) > peer_lane
                        else None
                    )
                    peer_draft_ms = float(
                        cost.predict_draft(
                            *peer_geom,
                            draft_plan=peer_plan,
                            include_aux=(getattr(self, "async_overlap", None) == "on"),
                        )
                    )
            online = controller.plan_online_step(
                bs,
                limits,
                requests,
                cost=cost,
                context=context,
                committed=committed,
                paired=(eff_paired and os.environ.get("SGLANG_PSD_OBJECTIVE", "").strip().lower() != "serial_sum"),
                include_aux=(getattr(self, "async_overlap", None) == "on"),
                peer_verify_ms=peer_verify_ms,
                peer_draft_ms=peer_draft_ms,
            )
            packet["draft_cut_budget"] = [0, 0]
            packet["draft_cut_k"] = 0
            packet["probe_limits"] = list(limits)
            packet["probe_history"] = [0] * bs
            if online is not None:
                packet["draft_cut_mode"] = "online"
                packet["probe_avg_lens"] = online["avg_lens"]
                packet["draft_cut_verify_grid"] = online["verify_grid"]
                packet["draft_cut_base_ms"] = float(online["draft_base_ms"])
                packet["draft_cut_dense_head_ms"] = float(online["dense_head_ms"])
                packet["draft_cut_paired"] = bool(online["paired"])
                if online.get("peer_verify_ms") is not None:
                    packet["draft_cut_peer_verify_ms"] = float(online["peer_verify_ms"])
                if online.get("peer_draft_ms") is not None:
                    packet["draft_cut_peer_draft_ms"] = float(online["peer_draft_ms"])
            return
        plan, k_ref, priors, is_probe, probe_reason = controller.plan_step(
            bs,
            limits,
            requests,
            paired=eff_paired,
            has_head_ms=bool(head_ms),
            supported_buckets=head_ms if head_ms else None,
        )
        if hasattr(self, "_last_draft_plan"):
            self._last_draft_plan[lane] = plan
        if hasattr(self, "_pending_probe_meta"):
            committed = (
                sum(batch["packet"]["counts"]) / bs
                if bs > 0 and batch.get("packet") and batch["packet"].get("counts")
                else 1.0
            )
            self._pending_probe_meta[lane] = (
                dict(
                    bs=bs,
                    context=context,
                    committed=committed,
                    limits=limits,
                    priors=priors,
                    paired=eff_paired,
                    is_probe=True,
                    probe_reason=probe_reason,
                )
                if is_probe
                else None
            )
        packet["draft_cut_budget"] = list(plan)
        packet["draft_cut_k"] = int(k_ref)
        packet["probe_limits"] = list(limits)
        packet["probe_history"] = [0] * bs
        if plan != (0, 0):
            packet["probe_priors"] = priors

    def _update_draft_cut_history(self, batch, response, keep, commits=None):
        if self.draft_cut is None or commits is None:
            return
        for slot, length, commit in zip(batch["ids"], keep, commits):
            self.draft_cut.update_request(
                self.members[slot],
                verified_draft=max(0, int(length) - 1),
                accepted_draft=max(0, int(commit) - 1),
            )
        if commits:
            self.draft_cut.observe_realized_mat(
                len(commits),
                paired=(getattr(self, "pending_lane", None) is not None),
                mat=sum(commits) / len(commits),
            )

    def dispatch(self, *, after_prefill=False):
        state = getattr(self, "_tail_merge_state", "paired")
        if (self.pending_lane is not None or getattr(self, "deferred_handoff", None)
                or state in ("merge_pending", "split_pending", "rebalance_pending")):
            return False
        for lane in self.lane_order():
            batch = self.batches[lane]
            if batch is None or self.ready[lane] is not None:
                continue
            # Give the selected prefill batch one pass, never wait for
            # more arrivals. Other lanes can dispatch immediately.
            if not after_prefill and self.waiting:
                if lane == self._prefill_lane():
                    continue
                if not self.prefill_fits(lane):
                    self.stats["packet_budget_dispatches"] += 1
            size = packet_bytes(batch)
            if size > MAX_PACKET_BYTES:
                raise ValueError(
                    f"draft packet is {size} bytes, above wire limit {MAX_PACKET_BYTES}"
                )
            self.stats["peak_draft_packet_bytes"] = max(
                self.stats["peak_draft_packet_bytes"], size
            )
            packet = dict(batch["packet"], release_slots=self.release_slots)
            if self.rank == 0:
                if getattr(getattr(self.executor, "capabilities", None), "supports_selector_walk", False):
                    req_sampling = [self.members[s].get("sampling") for s in batch["ids"]]
                    if any(req_sampling):
                        packet["sampling"] = req_sampling
                peer_lane = 1 - lane
                paired = self.ready[peer_lane] is not None
                if getattr(self, "tail_merge_enabled", False) and paired and all(packet["starts"]):
                    self._tail_pending_rpc = (
                        len(batch["ids"]), len(self.batches[peer_lane]["ids"])
                    )
                self._plan_draft_cut(lane, batch, packet, paired=paired)
                plan = None
                if self.cost is not None and paired:
                    # The peer has not committed its current verify yet.
                    plan = self._make_cut_planner(lane, self.draft_geometry(peer_lane))
                options = {}
                mode = getattr(self, "async_overlap", None)
                if mode is not None and plan is not None:
                    options["stage_verify"] = partial(self.executor.stage_verify, lane)
                    if mode == "off":
                        from .async_overlap import TargetGate

                        self.aux_gate = TargetGate(self.client.timeout)
                        options["gate"] = self.aux_gate
                        self.stats["aux_exposed_steps"] += 1
                send_tensors = batch["tensors"]
                if (
                    packet.get("op") == "draft"
                    and "bonus" in send_tensors
                    and len(batch.get("output", ())) == len(batch["ids"])
                    and all(batch["output"])
                ):
                    packet["_bonus_inline"] = [out[-1] for out in batch["output"]]
                    send_tensors = {k: v for k, v in send_tensors.items() if k != "bonus"}
                self.future = self.client.submit(
                    packet, send_tensors, plan_response=plan, **options
                )
                if options.get("gate") is not None:
                    self.aux_gate.prepared.result(self.client.timeout)
            self.release_slots = []
            self.pending_lane = lane
            self.stats["draft_lane_calls"][str(lane)] += 1
            self.pending_had_prefill = False
            # The RPC producer event is already recorded. Target KV migration
            # must not delay delivery of the drafter's independent feature packet.
            if self.kv_offload is not None:
                self.kv_offload.evict(batch["ids"])
            return True
        return False

    def release_finished(self, lane):
        batch = self.batches[lane]
        if batch is None:
            return
        self.record_activity()
        keep = []
        state_is_merged = getattr(self, "_tail_merge_state", "paired") in (
            "merged", "split_pending"
        )
        for i, slot in enumerate(batch["ids"]):
            request = self.members[slot]
            cancelled = request["rid"] in self.cancelled
            if (
                cancelled
                or request["stopped"]
                or len(batch["output"][i]) >= request["limit"]
            ):
                self.cancelled.discard(request["rid"])
                self.executor.release([slot])
                self.release_slots.append(slot)
                self.kv_reserved_tokens -= self.kv_reservations.pop(slot, 0)
                del self.members[slot]
                home = slot // self._tail_slot_width
                self.free[home].append(slot)
            else:
                keep.append(i)
        if len(keep) == len(batch["ids"]) and all(
            start == 0 for start in batch["packet"]["starts"]
        ):
            # Prefill outputs already own exact storage. Decode still compacts
            # VerifyWorkspace's capacity-sized allocation to committed rows.
            self.stats["prefill_copy_bytes_avoided"] += packet_bytes(batch)
            return
        self.batches[lane] = select_batch(batch, keep)

    def emit_tokens(self, lane, phase_ms=None):
        if self.rank != 0:
            return
        batch = self.batches[lane]
        items = []
        window = self.executor.window
        for i, slot in enumerate(batch["ids"]):
            request = self.members[slot]
            rid = request["rid"]
            if rid in self.cancelled:
                continue
            output = batch["output"][i]
            out_len = len(output)
            if out_len > request["limit"]:
                raise RuntimeError("decoder exceeded max_new_tokens")
            prev_len = request.get("emitted_len", 0)
            delta = output[prev_len:]
            request["emitted_len"] = out_len
            count = request["verify_ct"]
            meta = dict(
                completion_tokens=out_len,
                prompt_tokens=len(request["tokens"]),
                spec_verify_ct=count,
                spec_num_correct_drafts=request["correct"],
                spec_accept_length=(
                    (request["correct"] + count) / count if count else None
                ),
                spec_cap_length=request["kept"] / count if count else None,
                spec_verify_cut_keep_ratio=(
                    request["kept"] / (count * window) if count else None
                ),
                finish_reason=(
                    {"type": "length", "length": request["limit"]}
                    if out_len == request["limit"]
                    else (
                        {"type": "stop", "length": out_len}
                        if request["stopped"]
                        else None
                    )
                ),
            )
            items.append((rid, delta, meta))
        if items:
            self.emit(dict(type="tokens_batch", items=items))

    def _pop_free_slot(self, lane):
        if self.free[lane]:
            return self.free[lane].pop(0)
        for other in range(len(self.free)):
            if other != lane and self.free[other]:
                return self.free[other].pop(0)
        return None

    def _cancel_partial(self):
        partial = self.partial_prompt
        if partial is None or partial.req.rid not in self.cancelled:
            return
        slot = partial.slot
        self.executor.release([slot])
        self.kv_reserved_tokens -= self.kv_reservations.pop(slot)
        self.free[slot // self._tail_slot_width].append(slot)
        del self.members[slot]
        self.partial_prompt = None

    def _init_admission(self):
        from sglang.srt.runtime_context import get_schedule

        from .admission import PrefillAdmission

        config = get_schedule()
        if getattr(self.args, "inherit_prefill_size", False):
            size = config.chunked_prefill_size
            self.prefill_token_budget = size if size and size > 0 else None
        self.prefill_admission = PrefillAdmission(
            self.executor.runner, self.prefill_token_budget,
            config.max_prefill_tokens, config.prefill_max_requests,
        )

    def prefill(self):
        if self.cancelled:
            self._cancel_partial()
            self.waiting = deque(r for r in self.waiting if r["rid"] not in self.cancelled)
            self.cancelled.intersection_update(r["rid"] for r in self.members.values())
        lane = self._prefill_lane()
        if lane is None or self.pending_lane == lane or self.ready[lane] is not None:
            return False
        if self.prefill_admission is None:
            self._init_admission()
        previous = self.partial_prompt
        adder = self.prefill_admission.begin(previous, len(self.waiting))
        batch = self.batches[lane]
        room = min(self.args.microbatch, self._tail_slot_width) - (
            len(batch["ids"]) if batch is not None else 0
        )
        slots = []
        queued_bytes = packet_bytes(batch)
        if previous is not None:
            slots.append(previous.slot)
            queued_bytes += self.prefill_request_bytes(self.members[previous.slot])
        # Native FCFS with no radix cache preserves arrival order. Slots, KV
        # lifetime reservations and the remote wire limit are PSD constraints.
        while len(slots) < room and self.waiting and any(self.free):
            if not self.can_admit_next(lane):
                break
            request = self.waiting[0]
            request_bytes = self.prefill_request_bytes(request)
            if queued_bytes + request_bytes > self.pending_packet_bytes:
                break
            req = self.prefill_admission.offer(adder, request)
            if req is None:
                break
            self.waiting.popleft()
            slot = self._pop_free_slot(lane)
            reservation = self.kv_reservation(request)
            self.kv_reservations[slot] = reservation
            self.kv_reserved_tokens += reservation
            queued_bytes += request_bytes
            request.update(verify_ct=0, correct=0, kept=0, stopped=False, emitted_len=0)
            self.members[slot] = request
            slots.append(slot)
        if not slots:
            return False
        self.record_activity()
        requests = [self.members[slot] for slot in slots]
        self.peak_kv_reserved_tokens = max(
            self.peak_kv_reserved_tokens, self.kv_reserved_tokens
        )
        self.peak_active_requests = max(self.peak_active_requests, len(self.members))
        if getattr(self, "tail_merge_enabled", False) and self.members:
            self._tail_merge_armed = True
            self._tail_merge_last_sizes = None
        if self.pending_lane is not None:
            self.pending_had_prefill = True
        sampling = [r.get("sampling") for r in requests]
        options = {"sampling": sampling} if any(sampling) else {}
        self.stats["prefill_batches"] += 1
        self.stats["prefill_continuations"] += int(previous is not None)
        self.stats["prefill_max_chunk_tokens"] = max(
            self.stats["prefill_max_chunk_tokens"], adder.log_input_tokens
        )
        unfinished = adder.new_chunked_req
        partial = None
        if unfinished is not None:
            from .admission import PartialPrompt

            partial = (
                previous
                if previous is not None and previous.req is unfinished
                else PartialPrompt(slots[-1], lane, unfinished)
            )
        self.partial_prompt = partial
        if previous is None and partial is None:
            added = self.executor.prefill(slots, [r["tokens"] for r in requests], **options)
        else:
            slices = [
                r["tokens"][: req.extend_range.end]
                for r, req in zip(requests, adder.can_run_list, strict=True)
            ]
            starts = [req.extend_range.start for req in adder.can_run_list]
            added = self.executor.prefill_chunks(
                slots, slices, starts, previous=previous, unfinished=partial, **options
            )
            if partial is not None:
                partial.req.kv.req_pool_idx = self.executor.rows[partial.slot]
                self.prefill_admission.cache.cache_unfinished_req(partial.req, chunked=True)
            if added is None:
                return True
        # Emit each new request's first token once; existing requests have not advanced.
        original = self.batches[lane]
        self.batches[lane] = added
        stop_at_eos(self.members, added, [0] * len(added["ids"]), self.eos_token_ids)
        self.emit_tokens(lane)
        self.release_finished(lane)
        added = self.batches[lane]
        self.batches[lane] = original
        if added is not None:
            self.batches[lane] = merge_batches(original, added)
        if self.kv_offload is not None and self.batches[lane] is not None:
            batch = self.batches[lane]
            self.kv_offload.checkpoint(batch["ids"], batch["prefix"])
        return True

    def _make_cut_planner(self, lane, peer):
        batch = self.batches[lane]
        requests = [self.members[slot] for slot in batch["ids"]]
        output_lens = [len(output) for output in batch["output"]]
        remaining = [r["limit"] - n for r, n in zip(requests, output_lens)]
        context = sum(batch["prefix"]) / len(remaining)
        # Static profile tables are shared. Online timing feedback from the
        # verifier must not change the costs halfway through ranking this batch.
        cost = copy(self.cost)
        cost.scales = self.cost.scales.copy()
        if hasattr(self.cost, "draft_head_ms"):
            cost.draft_head_ms = self.cost.draft_head_ms.copy()
        limits = [min(self.args.block_size, n) for n in remaining]
        return partial(
            self._select_chain, cost, lane, limits, context, peer, requests, output_lens,
        )

    def _select_chain(
        self, cost, lane, limits, context, peer, requests, output_lens, response,
    ):
        del requests, output_lens
        offered = response.get("draft_candidate_limits")
        if offered is not None:
            if len(offered) != len(limits) or any(
                type(n) is not int or not 0 <= n < limit
                for n, limit in zip(offered, limits)
            ):
                raise RuntimeError("drafter returned invalid projected candidate lengths")
            limits = [n + 1 for n in offered]
        confidence = response["confidence"]
        peer_plan = None
        if (
            getattr(self, "draft_cut", None) is not None
            and hasattr(self, "_last_draft_plan")
            and len(self._last_draft_plan) > 1
        ):
            peer_plan = self._last_draft_plan[1 - lane]
        include_aux = getattr(self, "async_overlap", None) == "on"
        peer_aux_ms = getattr(cost, "aux_post_ms", 0.0) if include_aux else 0.0
        overhead_ms = 0.0
        if peer is None:
            batch = self.batches[lane]
            bs = len(batch["ids"])
            packet = batch.get("packet")
            committed = (
                sum(packet["counts"]) / bs
                if packet and packet.get("counts") and bs > 0
                else 1.0
            )
            budget = response.get("draft_cut_budget")
            self_plan = (int(budget[0]), int(budget[1])) if budget is not None else None
            overhead_ms = cost.predict_draft(
                bs,
                context,
                committed,
                draft_plan=self_plan,
                include_aux=include_aux,
            )
        return cost.select(
            confidence, limits, context, peer, self.args.auto_overlap_margin,
            objective=("serial_sum" if os.environ.get("SGLANG_PSD_OBJECTIVE", "").strip().lower() == "serial_sum" else "tbo_period"),
            overhead_ms=overhead_ms,
            peer_draft_plan=peer_plan,
            peer_aux_ms=peer_aux_ms,
        )

    def verify(self):
        for lane in self.lane_order():
            if self.ready[lane] is None:
                continue
            batch = self.batches[lane]
            response, candidates = self.ready[lane]
            sampling = [self.members[slot].get("sampling") for slot in batch["ids"]]
            batch["sampling"] = sampling if any(sampling) else None
            batch["output_limits"] = [
                self.members[slot]["limit"] for slot in batch["ids"]
            ]
            remaining = [
                n - len(output)
                for n, output in zip(batch["output_limits"], batch["output"])
            ]
            if "draft_cut_counts" in response:
                for key, value in response["draft_cut_counts"].items():
                    self.stats["draft_cut_counts"][key] += value
            limits = [min(self.args.block_size, n) for n in remaining]
            decision = None
            context = sum(batch["prefix"]) / len(batch["ids"])
            # Prefix residency does not depend on this round's CUT decision.
            # Start copies before CPU planning to use its otherwise idle GPU
            # interval, rather than overlapping every byte with target compute.
            if self.kv_offload is not None and not getattr(self.kv_offload, "layerwise", False):
                self.kv_offload.prepare(batch["ids"])
                if self.pending_lane is not None and self.pending_lane != lane:
                    self.kv_offload.prefetch(self.batches[self.pending_lane]["ids"])
            select_start = time.perf_counter()
            if self.cost is not None:
                decision = response.get("cut_decision")
                if decision is None:
                    if self.rank == 0:
                        peer = (self.draft_geometry(self.pending_lane)
                                if self.pending_lane is not None else None)
                        decision = self._make_cut_planner(lane, peer)(response)
                    decision = shared(decision, self.rank)
                keep = decision["keep"]
                if "draft_cut_budget" in response:
                    p, r = response["draft_cut_budget"]
                    action = f"{len(keep)}:{sum(keep) - len(keep)}:{p}:{r}"
                    actions = self.stats["draft_cut_actions"]
                    actions[action] = actions.get(action, 0) + 1
                local_plan_ms = (time.perf_counter() - select_start) * 1000
                self.stats["cut_select_wall_ms"] += local_plan_ms
                self.stats["predicted_commits"] += decision["expected_mat"] * len(batch["ids"])
                self.stats["predicted_verify_ms"] += decision["estimated_verify_ms"]
                self.stats["selected_verify_below_draft_steps"] += int(
                    decision["estimated_verify_ms"] < decision["estimated_draft_ms"])
                reasons = self.stats["cut_reason_histogram"]
                reasons[decision["reason"]] = reasons.get(decision["reason"], 0) + 1
            else:
                keep = [self.args.block_size] * len(batch["ids"])
            options = {}
            if getattr(self, "async_overlap", None) is not None:
                options = dict(lane_index=lane, prepared=response.get("prepared_verify"),
                               model_gate=self.aux_gate)
                if self.deferred_handoff is not None:
                    options["after_launch"] = self.finish_handoff
            if "sparse_proposal" in response:
                options["sparse_proposal"] = response["sparse_proposal"]
                options["has_sparse_proposal"] = True
            elif response.get("has_sparse_proposal"):
                options["has_sparse_proposal"] = True
            result = self.executor.verify(batch, keep, candidates, **options)
            if decision is not None:
                self.stats["verify_prediction_abs_error_ms"] += abs(
                    decision["estimated_verify_ms"] - result["verify_wall_ms"])
            if self.pending_lane is not None and self.pending_lane != lane:
                self.pending_verifies.append(
                    (result["verify_start_ns"], result["verify_end_ns"])
                )
            self.confidence_source = response.get(
                "confidence_source", self.confidence_source
            )
            actual_keep = result["per_request_keep"]
            trimmed = sum(limit - kept for limit, kept in zip(limits, actual_keep))
            self.stats["eligible_verify_positions"] += sum(limits)
            self.stats["trimmed_verify_positions"] += trimmed
            self.stats["cut_steps"] += int(trimmed > 0)
            for kept in actual_keep:
                histogram = self.stats["keep_histogram"]
                key = str(kept)
                histogram[key] = histogram.get(key, 0) + 1
            self.stats["steps"] += 1
            histogram = self.stats["verify_batch_histogram"]
            key = str(len(batch["ids"]))
            histogram[key] = histogram.get(key, 0) + 1
            self.stats["request_verify_rounds"] += len(batch["ids"])
            self.stats["target_cuda_graph_steps"] += int(
                result.get("target_cuda_graph", False)
            )
            self.stats["verify_wall_ms"] += result.get("verify_wall_ms", 0.0)
            self.stats["verify_positions"] += sum(result["per_request_keep"])
            self.stats["actual_commits"] += sum(result["per_request_commits"])
            lane_stats = self.stats["lane_stats"][str(lane)]
            lane_stats["verify_steps"] += 1
            lane_stats["request_rounds"] += len(batch["ids"])
            lane_stats["commits"] += sum(result["per_request_commits"])
            lane_stats["verify_ms"] += result.get("verify_wall_ms", 0.0)
            self.stats["verify_graph_tokens"] += result.get(
                "verify_graph_tokens", sum(result["per_request_keep"])
            )
            if decision is not None:
                if self.rank == 0:
                    wait_ms = self.aux_gate.peer_wait_ms if getattr(self, "aux_gate", None) else 0.0
                    if wait_ms:
                        self.stats["aux_target_wait_ms"] += wait_ms
                    isolated = self.tail_merge_enabled and self.pending_lane is None
                    self.cost.observe(
                        "serial_verify" if isolated else "verify",
                        len(batch["ids"]),
                        context,
                        result["verify_graph_tokens"] / len(batch["ids"]),
                        max(0.001, result["verify_wall_ms"] - wait_ms),
                    )
            commits = result["per_request_commits"]
            for slot, n, kept in zip(batch["ids"], commits, result["per_request_keep"]):
                request = self.members[slot]
                request["verify_ct"] += 1
                request["correct"] += n - 1
                request["kept"] += kept
            discarded = stop_at_eos(
                self.members,
                batch,
                [len(output) - n for output, n in zip(batch["output"], commits)],
                self.eos_token_ids,
            )
            self.stats["eos_discarded_tokens"] += discarded
            self._update_draft_cut_history(batch, response, actual_keep, commits=commits)
            if decision is not None and self.pending_lane is not None:
                # Update the contention model using the peer that actually ran.
                self.pending_choices.append(
                    dict(decision, peer_geometry=self.draft_geometry(self.pending_lane))
                )
            phase_ms = None
            self.ready[lane] = None
            if getattr(self, "async_overlap", None) == "on" and self.can_defer_handoff(lane):
                ready = torch.cuda.Event()
                ready.record()
                self.deferred_handoff = lane, phase_ms, ready
                self.stats["aux_deferred_handoffs"] += 1
            else:
                self.emit_tokens(lane, phase_ms)
                self.release_finished(lane)
            if getattr(self, "aux_gate", None) is not None:
                torch.cuda.current_stream(self.executor.device).synchronize()
                self.aux_gate.release.set()
                self.aux_gate = None
            if self.kv_offload is not None and self.batches[lane] is not None:
                batch = self.batches[lane]
                self.kv_offload.checkpoint(batch["ids"], batch["prefix"])
            if getattr(self, "_rebalance_cooldown", 0) > 0:
                self._rebalance_cooldown -= 1
            self.turn = (lane + 1) % len(self.batches)
            return True
        return False


def engine_main(rank, args, commands, events):
    from .transport import RemoteDraftClient

    torch.set_grad_enabled(False)
    client = None
    scheduler = None
    try:
        executor = TargetExecutor(args, rank)
        client = (
            RemoteDraftClient(host=args.host, port=args.port, timeout=args.timeout)
            if rank == 0
            else None
        )
        profile = (
            calibrate(executor, client, args, rank, shared)
            if args.verify_cut == "auto"
            else None
        )
        scheduler = TwoMicroBatchScheduler(executor, client, args, rank, events, profile)
        scheduler.emit(
            dict(
                type="ready",
                execution=execution_config(args),
                max_running_requests=executor.request_count,
            )
        )
        while not scheduler.stopping:
            messages, payload, local_payload = [], None, None
            if rank == 0:
                while True:
                    try:
                        messages.append(commands.get_nowait())
                    except queue.Empty:
                        break
                if scheduler.future is not None and scheduler.future.done():
                    response, tensors = scheduler.future.result()
                    if "candidate_ids" in tensors and "q_rows" in tensors:
                        response["sparse_proposal"] = (
                            tensors["candidate_ids"],
                            tensors["q_rows"],
                        )
                        response["has_sparse_proposal"] = True
                    if args.target_tp == 1 and args.execution_mode == "psd_tbo":
                        response.pop("_candidates_cpu", None)
                        payload = response, tensors["candidates"]
                    else:
                        candidates = tensors["candidates"]
                        cand_cpu = response.pop("_candidates_cpu", None)
                        local_payload = response, candidates
                        bcast_resp = dict(response)
                        bcast_resp.pop("prepared_verify", None)
                        bcast_resp.pop("sparse_proposal", None)
                        if "cut_decision" in bcast_resp:
                            bcast_resp.pop("confidence", None)
                        if cand_cpu is not None:
                            cand_wire = ("_bin_cand", cand_cpu.tobytes(), cand_cpu.shape)
                        else:
                            cand_wire = candidates.cpu().tolist()
                        payload = bcast_resp, cand_wire
            messages, payload = shared((messages, payload), rank)
            if local_payload is not None:
                payload = local_payload
            scheduler.accept_ready(payload)
            scheduler.controls(messages)
            if scheduler.stopping:
                break
            progress = scheduler.maybe_merge_tail()
            progress = scheduler.dispatch() or progress
            progress = scheduler.prefill() or progress
            progress = scheduler.dispatch(after_prefill=True) or progress
            progress = scheduler.verify() or progress
            if not progress and rank == 0:
                if scheduler.future is not None:
                    # Wake on RPC completion instead of adding a polling bubble.
                    wait((scheduler.future,), timeout=0.001)
                else:
                    time.sleep(0.001)
        if getattr(scheduler, "kv_offload", None) is not None:
            scheduler.kv_offload.drain()
            if getattr(scheduler.kv_offload, "layerwise", False):
                scheduler.kv_offload.close()
        if rank == 0:
            if scheduler.future is not None:
                scheduler.future.result()
            client.submit({"op": "close"}, {}).result()
            import json

            print(json.dumps({args.execution_mode: scheduler.stats}), flush=True)
    except BaseException as exc:
        import traceback

        traceback.print_exc()
        if rank == 0:
            events.put(dict(type="fatal", error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        gate = getattr(locals().get("scheduler"), "aux_gate", None)
        if gate is not None:
            gate.launch.set()
            gate.release.set()
        if client is not None:
            client.close()
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
