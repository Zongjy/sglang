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
from .acceptance_trace import AcceptanceTrace
from .cuda_graph import execution_config
from .dcut import CostModel
from .draft_cut import BoundedDraftCut
from .slo_cut import observe_emission, observe_feedback, observe_goodput, request_state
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
        self.cut_policy = getattr(args, "cut_policy", "cut")
        self.slo_max_tokens = getattr(args, "slo_max_tokens", 0)
        self.slo_reserve_ratio = args.slo_reserve_ratio
        self.slo_rescue_max = args.slo_rescue_max
        self.slo_rescue_extra = args.slo_rescue_extra
        lane_count = 2
        self.batches = [None] * lane_count
        self.ready = [None] * lane_count
        self.draft_cut = (
            BoundedDraftCut(args.block_size)
            if rank == 0 and getattr(args, "draft_cut", "off") == "on"
            else None
        )
        self._last_draft_row_ratio = [1.0] * lane_count
        self._lagged_repair_budget = [None] * lane_count
        self._last_peer_verify_ms = [0.0] * lane_count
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
        if profile and getattr(args, "tree_budget", 0):
            from .tree_execution import TreeCostModel

            self.cost = TreeCostModel(profile)
        else:
            self.cost = CostModel(profile) if profile else None
        # The sampler's own stop set, so a PSD request ends where the sglang
        # engine's would; only requests that did not ask for ignore_eos use it.
        self.eos_token_ids = frozenset(executor.runner.model_config.hf_eos_token_id)
        self.pending_had_prefill = False
        self._prefill_defer_steps = [0, 0]
        self.pending_choices = []
        self.pending_verifies = []
        self.release_slots = []
        self.stopping = False
        self.confidence_source = None
        self.online_calibrator = None
        if rank == 0 and getattr(args, "online_calibration", False):
            from .online_calibration import OnlineAcceptanceCalibrator

            self.online_calibrator = OnlineAcceptanceCalibrator(args.block_size - 1)
        self.kv_offload = None
        if getattr(args, "target_kv_offload_fraction", 0.):
            self.kv_offload = executor.enable_kv_offload(args.target_kv_offload_fraction)
        self.reset_metrics()
        self.includes_warmup = True
        self.acceptance_trace = AcceptanceTrace.from_environment(rank, args)

    def reset_metrics(self):
        """Clear counters only after draining; preserve learned cost scales and KV pools."""
        if (self.members or self.waiting or self.future is not None
                or self.pending_lane is not None or any(b is not None for b in self.batches)
                or any(b is not None for b in self.ready)):
            return False
        if getattr(self, "online_calibrator", None) is not None:
            self.online_calibrator.reset_metrics()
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
        if self.acceptance_trace is not None:
            self.acceptance_trace.flush()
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
            verify_cut_policy=self.cut_policy,
            lane_count=len(self.batches),
            verify_cut_objective=("off" if getattr(self.args, "verify_cut", "off") != "auto"
                           else "tree_overlap" if getattr(self.args, "tree_budget", 0)
                           else "tbo_period"),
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
            tree_budget=getattr(self.args, "tree_budget", 0),
            tree_policy=getattr(self.args, "tree_policy", None),
            tree_cut_policy=getattr(self.args, "tree_cut_policy", "uniform-prefix"),
            overlap_timer="target verify and draft RPC wall interval intersection; includes communication and queueing",
            cut_plan_overlap_timer="async CUT planning intersected with the peer target verify host interval",
            verify_cut=getattr(self.args, "verify_cut", "off"),
            target_tp=getattr(self.args, "target_tp", None),
            draft_tp=1,
            confidence_source=self.confidence_source,
            online_calibration=(self.online_calibrator.metrics()
                                if self.online_calibrator is not None else dict(enabled=False)),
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
        # Update the VC cost model using both dense and cut proposals.
        dense = tuple(response.get("draft_cut_budget", (0, 0))) == (0, 0)
        if self.cost is not None and self.rank == 0 and dense:
            pure_decode = all(self.batches[lane]["packet"]["starts"])
            geom = self.draft_geometry(lane)
            if pure_decode and not self.pending_had_prefill and (
                not choices or draft_service_ms < self.cost.predict("draft", *geom)
            ):
                self.cost.observe("draft", *geom, draft_service_ms)
            if hasattr(self, "_lagged_repair_budget"):
                self._lagged_repair_budget[lane] = None
            for choice in choices:
                bs, context = len(choice["keep"]), choice["verify_context"]
                base_peer = self.cost.predict("draft", *choice["peer_geometry"])
                reference = self.cost.predict(
                    "draft", bs, context, self.cost.profile["overlap_committed"]
                )
                self.cost.observe(
                    "overlap_draft",
                    bs,
                    context,
                    choice["verify_graph_tokens"] / bs,
                    max(0.001, draft_service_ms - base_peer + reference),
                )
        elif (
            self.cost is not None
            and self.rank == 0
            and not dense
            and hasattr(self.cost, "observe_draft_cut")
        ):
            counts = response.get("draft_cut_counts") or {}
            dense_rows = counts.get("dense_reference_rows", 0)
            proj_rows = counts.get("projected_rows", 0)
            if "draft_head_ms" in response and hasattr(self.cost, "set_draft_head_ms"):
                self.cost.set_draft_head_ms(response["draft_head_ms"])
            pure_decode = all(self.batches[lane]["packet"]["starts"])
            if (
                pure_decode
                and not self.pending_had_prefill
                and dense_rows > 0
                and 0 < proj_rows < dense_rows
            ):
                row_ratio = proj_rows / dense_rows
                if hasattr(self, "_last_draft_row_ratio"):
                    prev = self._last_draft_row_ratio[lane]
                    self._last_draft_row_ratio[lane] = (
                        row_ratio if prev >= 0.99 else 0.7 * prev + 0.3 * row_ratio
                    )
                self.cost.observe_draft_cut(
                    *self.draft_geometry(lane), row_ratio, draft_service_ms
                )
            swap_stats = response.get("draft_cut_swap_stats")
            if (
                swap_stats is not None
                and hasattr(self, "_lagged_repair_budget")
                and hasattr(self.cost, "select_repair_budget")
            ):
                pilot_used = int(response.get("draft_cut_budget", (0, 0))[0])
                bs, ctx, comm = self.draft_geometry(lane)
                peer_v = (
                    self._last_peer_verify_ms[1 - lane]
                    if hasattr(self, "_last_peer_verify_ms")
                    else 0.0
                )
                self._lagged_repair_budget[lane] = self.cost.select_repair_budget(
                    swap_stats,
                    batch_size=bs,
                    context=ctx,
                    committed=comm,
                    pilot_rows=pilot_used,
                    dense_rows=dense_rows,
                    peer_verify_ms=peer_v,
                    quantum=self.draft_cut.quantum if self.draft_cut is not None else 32,
                    include_aux=(getattr(self, "async_overlap", None) == "on"),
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

    def _prefill_coalesce_ready(self, lane):
        """Coalesce steady-state single-request prefills into small batches."""
        if not self.waiting:
            return False
        state = getattr(self, "_tail_merge_state", "paired")
        if state != "paired":
            return True
        batch = self.batches[lane]
        peer = self.batches[1 - lane]
        if batch is None or peer is None:
            return True
        max_lane = min(self.args.microbatch, getattr(self, "_tail_slot_width", self.args.microbatch))
        lane_active = len(batch["ids"])
        if max_lane < 16 or lane_active < max_lane // 2:
            return True
        total_free = sum(len(pool) for pool in self.free)
        room = min(max_lane - lane_active, total_free, len(self.waiting))
        if room <= 0:
            return False
        target_batch = max(2, min(8, max_lane // 8))
        if room >= target_batch:
            return True
        defer_steps = getattr(self, "_prefill_defer_steps", None)
        if defer_steps is not None and defer_steps[lane] >= 8:
            return True
        token_budget = getattr(self, "prefill_token_budget", 2048)
        waiting_tokens = 0
        for idx, req in enumerate(self.waiting):
            if idx >= room:
                break
            waiting_tokens += len(req["tokens"])
            if waiting_tokens >= token_budget // 2:
                return True
        return False

    def _wants_prefill_before_dispatch(self, lane):
        state = getattr(self, "_tail_merge_state", "paired")
        if state != "paired" or not self.waiting:
            return False
        total_free = sum(len(pool) for pool in self.free)
        if total_free <= 0:
            return False
        batch = self.batches[lane]
        max_lane = min(self.args.microbatch, getattr(self, "_tail_slot_width", self.args.microbatch))
        if batch is not None and len(batch["ids"]) >= max_lane:
            return False
        return self.can_admit_next(lane) and self._prefill_coalesce_ready(lane)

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
        # Budget the draft from ordinary VC decisions. Sparse caps must not
        # shrink the demand estimate after a bounded proposal.
        reference = [req.get("draft_cut_reference_keep") for req in requests]
        known = [length for length in reference if length is not None]
        default = round(sum(known) / len(known)) if known else depth
        estimated_k = sum(min(limit, default if old is None else old)
                          for limit, old in zip(limits, reference))
        # Trigger a dense refresh if most requests lack a dense reference or if
        # stale/tail references collapsed the demand estimate below 1.5 tok/req.
        enough_refs = len(known) * 2 >= len(requests) and (
            len(requests) <= 2 or sum(known) >= 1.5 * len(known)
        )
        has_decode = any(packet["starts"]) and bool(known) and enough_refs
        paired = paired and not self.cancelled and has_decode
        peer_lane = 1 - lane
        peer_size = len(self.batches[peer_lane]["ids"]) if paired else None
        choose_kwargs = dict(context=context, paired=paired, peer_batch_size=peer_size)
        if hasattr(controller, "_lane_picks"):
            choose_kwargs["lane"] = lane
        lagged = getattr(self, "_lagged_repair_budget", None)
        if lagged is not None and lagged[lane] is not None:
            choose_kwargs["repair_budget"] = lagged[lane]
        cost = getattr(self, "cost", None)
        peer_verify_ms = (
            float(self._last_peer_verify_ms[peer_lane] or 0.0)
            if paired and hasattr(self, "_last_peer_verify_ms")
            else 0.0
        )
        include_aux = getattr(self, "async_overlap", None) == "on"
        dense_draft_ms = None
        committed = sum(batch["packet"]["counts"]) / bs if bs > 0 else 1.0
        if paired and cost is not None and bs > 0:
            dense_draft_ms = float(
                cost.predict_draft(
                    bs, context, committed, row_ratio=1.0, include_aux=include_aux
                )
            )
            choose_kwargs["dense_draft_ms"] = dense_draft_ms
            choose_kwargs["peer_verify_ms"] = peer_verify_ms
        overlap_gated = (
            dense_draft_ms is not None
            and peer_verify_ms > 0.0
            and dense_draft_ms <= 0.95 * peer_verify_ms
        )
        plan = controller.choose(bs, limits, estimated_k, **choose_kwargs)
        # Only update the peer-facing sparse ratio on sparse steps (or reset to 1.0
        # when overlap-gated dense runs because dense draft already hides under V).
        if hasattr(self, "_last_draft_row_ratio") and bs > 0:
            if plan != (0, 0):
                ratio = min(1.0, (plan[0] + plan[1]) / (bs * depth))
                prev = self._last_draft_row_ratio[lane]
                self._last_draft_row_ratio[lane] = (
                    ratio if prev >= 0.99 else 0.7 * prev + 0.3 * ratio
                )
            elif overlap_gated:
                self._last_draft_row_ratio[lane] = 1.0
        packet["draft_cut_budget"] = list(plan)
        packet["draft_cut_k"] = estimated_k
        packet["probe_limits"] = list(limits)
        packet["probe_history"] = [req.get("draft_cut_keep", default) for req in requests]
        if plan != (0, 0) and cost is not None and bs > 0:
            dense_rows = bs * depth
            stage1_ms = float(
                cost.predict_draft(
                    bs, context, committed,
                    row_ratio=plan[0] / max(1, dense_rows),
                    include_aux=False,
                )
            )
            aux_ms = float(getattr(cost, "aux_post_ms", 0.0)) if include_aux else 0.0
            packet["draft_cut_repair_ctx"] = dict(
                stage1_ms=stage1_ms,
                peer_verify_ms=peer_verify_ms,
                aux_ms=aux_ms,
                dense_rows=dense_rows,
                quantum=controller.quantum,
            )

    def _update_draft_cut_history(self, batch, response, keep):
        if self.draft_cut is None:
            return
        for slot, length in zip(batch["ids"], keep):
            request = self.members[slot]
            keep_draft = length - 1
            request["draft_cut_keep"] = keep_draft
            request["draft_cut_reference_keep"] = keep_draft

    def dispatch(self):
        state = getattr(self, "_tail_merge_state", "paired")
        if (self.pending_lane is not None or getattr(self, "deferred_handoff", None)
                or state in ("merge_pending", "split_pending", "rebalance_pending")):
            return False
        for lane in self.lane_order():
            batch = self.batches[lane]
            if batch is None or self.ready[lane] is not None:
                continue
            # Fill this lane once coalesced prefill is ready and still fits the packet budget.
            if state == "paired" and self.waiting and sum(len(p) for p in self.free) > 0:
                max_lane = min(self.args.microbatch, getattr(self, "_tail_slot_width", self.args.microbatch))
                if len(batch["ids"]) < max_lane and self.can_admit_next(lane):
                    if self._prefill_coalesce_ready(lane):
                        if self.prefill_fits(lane):
                            continue
                        self.stats["packet_budget_dispatches"] += 1
                    else:
                        defer_steps = getattr(self, "_prefill_defer_steps", None)
                        if defer_steps is not None:
                            defer_steps[lane] += 1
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
                if request.get("rescue_touched"):
                    decoded = len(batch["output"][i]) - 1
                    mean_ms = (time.perf_counter() - request["first_token_time_s"]) * 1000
                    self.stats["goodput_rescued_finished_ct"] += 1
                    self.stats["goodput_rescued_flip_ct"] += int(
                        decoded > 0 and mean_ms / decoded <= request["tpot_slo_ms"])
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
        batch = self.batches[lane]
        for i, slot in enumerate(batch["ids"]):
            request = self.members[slot]
            if request["rid"] in self.cancelled:
                continue
            output = batch["output"][i]
            if self.cut_policy != "cut" and output and request.get("tpot_slo_ms") is not None:
                if self.cut_policy in ("cut-greedy", "cut-feedback", "cut-goodput"):
                    observe_emission(request, len(output), time.perf_counter(), phase_ms)
                else:
                    request.setdefault("first_token_time_s", time.perf_counter())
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
                spec_cap_length=request["kept"] / count if count else None,
                spec_verify_cut_keep_ratio=(
                    request["kept"] / (count * self.executor.window) if count else None
                ),
                finish_reason=(
                    {"type": "length", "length": request["limit"]}
                    if len(output) == request["limit"]
                    else (
                        {"type": "stop", "length": len(output)}
                        if request["stopped"]
                        else None
                    )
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

    def _pop_free_slot(self, lane):
        if self.free[lane]:
            return self.free[lane].pop(0)
        for other in range(len(self.free)):
            if other != lane and self.free[other]:
                return self.free[other].pop(0)
        return None

    def prefill(self):
        state = getattr(self, "_tail_merge_state", "paired")
        if state not in ("paired", "merged"):
            return False
        self.waiting = deque(r for r in self.waiting if r["rid"] not in self.cancelled)
        self.cancelled.intersection_update(r["rid"] for r in self.members.values())
        if not self.can_admit_next():
            return False
        max_lane = min(self.args.microbatch, self._tail_slot_width)
        total_free = sum(len(pool) for pool in self.free)
        if total_free == 0:
            return False
        candidate_lanes = (0,) if state == "merged" else range(len(self.batches))
        choices = [
            lane
            for lane in candidate_lanes
            if (len(self.batches[lane]["ids"]) if self.batches[lane] is not None else 0) < max_lane
            and lane != self.pending_lane
            and self.ready[lane] is None
            and self.prefill_fits(lane)
            and self.can_admit_next(lane)
            and self._prefill_coalesce_ready(lane)
        ]
        if not choices:
            return False
        lane = min(
            choices,
            key=lambda x: (
                len(self.batches[x]["ids"]) if self.batches[x] is not None else 0,
                sum(w for _, w in self._lane_remaining_work(x)),
                -len(self.free[x]),
            ),
        )
        lane_active = len(self.batches[lane]["ids"]) if self.batches[lane] is not None else 0
        requests, slots = [], []
        prefill_tokens = 0
        queued_bytes = packet_bytes(self.batches[lane])
        self.record_activity()
        while lane_active + len(slots) < max_lane and self.waiting:
            if requests and prefill_tokens + len(self.waiting[0]["tokens"]) > self.prefill_token_budget:
                break
            if not self.can_admit_next(lane):
                break
            request_bytes = self.prefill_request_bytes(self.waiting[0])
            if queued_bytes + request_bytes > self.pending_packet_bytes:
                break
            slot = self._pop_free_slot(lane)
            if slot is None:
                break
            request = self.waiting.popleft()
            reservation = self.kv_reservation(request)
            self.kv_reservations[slot] = reservation
            self.kv_reserved_tokens += reservation
            prefill_tokens += len(request["tokens"])
            queued_bytes += request_bytes
            request.update(verify_ct=0, correct=0, kept=0, stopped=False)
            self.members[slot] = request
            requests.append(request)
            slots.append(slot)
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
        added = self.executor.prefill(slots, [r["tokens"] for r in requests], **options)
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
        defer_steps = getattr(self, "_prefill_defer_steps", None)
        if defer_steps is not None:
            defer_steps[lane] = 0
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
        if hasattr(self.cost, "head_fractions"):
            cost.head_fractions = self.cost.head_fractions.copy()
        if hasattr(self.cost, "draft_head_ms"):
            cost.draft_head_ms = self.cost.draft_head_ms.copy()
        if getattr(self.args, "tree_budget", 0):
            return lambda response: cost.select_tree(
                response["tree"], remaining, context, peer, self.args.auto_overlap_margin,
                policy=getattr(self.args, "tree_cut_policy", "uniform-prefix"),
            )

        limits = [min(self.args.block_size, n) for n in remaining]
        return partial(
            self._select_chain, cost, lane, limits, context, peer, requests, output_lens,
        )

    def _select_chain(
        self, cost, lane, limits, context, peer, requests, output_lens, response,
    ):
        offered = response.get("draft_candidate_limits")
        if offered is not None:
            if len(offered) != len(limits) or any(
                type(n) is not int or not 0 <= n < limit
                for n, limit in zip(offered, limits)
            ):
                raise RuntimeError("drafter returned invalid projected candidate lengths")
            # Unprojected rows have no token. Excluding them before ranking
            # is necessary even if their placeholder confidence is zero.
            limits = [n + 1 for n in offered]
        confidence = response["confidence"]
        if self.online_calibrator is not None:
            confidence = self.online_calibrator.predict(confidence, lane=lane)
        slo = None
        if self.cut_policy != "cut":
            now = time.perf_counter()
            slo = [
                request_state(
                    request, n, now,
                    greedy=self.cut_policy in ("cut-greedy", "cut-feedback", "cut-goodput"),
                    feedback=self.cut_policy == "cut-feedback",
                    rescue=self.cut_policy == "cut-goodput",
                )
                for request, n in zip(requests, output_lens)
            ]
        peer_ratio = 1.0
        if (
            getattr(self, "draft_cut", None) is not None
            and hasattr(self, "_last_draft_row_ratio")
            and len(self._last_draft_row_ratio) > 1
        ):
            peer_ratio = self._last_draft_row_ratio[1 - lane]
        peer_aux_ms = (
            getattr(cost, "aux_post_ms", 0.0)
            if getattr(self, "async_overlap", None) == "on"
            else 0.0
        )
        return cost.select(
            confidence, limits, context, peer, self.args.auto_overlap_margin,
            objective="tbo_period", slo=slo, slo_max_tokens=self.slo_max_tokens,
            slo_reserve_ratio=self.slo_reserve_ratio,
            slo_rescue_max=self.slo_rescue_max, slo_rescue_extra=self.slo_rescue_extra,
            cut_policy=self.cut_policy,
            peer_draft_row_ratio=peer_ratio,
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
            tree_metadata = response.get("tree")
            if getattr(self.args, "tree_budget", 0):
                if tree_metadata is None:
                    raise RuntimeError("tree target received a chain proposal")
                limits = (
                    [
                        1 + sum(d < available for d in depths[1:length])
                        for depths, length, available in zip(
                            tree_metadata["depths"],
                            tree_metadata["node_lens"],
                            remaining,
                        )
                    ]
                    if self.cost is not None
                    and getattr(self.args, "tree_cut_policy", "uniform-prefix")
                    == "global"
                    else list(tree_metadata["node_lens"])
                )
            else:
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
                if "goodput" in decision:
                    for slot, plan in zip(batch["ids"], decision["goodput"]["plans"]):
                        self.members[slot]["rescue"] = plan
                        if plan is not None and plan.extra > 0:
                            self.members[slot]["rescue_touched"] = True
                local_plan_ms = (time.perf_counter() - select_start) * 1000
                self.stats["cut_select_wall_ms"] += local_plan_ms
                self.stats["predicted_commits"] += decision["expected_mat"] * len(batch["ids"])
                self.stats["predicted_verify_ms"] += decision["estimated_verify_ms"]
                self.stats["selected_verify_below_draft_steps"] += int(
                    decision["estimated_verify_ms"] < decision["estimated_draft_ms"])
                reasons = self.stats["cut_reason_histogram"]
                reasons[decision["reason"]] = reasons.get(decision["reason"], 0) + 1
            else:
                keep = (
                    list(tree_metadata["node_lens"])
                    if tree_metadata is not None
                    else [self.args.block_size] * len(batch["ids"])
                )
            if tree_metadata is not None:
                if decision is not None:
                    tree_metadata = dict(
                        tree_metadata, selected_nodes=decision["selected_nodes"]
                    )
                result = self.executor.verify(
                    batch, keep, candidates, tree_metadata=tree_metadata
                )
            else:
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
            if self.online_calibrator is not None:
                self.online_calibrator.observe(
                    result["per_request_commits"], result["per_request_keep"], lane=lane,
                )
            if tree_metadata is None:
                commits, actual_keep = result["per_request_commits"], result["per_request_keep"]
                boundary = result["per_request_boundary_accept"]
                if "draft_candidate_limits" in response:
                    boundary = [accept if keep <= offered else 0 for accept, keep, offered
                                in zip(boundary, actual_keep, response["draft_candidate_limits"])]
                    result["per_request_boundary_accept"] = boundary
                extendable = sum(b for b, a, r in zip(boundary, commits, remaining) if a < r)
                self.stats["boundary_accept_rounds"] += extendable
                self.stats["oracle_extra_commits"] += min(
                    sum(k - a for k, a in zip(actual_keep, commits)), extendable)
                if decision is not None and "feedback" in decision:
                    feedback = decision["feedback"]
                    self.stats["feedback_candidate_rounds"] += feedback["candidates"]
                    for slot, a, k, base, predicted, chosen, edge in zip(
                        batch["ids"], commits, actual_keep, feedback["base_keep"],
                        feedback["expected_extra"], feedback["selected"], boundary,
                    ):
                        extra, lost = observe_feedback(
                            self.members[slot], a, k, base, predicted, chosen, edge)
                        self.stats["feedback_boosted_rounds"] += int(k > base)
                        self.stats["feedback_extra_positions"] += max(0, k - base)
                        self.stats["feedback_donated_positions"] += max(0, base - k)
                        self.stats["feedback_extra_commits"] += extra
                        self.stats["feedback_donor_lost_commits"] += lost
                if decision is not None and "goodput" in decision:
                    goodput = decision["goodput"]
                    self.stats["goodput_candidate_rounds"] += goodput["candidates"]
                    self.stats["goodput_admitted_rounds"] += goodput["admitted"]
                    self.stats["goodput_released_rounds"] += goodput["released"]
                    self.stats["goodput_abandoned_rounds"] += goodput["abandoned"]
                    self.stats["goodput_unspent_positions"] += goodput["unspent"]
                    self.stats["goodput_donor_lost_commits"] += goodput["donor_loss"]
                    for slot, a, k, base, predicted, chosen in zip(
                        batch["ids"], commits, actual_keep, goodput["base_keep"],
                        goodput["expected_extra"], goodput["selected"],
                    ):
                        self.stats["goodput_extra_commits"] += observe_goodput(
                            self.members[slot], a, k, base, predicted, chosen)
                        self.stats["goodput_extra_positions"] += max(0, k - base)
                        self.stats["goodput_donated_positions"] += max(0, base - k)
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
            if hasattr(self, "_last_peer_verify_ms"):
                v_ms = result.get("verify_wall_ms", 0.0)
                if v_ms > 0:
                    prev_v = self._last_peer_verify_ms[lane]
                    self._last_peer_verify_ms[lane] = (
                        v_ms if prev_v == 0.0 else 0.7 * prev_v + 0.3 * v_ms
                    )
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
            if self.acceptance_trace is not None:
                self.acceptance_trace.record(self, lane, batch, response, result)
            discarded = stop_at_eos(
                self.members,
                batch,
                [len(output) - n for output, n in zip(batch["output"], commits)],
                self.eos_token_ids,
            )
            self.stats["eos_discarded_tokens"] += discarded
            self._update_draft_cut_history(batch, response, actual_keep)
            if decision is not None and self.pending_lane is not None:
                # Update the contention model using the peer that actually ran.
                self.pending_choices.append(
                    dict(decision, peer_geometry=self.draft_geometry(self.pending_lane))
                )
            phase_ms = (decision["estimated_period_ms"]
                        if self.cut_policy in ("cut-greedy", "cut-feedback", "cut-goodput")
                        and decision is not None else None)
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
        if getattr(args, "acceptance_profile", None):
            import json
            from pathlib import Path

            quality = json.loads(Path(args.acceptance_profile).read_text())
            if quality.get("format") != "pre_draft_quality_v1":
                raise ValueError("expected a pre_draft quality calibration profile")
            if any(
                quality.get(key) != getattr(args, key)
                for key in ("model", "draft_model", "block_size")
            ):
                raise ValueError("acceptance calibration model or block size differs")
            args.acceptance_records = quality["acceptance_calibration"]
        if getattr(args, "quality_datasets", None):
            from .quality import probe

            args.quality_profile = probe(executor, client, args, rank, shared)
            args.acceptance_records = args.quality_profile["acceptance_calibration"]
        profile = (
            calibrate(executor, client, args, rank, shared)
            if args.verify_cut == "auto"
            or (args.execution_mode == "pre_draft" and args.pre_draft_branches == "auto")
            or (
                args.execution_mode == "sbo_spectre"
                and args.sbo_spectre_retry_fail_ratio is None
            )
            else None
        )
        if args.execution_mode == "pre_draft":
            from .pre_draft import PreDraftScheduler

            scheduler_class = PreDraftScheduler
        elif args.execution_mode == "sbo_spectre":
            from .sbo_spectre import SboSpectreScheduler

            scheduler_class = SboSpectreScheduler
        else:
            scheduler_class = TwoMicroBatchScheduler
        scheduler = scheduler_class(executor, client, args, rank, events, profile)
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
                        bcast_resp.pop("draft_cut_swap_stats", None)
                        if "cut_decision" in bcast_resp and scheduler.online_calibrator is None:
                            bcast_resp.pop("confidence", None)
                        if cand_cpu is not None:
                            cand_wire = ("_bin_cand", cand_cpu.tobytes(), cand_cpu.shape)
                        else:
                            cand_wire = candidates.cpu().tolist()
                        payload = bcast_resp, cand_wire
            messages, payload = shared((messages, payload), rank)
            if local_payload is not None:
                payload = local_payload
            single_batch = args.execution_mode in ("pre_draft", "sbo_spectre")
            if single_batch:
                scheduler.controls(messages)
                if scheduler.stopping:
                    break
                progress = scheduler.prefill()
                progress = scheduler.dispatch() or progress
                progress = scheduler.verify() or progress
                progress = scheduler.accept_ready(payload) or progress
            else:
                scheduler.accept_ready(payload)
                scheduler.controls(messages)
                if scheduler.stopping:
                    break
                progress = scheduler.maybe_merge_tail()
                progress = scheduler.dispatch() or progress
                progress = scheduler.prefill() or progress
                progress = scheduler.dispatch() or progress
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
