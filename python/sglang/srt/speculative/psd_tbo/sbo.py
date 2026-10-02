"""Shared single-batch admission for SBO-suffix and SBO-spectre."""

from collections import deque
from dataclasses import dataclass

from .scheduler import apply_controls, merge_batches, select_batch, stop_at_eos


def padded(values, width, fill):
    values = list(values)
    return values + [fill] * (width - len(values))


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
        them under the new prefix. ``strict`` is used by quality controls.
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


class SingleBatchScheduler:
    """Shared admission, streaming, cancellation and slot lifecycle."""

    def __init__(self, executor, client, args, rank, events):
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
        # The sampler's own stop set, so a PSD request ends where the sglang
        # engine's would; only requests that did not ask for ignore_eos use it.
        self.eos_token_ids = frozenset(executor.runner.model_config.hf_eos_token_id)
        self.stopping = False

    def metrics(self):
        from .cuda_graph import execution_config

        return dict(
            self.stats, execution=execution_config(self.args),
            verify_graph_grid=getattr(self.executor, "verify_graph_grid", lambda: [])(),
            verify_timer="host forward and commit submission; packet completion uses CUDA producer events",
        )

    def emit(self, event):
        if self.rank == 0:
            self.events.put(event)

    def controls(self, messages):
        apply_controls(self, messages)

    def record_verify(self, request, commits, kept, eligible, available):
        request["verify_ct"] += 1
        request["correct"] += commits - 1
        request["kept"] += kept
        request["eligible"] += eligible
        request["available"] += available

    def note_rpc_window(self, verify_start_ns, verify_end_ns, rpc_start_ns, rpc_end_ns):
        overlap_ns = max(0, min(verify_end_ns, rpc_end_ns) - max(verify_start_ns, rpc_start_ns))
        wait_ns = max(0, rpc_end_ns - verify_end_ns)
        self.stats["rpc_verify_overlap_ms"] = (
            self.stats.get("rpc_verify_overlap_ms", 0.0) + overlap_ns / 1e6
        )
        self.stats["target_wait_draft_ms"] = (
            self.stats.get("target_wait_draft_ms", 0.0) + wait_ns / 1e6
        )

    def charge_overhead(self, overhead):
        self.stats["scheduler_overhead_ms"] += overhead
        self.overhead_ms = 0.95 * self.overhead_ms + 0.05 * overhead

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
