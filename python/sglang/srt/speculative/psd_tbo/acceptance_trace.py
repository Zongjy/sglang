"""Opt-in CPU-only, per-request chain verification trace for offline analysis.

SGLANG_PSD_ACCEPTANCE_TRACE names a new JSONL file. Warmup is excluded using
the scheduler's existing reset-metrics boundary. This is diagnostic I/O, so
trace-enabled runs should not be compared with production throughput runs.
"""

import hashlib
import json
import os
from pathlib import Path


class AcceptanceTrace:
    @classmethod
    def from_environment(cls, rank, args):
        path = os.getenv("SGLANG_PSD_ACCEPTANCE_TRACE")
        if rank != 0 or not path:
            return None
        if getattr(args, "tree_budget", 0):
            raise ValueError("acceptance trace supports chain verification only")
        return cls(path, args)

    def __init__(self, path, args):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", buffering=1024 * 1024)
        self.rows = 0
        self.batches = 0
        self.file.write(json.dumps(dict(
            type="metadata", schema="psd_acceptance_trace_v1",
            model=args.model, draft_model=args.draft_model,
            window=args.block_size, execution_mode=args.execution_mode,
            verify_cut=args.verify_cut, max_running_requests=args.max_running_requests,
            acceptance_includes_bonus=True, warmup_excluded=True,
        )) + "\n")
        self.file.flush()

    def record(self, scheduler, lane, batch, response, result):
        if scheduler.includes_warmup:
            return
        rows = []
        confidences = response["confidence"]
        available = response.get("draft_candidate_limits")
        for i, (slot, count, kept) in enumerate(zip(
            batch["ids"], result["per_request_commits"], result["per_request_keep"]
        )):
            request = scheduler.members[slot]
            output = batch["output"][i]
            start = len(output) - count
            state = request.get("_acceptance_trace")
            if state is None:
                state = dict(
                    prompt_sha256=hashlib.sha256(
                        json.dumps(request["tokens"], separators=(",", ":")).encode()
                    ).hexdigest(),
                    first_eos=None,
                )
                request["_acceptance_trace"] = state
                scan_start = 0  # Also inspect the token emitted by prefill.
            else:
                scan_start = start
            if state["first_eos"] is None:
                state["first_eos"] = next((
                    j for j in range(scan_start, len(output))
                    if output[j] in scheduler.eos_token_ids
                ), None)
            if len(confidences[i]) != scheduler.executor.window - 1:
                raise ValueError("trace confidence width differs from draft window")
            rows.append(dict(
                type="verify", request_id=request["rid"],
                prompt_sha256=state["prompt_sha256"],
                prompt_tokens=len(request["tokens"]),
                round=request["verify_ct"], step=scheduler.stats["steps"],
                lane=lane, batch_size=len(batch["ids"]),
                active_requests=len(scheduler.members),
                output_start=start, context_length=batch["prefix"][i] - count,
                output_limit=request["limit"], keep=kept, advance=count,
                accepted_drafts=count - 1, confidence=confidences[i],
                projected_draft_prefix=(available[i] if available is not None
                                        else scheduler.executor.window - 1),
                output_tokens=output[start:],
                first_eos_output_index=state["first_eos"],
                ignore_eos=request["ignore_eos"],
                output_limit_truncated=request["limit"] - start < scheduler.executor.window,
                verify_wall_ms=result.get("verify_wall_ms"),
            ))
        self.file.write("".join(
            json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
            for row in rows
        ))
        self.rows += len(rows)
        self.batches += 1
        if self.batches % 64 == 0:
            self.flush()

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()
