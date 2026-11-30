#!/usr/bin/env python3
"""SBO-spectre-style online benchmark client for SGLang.

Requests arrive according to a Poisson process and are admitted through a
client-side FIFO concurrency cap. Prompts come from converted ShareGPT JSONL,
keep their full length unless a positive token cap is supplied. Generation stops
at EOS by default; `--ignore-eos` explicitly requests fixed-length output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field as dataclass_field
from itertools import groupby
from pathlib import Path

import httpx

from sweep import LoadPoint

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "dataset" / "sharegpt.jsonl"
DEFAULT_LOAD_POINTS = "4:2:16,8:4:32,16:8:64,32:16:128,64:32:256,128:64:512"
FIXED_BATCH_START_PROGRESS = 128
FIXED_BATCH_END_PROGRESS = 384
FIXED_BATCH_MIN_REQUEST_PROGRESS = 32


def parse_load_points(value: str) -> list[LoadPoint]:
    points = []
    for chunk in value.split(","):
        fields = chunk.strip().split(":")
        if len(fields) != 3:
            raise ValueError(f"bad load point {chunk!r}; expected concurrency:qps:num_requests")
        point = LoadPoint(int(fields[0]), float(fields[1]), int(fields[2]))
        if point.max_concurrency < 1 or math.isnan(point.request_rate_rps) or point.request_rate_rps <= 0 or point.num_requests < 1:
            raise ValueError(f"invalid load point {chunk!r}")
        points.append(point)
    return points


@dataclass
class RequestResult:
    request_index: int
    scheduled_offset_s: float
    dispatch_offset_s: float
    ttft_s: float | None
    e2e_s: float | None
    completion_offset_s: float | None
    stream_close_s: float
    tpot_s: float | None
    completion_tokens: int | None
    prompt_tokens: int | None
    accept_length: float | None
    server_accept_length: float | None
    verify_cut_keep_ratio: float | None
    spec_verify_ct: int | None
    spec_num_correct_drafts: int | None
    error: str | None = None
    # Mean verified positions per decode step, including the anchor.
    spec_cap_length: float | None = None
    source_dataset: str | None = None
    source_index: int | None = None
    tpot_slo_ms: float | None = None
    slo_attained: bool | None = None
    # (client receive time since dispatch, cumulative output token count).
    # One event can release several tokens together in speculative decoding.
    token_events: list[tuple[float, int]] = dataclass_field(default_factory=list)
    tbt_p90_s: float | None = None
    tbt_p99_s: float | None = None
    tbt_slo_ms: float | None = None


@dataclass
class PointSummary:
    label: str
    max_concurrency: int
    request_rate_rps: float | None
    num_requests: int
    completed: int
    measurement_duration_s: float
    output_throughput_tok_s: float
    request_throughput_req_s: float
    ttft_p50_s: float | None
    ttft_p99_s: float | None
    mean_tpot_s: float | None
    tpot_p50_s: float | None
    tpot_p90_s: float | None
    tpot_p99_s: float | None
    mean_accept_length: float | None
    request_mean_accept_length: float | None
    accept_length_p50: float | None
    accept_length_p90: float | None
    accept_length_p99: float | None
    mean_verify_cut_keep_ratio: float | None
    weighted_verify_cut_keep_ratio: float | None
    spec_metric_requests: int
    total_spec_verify_ct: int
    total_spec_num_correct_drafts: int
    peak_active: int
    max_queue: int
    arrivals_at_cap: int
    # Weighted by verify count, using only requests that report this metric.
    mean_spec_cap_length: float | None = None
    # Actual emitted decode tokens per request verification round, excluding prefill.
    mean_decode_advance: float | None = None
    arrival_process: str = "poisson"
    slo_requests: int = 0
    slo_attained: int = 0
    slo_attainment_pct: float | None = None
    goodput_tok_s: float | None = None
    slo_metric: str | None = None
    # Pooled token intervals, not percentiles across request mean TPOTs.
    tbt_p90_s: float | None = None
    tbt_p99_s: float | None = None

    # The steady modes window output throughput. Latency, request rate,
    # MAT and the other counters still cover the whole workload.
    fixed_batch: bool = False
    fixed_batch_start_s: float | None = None
    fixed_batch_end_s: float | None = None
    fixed_batch_output_tokens: int | None = None
    fixed_batch_min_request_progress: int | None = None
    steady_concurrency: bool = False
    steady_concurrency_start_s: float | None = None
    steady_concurrency_end_s: float | None = None
    steady_concurrency_output_tokens: int | None = None
    e2e_measurement_duration_s: float | None = None
    e2e_output_throughput_tok_s: float | None = None


@dataclass(frozen=True)
class FixedBatchWindow:
    start_s: float
    end_s: float
    output_tokens: int


def _validated_token_events(row: dict) -> list[tuple[float, int]]:
    """Return benchmark-relative times and cumulative output counts."""
    request_index = row["request_index"]
    events = row.get("token_events")
    completion_tokens = row.get("completion_tokens")
    if (
        row.get("error") is not None
        or not isinstance(completion_tokens, int)
        or completion_tokens < 1
        or not events
    ):
        raise ValueError(f"request {request_index} failed or has no output token events")
    dispatch_s = row.get("dispatch_offset_s")
    completion_s = row.get("completion_offset_s")
    if not all(
        isinstance(t, (int, float)) and math.isfinite(t) and t >= 0
        for t in (dispatch_s, completion_s)
    ):
        raise ValueError(f"request {request_index} has invalid dispatch or completion timestamps")

    absolute_events = []
    previous_count = 0
    previous_elapsed_s = 0.0
    for elapsed_s, count in events:
        if (
            not isinstance(elapsed_s, (int, float))
            or not math.isfinite(elapsed_s)
            or elapsed_s < previous_elapsed_s
            or not isinstance(count, int)
            or not previous_count < count <= completion_tokens
        ):
            raise ValueError(f"request {request_index} has non-monotonic token events")
        absolute_events.append((dispatch_s + elapsed_s, count))
        previous_count = count
        previous_elapsed_s = elapsed_s
    if previous_count != completion_tokens or completion_s != absolute_events[-1][0]:
        raise ValueError(f"request {request_index} has an inconsistent final token event")
    return absolute_events


def score_fixed_batch(
    rows: list[dict], concurrency: int, max_tokens: int
) -> FixedBatchWindow:
    """Score committed tokens while all requests are decoding in one cohort."""
    if concurrency < 1 or len(rows) != concurrency or {
        row.get("request_index") for row in rows
    } != set(range(concurrency)):
        raise ValueError(f"expected exactly {concurrency} distinct requests in the fixed cohort")
    if max_tokens <= FIXED_BATCH_END_PROGRESS:
        raise ValueError(f"fixed-batch output cap must exceed {FIXED_BATCH_END_PROGRESS} tokens")

    changes = []
    latest_ready_s = 0.0
    earliest_finish_s = math.inf
    for row in rows:
        request_index = row["request_index"]
        if row.get("completion_tokens") != max_tokens:
            raise ValueError(f"request {request_index} did not generate {max_tokens} tokens")
        events = _validated_token_events(row)
        previous_count = 0
        for timestamp_s, count in events:
            changes.append((timestamp_s, count - previous_count))
            if previous_count < FIXED_BATCH_MIN_REQUEST_PROGRESS <= count:
                latest_ready_s = max(latest_ready_s, timestamp_s)
            previous_count = count
        earliest_finish_s = min(earliest_finish_s, events[-1][0])

    # Multiple tokens, and sometimes multiple requests, share a receive time.
    # Use whole timestamp groups at both progress boundaries.
    start_progress = concurrency * FIXED_BATCH_START_PROGRESS
    end_progress = concurrency * FIXED_BATCH_END_PROGRESS
    total = 0
    start_s = None
    for timestamp_s, group in groupby(sorted(changes), key=lambda change: change[0]):
        total += sum(increment for _, increment in group)
        if start_s is None and total >= start_progress:
            if timestamp_s < latest_ready_s:
                raise ValueError(
                    "at least one request is still ramping up when the fixed-batch window opens "
                    f"(window start {timestamp_s:.3f}s, last ready {latest_ready_s:.3f}s)"
                )
            start_s, start_tokens = timestamp_s, total
        if total >= end_progress:
            if timestamp_s >= earliest_finish_s or timestamp_s <= start_s:
                raise ValueError(
                    "the fixed cohort is not active for the entire window "
                    f"(window end {timestamp_s:.3f}s, first completion {earliest_finish_s:.3f}s)"
                )
            return FixedBatchWindow(start_s, timestamp_s, total - start_tokens)
    raise ValueError("the fixed cohort did not reach the final window boundary")


def score_steady_concurrency(rows: list[dict], concurrency: int) -> FixedBatchWindow:
    """Score tokens from the initial set's last first token to the final dispatch."""
    if concurrency < 1 or len(rows) <= concurrency:
        raise ValueError(f"steady concurrency C={concurrency} requires more than C requests")
    if {row.get("request_index") for row in rows} != set(range(len(rows))):
        raise ValueError(f"expected {len(rows)} distinct request indices")

    streams = []
    for row in rows:
        events = _validated_token_events(row)
        streams.append((row["dispatch_offset_s"], row["request_index"], events))
    streams.sort(key=lambda stream: (stream[0], stream[1]))

    start_s = max(events[0][0] for _, _, events in streams[:concurrency])
    end_s = streams[-1][0]
    if end_s <= start_s:
        raise ValueError(
            "the final dispatch precedes or coincides with the initial set's last first token "
            f"(window start {start_s:.3f}s, final dispatch {end_s:.3f}s)"
        )

    output_tokens = 0
    for _, _, events in streams:
        previous_count = 0
        for timestamp_s, count in events:
            if timestamp_s > end_s:
                break
            if timestamp_s > start_s:
                output_tokens += count - previous_count
            previous_count = count
    if output_tokens == 0:
        raise ValueError("no output token events occurred in the steady-concurrency window")
    return FixedBatchWindow(start_s, end_s, output_tokens)


class MetricState:
    def __init__(self) -> None:
        self.first_token_s = self.last_token_s = None
        self.token_events = []
        self.completion_tokens = self.prompt_tokens = None
        self.server_accept_length = self.verify_cut_keep_ratio = None
        self.spec_verify_ct = self.spec_num_correct_drafts = None
        self.spec_cap_length = None
        self.finish_reason = None
        self.finished = False

    def observe(self, meta: dict, elapsed: float) -> None:
        n = meta.get("completion_tokens")
        if isinstance(n, int) and n >= 0:
            previous = self.completion_tokens or 0
            if n < previous:
                raise ValueError("completion_tokens decreased")
            if n > previous:
                if self.first_token_s is None:
                    self.first_token_s = elapsed
                self.last_token_s = elapsed
                self.token_events.append((elapsed, n))
            self.completion_tokens = n
        p = meta.get("prompt_tokens")
        if isinstance(p, int) and p >= 0:
            self.prompt_tokens = p
        for field in ("spec_verify_ct", "spec_num_correct_drafts"):
            value = meta.get(field)
            if isinstance(value, int) and value >= 0:
                old = getattr(self, field)
                if old is not None and value < old:
                    raise ValueError(f"{field} decreased")
                setattr(self, field, value)
        if meta.get("spec_accept_length") is not None:
            self.server_accept_length = float(meta["spec_accept_length"])
        keep_ratio = meta.get("spec_verify_cut_keep_ratio", meta.get("spec_dcut_keep_ratio"))
        if keep_ratio is not None:
            self.verify_cut_keep_ratio = float(keep_ratio)
        if meta.get("spec_cap_length") is not None:
            # Server metadata is a cumulative mean; retain the latest value.
            self.spec_cap_length = float(meta["spec_cap_length"])
        if meta.get("finish_reason") is not None:
            self.finish_reason = meta["finish_reason"]
            self.finished = True

    @property
    def accept_length(self):
        if not self.spec_verify_ct or self.spec_num_correct_drafts is None:
            return None
        return (self.spec_num_correct_drafts + self.spec_verify_ct) / self.spec_verify_ct

    @property
    def tpot_s(self):
        if self.first_token_s is None or self.last_token_s is None or not self.completion_tokens or self.completion_tokens <= 1:
            return None
        return (self.last_token_s - self.first_token_s) / (self.completion_tokens - 1)

    def error(self, expected_tokens: int, ignore_eos: bool = False) -> str | None:
        if not self.finished:
            return "stream ended without finish_reason"
        reason = self.finish_reason.get("type") if isinstance(self.finish_reason, dict) else self.finish_reason
        if ignore_eos:
            if self.completion_tokens != expected_tokens:
                return f"completion_tokens={self.completion_tokens}, expected={expected_tokens}"
            if reason != "length":
                return f"unexpected finish_reason type {reason!r}"
            return None
        # An EOS-stopped request is complete at any length up to the cap.
        if self.completion_tokens is None or not 0 < self.completion_tokens <= expected_tokens:
            return f"completion_tokens={self.completion_tokens}, expected at most {expected_tokens}"
        if reason not in ("length", "stop"):
            return f"unexpected finish_reason type {reason!r}"
        return None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] if lo == hi else values[lo] * (hi - position) + values[hi] * (position - lo)


def token_intervals(events):
    """Client-visible TBT: one gap per new burst, zero within a burst; no TTFT."""
    previous_time, previous_count = None, 0
    for elapsed, count in events:
        if previous_time is not None:
            yield elapsed - previous_time
        for _ in range(count - previous_count - 1):
            yield 0.0
        previous_time, previous_count = elapsed, count


def tbt_percentiles(intervals):
    """Nearest-rank P90/P99; P99 <= tau iff <= floor(N/100) samples exceed tau."""
    values = sorted(intervals)
    if not values:
        return None, None
    return tuple(values[(q * len(values) + 99) // 100 - 1] for q in (90, 99))


async def iter_sse_data(response: httpx.Response):
    buffer = bytearray()
    async for chunk in response.aiter_bytes():
        received = time.perf_counter()
        buffer.extend(chunk)
        while True:
            indexes = [i for i in (buffer.find(b"\n\n"), buffer.find(b"\r\n\r\n")) if i >= 0]
            if not indexes:
                break
            boundary = min(indexes)
            delimiter = 4 if buffer[boundary:boundary + 4] == b"\r\n\r\n" else 2
            event = bytes(buffer[:boundary]).replace(b"\r\n", b"\n")
            del buffer[:boundary + delimiter]
            lines = [line[5:].lstrip() for line in event.split(b"\n") if line.startswith(b"data:")]
            if lines:
                yield b"\n".join(lines), received
    if buffer.strip(b"\r\n"):
        raise ValueError("incomplete SSE event")


def render_chat(tokenizer, user_text: str) -> str:
    """Apply the target chat template with thinking off (Qwen3 default is on)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_prompt(tokenizer, messages, max_tokens, *, recent=False):
    """Render the full prompt; a positive cap optionally truncates its tokens."""
    if max_tokens < 0:
        raise ValueError("prompt cap must be nonnegative (0 means unlimited)")
    text = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    original_tokens = len(ids)
    if max_tokens and len(ids) > max_tokens:
        marker = "BENCHMARK_CONTENT_MARKER"
        template = render_chat(tokenizer, marker)
        suffix = tokenizer.encode(template.split(marker, 1)[1], add_special_tokens=False)
        if len(suffix) >= max_tokens:
            raise ValueError("prompt cap is smaller than the chat generation suffix")
        ids = ids[-max_tokens:] if recent else ids[:max_tokens - len(suffix)] + suffix
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        while len(tokenizer.encode(text, add_special_tokens=False)) > max_tokens:
            ids = ids[1:]
            text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, original_tokens, len(tokenizer.encode(text, add_special_tokens=False))


def load_prompts(path: Path, limit: int, max_tokens: int, tokenizer, *, with_metadata=False, warmup=None):
    prompts, metadata = [], []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category") != "conversation":
                continue
            if warmup is not None and row.get("is_warmup", False) != warmup:
                continue
            if isinstance(row.get("rendered_prompt"), str):
                text = row["rendered_prompt"]
                size = len(tokenizer.encode(text, add_special_tokens=False))
                if not text.strip() or size < 1 or (max_tokens and size > max_tokens):
                    raise ValueError(f"Prepared prompt has {size} tokens; limit={max_tokens}")
                if row.get("prompt_tokens") not in (None, size):
                    raise ValueError("Prepared prompt tokenizer does not match benchmark tokenizer")
            else:
                messages = row.get("messages")
                if not messages:
                    turns = row.get("turns") or []
                    if not turns or not isinstance(turns[0], str) or not turns[0].strip():
                        continue
                    messages = [dict(role="user", content=turns[0])]
                text, _, _ = render_prompt(tokenizer, messages, max_tokens,
                    recent=row.get("source_dataset") in ("sharegpt", "arena"))
            labels = [row[key] for key in ("tpot_slo_ms", "tbt_slo_ms") if row.get(key) is not None]
            if len(labels) > 1 or any(
                not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                for value in labels
            ):
                raise ValueError("Use one finite positive TPOT or P99 TBT SLO per request")
            prompts.append(text)
            metadata.append({key: row[key] for key in (
                "source_dataset", "source_index", "tpot_slo_ms", "tbt_slo_ms", "arrival_offset_s"
            ) if key in row})
            if len(prompts) >= limit:
                break
    if len(prompts) < limit:
        raise RuntimeError(f"only {len(prompts)} prompts available in {path}, need {limit}")
    return (prompts, metadata) if with_metadata else prompts


async def request_once(client, prompt, index, scheduled, benchmark_started, config, metadata=None):
    metrics = MetricState()
    started = time.perf_counter()
    dispatch = started - benchmark_started
    error = None
    try:
        payload = {"text": prompt, "sampling_params": {"temperature": config.temperature, "top_p": config.top_p, "top_k": -1, "max_new_tokens": config.max_tokens, "ignore_eos": config.ignore_eos}, "stream": True}
        if getattr(config, "send_slo", False) and metadata and metadata.get("tpot_slo_ms") is not None:
            payload["tpot_slo_ms"] = metadata["tpot_slo_ms"]
        async with client.stream("POST", "/generate", json=payload) as response:
            response.raise_for_status()
            async for raw, received in iter_sse_data(response):
                if not raw or raw.strip() == b"[DONE]":
                    continue
                chunk = json.loads(raw)
                metrics.observe(chunk.get("meta_info") or {}, received - started)
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)
    close = time.perf_counter() - started
    error = error or metrics.error(config.max_tokens, config.ignore_eos)
    completion_offset = dispatch + metrics.last_token_s if error is None and metrics.last_token_s is not None else None
    result = RequestResult(index, scheduled, dispatch, metrics.first_token_s, metrics.last_token_s, completion_offset, close, metrics.tpot_s, metrics.completion_tokens, metrics.prompt_tokens, metrics.accept_length, metrics.server_accept_length, metrics.verify_cut_keep_ratio, metrics.spec_verify_ct, metrics.spec_num_correct_drafts, error, spec_cap_length=metrics.spec_cap_length)
    result.token_events = metrics.token_events
    result.tbt_p90_s, result.tbt_p99_s = tbt_percentiles(token_intervals(result.token_events))
    metadata = metadata or {}
    for name in ("source_dataset", "source_index", "tpot_slo_ms", "tbt_slo_ms"):
        setattr(result, name, metadata.get(name))
    if result.tpot_slo_ms is not None:
        result.slo_attained = (error is None and result.tpot_s is not None
                               and result.tpot_s * 1000 <= result.tpot_slo_ms)
    elif result.tbt_slo_ms is not None:
        result.slo_attained = (error is None and result.tbt_p99_s is not None
                               and result.tbt_p99_s * 1000 <= result.tbt_slo_ms)
    return result


def arrival_offsets(point, metadata, seed):
    """Preserve existing Poisson arrivals unless every measured row has a trace time."""
    traced = [row.get("arrival_offset_s") for row in metadata[:point.num_requests]]
    if any(value is not None for value in traced):
        if (len(traced) != point.num_requests or any(
                not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 for t in traced)
                or any(b < a for a, b in zip(traced, traced[1:]))):
            raise ValueError("trace arrival offsets must be complete, finite, nonnegative and ordered")
        return traced, "trace"
    if math.isinf(point.request_rate_rps):
        return [0.0] * point.num_requests, "saturated"
    rng, offset, arrivals = random.Random(seed), 0.0, []
    for _ in range(point.num_requests):
        offset += rng.expovariate(point.request_rate_rps)
        arrivals.append(offset)
    return arrivals, "poisson"


def slo_metrics(results, duration):
    """All labeled requests form the denominator; failed requests never pass."""
    labeled = [r for r in results if r.tpot_slo_ms is not None or r.tbt_slo_ms is not None]
    passed = [r for r in labeled if r.error is None and r.slo_attained is True]
    return dict(requests=len(labeled), attained=len(passed),
                attainment_pct=100 * len(passed) / len(labeled) if labeled else None,
                goodput_tok_s=sum(r.completion_tokens or 0 for r in passed) / duration if labeled and duration > 0 else None)


async def run_point(config, point, prompts, metadata=None):
    metadata = metadata or [{} for _ in prompts]
    arrivals, arrival_process = arrival_offsets(point, metadata, config.seed)
    if arrival_process != "saturated":
        if getattr(config, "fixed_batch", False):
            raise ValueError("--fixed-batch requires saturated arrivals without a timed trace")
        if getattr(config, "steady_concurrency", False):
            raise ValueError("--steady-concurrency requires saturated arrivals without a timed trace")
    count = min(point.max_concurrency, point.num_requests)
    queue, results = asyncio.Queue(), []
    active = peak_active = max_queue = arrivals_at_cap = 0
    clients = [httpx.AsyncClient(base_url=config.url, timeout=httpx.Timeout(config.request_timeout_s), limits=httpx.Limits(max_connections=1, max_keepalive_connections=1)) for _ in range(count)]
    started = time.perf_counter()

    async def worker(client):
        nonlocal active, peak_active
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done(); return
            prompt, index, scheduled = item
            active += 1; peak_active = max(peak_active, active)
            try:
                results.append(await request_once(client, prompt, index, scheduled, started, config, metadata[index]))
            finally:
                active -= 1; queue.task_done()

    try:
        tasks = [asyncio.create_task(worker(client)) for client in clients]
        for index, (prompt, scheduled) in enumerate(zip(prompts[:point.num_requests], arrivals)):
            delay = started + scheduled - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            depth = queue.qsize()
            arrivals_at_cap += int(active >= point.max_concurrency or depth > 0)
            max_queue = max(max_queue, depth)
            queue.put_nowait((prompt, index, scheduled))
        for _ in clients:
            queue.put_nowait(None)
        await queue.join(); await asyncio.gather(*tasks)
    finally:
        await asyncio.gather(*(client.aclose() for client in clients), return_exceptions=True)

    results.sort(key=lambda item: item.request_index)
    good = [item for item in results if item.error is None]
    duration = max((item.completion_offset_s for item in good if item.completion_offset_s is not None), default=time.perf_counter() - started)
    total_tokens = sum(item.completion_tokens or 0 for item in good)
    ttft = [item.ttft_s for item in good if item.ttft_s is not None]
    tpot = [item.tpot_s for item in good if item.tpot_s is not None]
    spec = [item for item in good if item.spec_verify_ct and item.spec_num_correct_drafts is not None]
    accepts = [item.accept_length for item in spec if item.accept_length is not None]
    verify_cut = [item for item in spec if item.verify_cut_keep_ratio is not None]
    verify = sum(item.spec_verify_ct or 0 for item in spec)
    correct = sum(item.spec_num_correct_drafts or 0 for item in spec)
    cap_metrics = [item for item in good if item.spec_cap_length is not None and item.spec_verify_ct]
    cap_verify_ct = sum(item.spec_verify_ct for item in cap_metrics)
    mean_spec_cap_length = (
        sum(item.spec_cap_length * item.spec_verify_ct for item in cap_metrics) / cap_verify_ct
        if cap_verify_ct else None
    )
    summary = PointSummary(config.label, point.max_concurrency, point.request_rate_rps, point.num_requests, len(good), duration, total_tokens / duration if duration else 0, len(good) / duration if duration else 0, percentile(ttft, .5), percentile(ttft, .99), sum(tpot) / len(tpot) if tpot else None, percentile(tpot, .5), percentile(tpot, .9), percentile(tpot, .99), (correct + verify) / verify if verify else None, sum(accepts) / len(accepts) if accepts else None, percentile(accepts, .5), percentile(accepts, .9), percentile(accepts, .99), sum(item.verify_cut_keep_ratio for item in verify_cut) / len(verify_cut) if verify_cut else None, sum((item.verify_cut_keep_ratio or 0) * (item.spec_verify_ct or 0) for item in verify_cut) / sum(item.spec_verify_ct or 0 for item in verify_cut) if verify_cut and sum(item.spec_verify_ct or 0 for item in verify_cut) else None, len(spec), verify, correct, peak_active, max_queue, arrivals_at_cap, mean_spec_cap_length=mean_spec_cap_length)
    summary.mean_decode_advance = (
        sum(max(0, (item.completion_tokens or 0) - 1) for item in spec) / verify
        if verify else None
    )
    slo = slo_metrics(results, duration)
    summary.request_rate_rps = None if math.isinf(point.request_rate_rps) else point.request_rate_rps
    summary.arrival_process = arrival_process
    summary.slo_requests, summary.slo_attained = slo["requests"], slo["attained"]
    summary.slo_attainment_pct, summary.goodput_tok_s = slo["attainment_pct"], slo["goodput_tok_s"]
    summary.slo_metric = ("request_p99_tbt" if any(r.tbt_slo_ms is not None for r in results)
                          else "request_mean_tpot" if summary.slo_requests else None)
    summary.tbt_p90_s, summary.tbt_p99_s = tbt_percentiles(
        interval for item in good for interval in token_intervals(item.token_events)
    )
    return results, summary


async def warmup(config, point, prompts, output):
    """Learn on warmup labels, then reset only measurement counters."""
    concurrency = min(
        config.warmup_concurrency or point.max_concurrency,
        point.max_concurrency,
        max(1, len(prompts)),
    )
    report = {
        "requests": len(prompts), "max_tokens": config.warmup_max_tokens,
        "concurrency": concurrency, "temperature": config.temperature,
        "top_p": config.top_p, "top_k": -1, "ignore_eos": config.ignore_eos, "metrics_reset": False,
    }
    started = time.perf_counter()
    async with httpx.AsyncClient(
        base_url=config.url, timeout=httpx.Timeout(config.request_timeout_s),
        limits=httpx.Limits(max_connections=concurrency),
    ) as client:
        semaphore = asyncio.Semaphore(concurrency)

        async def generate(prompt):
            async with semaphore:
                response = await client.post("/generate", json={
                    "text": prompt, "stream": False,
                    "sampling_params": {
                        "temperature": config.temperature, "top_p": config.top_p,
                        "top_k": -1,
                        "max_new_tokens": config.warmup_max_tokens, "ignore_eos": config.ignore_eos,
                    },
                })
                response.raise_for_status()
                meta = response.json().get("meta_info", {})
                metrics = MetricState()
                metrics.observe(meta, 0.0)
                error = metrics.error(config.warmup_max_tokens, config.ignore_eos)
                if error:
                    raise RuntimeError(f"Incomplete warmup request: {error}; {meta}")

        await asyncio.gather(*(generate(prompt) for prompt in prompts))
        report["wall_seconds"] = time.perf_counter() - started
        # Keep fitted coefficients and pending fit statistics. Only metrics are
        # cleared, on an idle server, before the measured request clock starts.
        if getattr(config, "reset_psd_metrics", False):
            for attempt in range(50):
                response = await client.post("/reset_metrics")
                response.raise_for_status()
                if response.json().get("updated") is True:
                    break
                await asyncio.sleep(0.1)
            else:
                raise RuntimeError("PSD worker did not become idle after warmup")
            report["metrics_reset"] = True
            response = await client.get("/diagnostics")
            response.raise_for_status()
            metrics = response.json()
            if metrics["steps"] != 0 or metrics["includes_warmup"]:
                raise RuntimeError("PSD metrics reset was not reflected by diagnostics")
        if config.reset_verify_cut_metrics:
            for attempt in range(50):
                response = await client.post("/set_internal_state", json={
                    "server_args": {"speculative_reset_verify_cut_metrics": 1},
                })
                response.raise_for_status()
                replies = response.json()
                replies = replies if isinstance(replies, list) else [replies]
                if replies and all(
                    (r.get("updated") if isinstance(r, dict) else r) is True
                    for r in replies
                ):
                    break
                await asyncio.sleep(0.1)
            else:
                raise RuntimeError("Server refused to reset verify-cut metrics after warmup")
            report["metrics_reset"] = True
            response = await client.get("/server_info")
            response.raise_for_status()
            states = response.json().get("internal_states", [])
            collectors = [s.get("verify_cut_metrics", s.get("cut_metrics")) for s in states
                          if s.get("verify_cut_metrics", s.get("cut_metrics"))]
            if not collectors or any(
                m["decode_steps"] != 0 or m.get("includes_warmup", True)
                for m in collectors
            ):
                raise RuntimeError("Verify-cut metrics reset was not reflected by server_info")
            report["online_calibration"] = [
                s["online_acceptance_calibration"]
                for s in states if s.get("online_acceptance_calibration")
            ]
    (output / f"warmup_c{point.max_concurrency}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Warmup: " + json.dumps(report), flush=True)
    await asyncio.sleep(config.cooldown_s)


async def main_async(config):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer, revision=config.tokenizer_revision, trust_remote_code=True)
    measured_count = max(p.num_requests for p in config.points)
    path = Path(config.dataset)
    with path.open() as handle:
        marked = any("is_warmup" in json.loads(line) for line in handle if line.strip())
    if marked:
        prompts, metadata = load_prompts(path, measured_count, config.prompt_max_tokens,
                                        tokenizer, with_metadata=True, warmup=False)
        if config.warmup_requests:
            extra, meta = load_prompts(path, config.warmup_requests, config.prompt_max_tokens,
                                      tokenizer, with_metadata=True, warmup=True)
            prompts.extend(extra)
            metadata.extend(meta)
    else:
        prompts, metadata = load_prompts(path, measured_count + config.warmup_requests,
                                        config.prompt_max_tokens, tokenizer, with_metadata=True)
    if any(row.get("tbt_slo_ms") is not None for row in metadata):
        if config.send_slo:
            raise ValueError("The current SLO-first endpoint consumes mean TPOT, not P99 TBT")
        if any(row.get("tpot_slo_ms") is not None for row in metadata):
            raise ValueError("Use one SLO metric per benchmark point")
    output = Path(config.output_dir); output.mkdir(parents=True, exist_ok=True)
    summaries = []
    fixed_batch = getattr(config, "fixed_batch", False)
    steady_concurrency = getattr(config, "steady_concurrency", False)
    for point in config.points:
        await warmup(config, point, prompts[measured_count:], output)
        results, summary = await run_point(config, point, prompts, metadata)
        with (output / f"{config.label}_c{point.max_concurrency}.jsonl").open("w") as handle:
            for result in results:
                handle.write(json.dumps(asdict(result)) + "\n")
        e2e_duration_s = summary.measurement_duration_s
        if fixed_batch or steady_concurrency:
            rows = [asdict(result) for result in results]
            try:
                if fixed_batch:
                    window = score_fixed_batch(rows, point.max_concurrency, config.max_tokens)
                else:
                    window = score_steady_concurrency(rows, point.max_concurrency)
            except ValueError as exc:
                mode = "fixed-batch" if fixed_batch else "steady-concurrency"
                raise ValueError(
                    f"C={point.max_concurrency}: invalid {mode} decode window: {exc}"
                ) from exc
            if fixed_batch:
                summary.fixed_batch = True
                summary.fixed_batch_start_s = window.start_s
                summary.fixed_batch_end_s = window.end_s
                summary.fixed_batch_output_tokens = window.output_tokens
                summary.fixed_batch_min_request_progress = FIXED_BATCH_MIN_REQUEST_PROGRESS
            else:
                summary.steady_concurrency = True
                summary.steady_concurrency_start_s = window.start_s
                summary.steady_concurrency_end_s = window.end_s
                summary.steady_concurrency_output_tokens = window.output_tokens
            summary.e2e_measurement_duration_s = e2e_duration_s
            summary.e2e_output_throughput_tok_s = summary.output_throughput_tok_s
            summary.measurement_duration_s = window.end_s - window.start_s
            summary.output_throughput_tok_s = window.output_tokens / summary.measurement_duration_s
        summaries.append(summary)
        print(json.dumps(asdict(summary), indent=2), flush=True)
        if summary.slo_requests:
            groups = {name: slo_metrics([r for r in results if r.source_dataset == name],
                                       e2e_duration_s)
                      for name in sorted({r.source_dataset for r in results if r.source_dataset})}
            (output / f"slo_c{point.max_concurrency}.json").write_text(json.dumps(
                dict(overall=slo_metrics(results, e2e_duration_s), by_dataset=groups,
                     metric=summary.slo_metric, duration_s=e2e_duration_s),
                indent=2) + "\n")
        await asyncio.sleep(config.cooldown_s)
    (output / f"{config.label}_summary.json").write_text(json.dumps([asdict(item) for item in summaries], indent=2))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--load-points", default=DEFAULT_LOAD_POINTS)
    parser.add_argument("--max-tokens", type=int, default=1024)
    window_mode = parser.add_mutually_exclusive_group()
    window_mode.add_argument(
        "--fixed-batch",
        action="store_true",
        help="measure steady decode throughput in one fixed cohort at each concurrency",
    )
    window_mode.add_argument(
        "--steady-concurrency",
        action="store_true",
        help="measure steady decode throughput while refilling a fixed-concurrency queue",
    )
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="keep decoding to max_new_tokens instead of stopping at EOS",
    )
    parser.add_argument("--prompt-max-tokens", type=int, default=0, help="0 preserves full prompts")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--warmup-requests", type=int, default=4)
    parser.add_argument("--warmup-max-tokens", type=int, default=32)
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument("--reset-verify-cut-metrics", action="store_true")
    parser.add_argument("--reset-psd-metrics", action="store_true")
    parser.add_argument("--send-slo", action="store_true",
                        help="send per-request TPOT SLO to an SLO-aware PSD endpoint")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--request-timeout-s", type=float, default=1800.0)
    parser.add_argument("--cooldown-s", type=float, default=10.0)
    parser.add_argument("--output-dir", default=str(ROOT / "results"))
    config = parser.parse_args(); config.points = parse_load_points(config.load_points)
    if not math.isfinite(config.temperature) or config.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(config.top_p) or not 0 < config.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if config.warmup_requests < 0 or config.warmup_concurrency < 0 or config.warmup_max_tokens < 1:
        parser.error("invalid warmup request/concurrency/token counts")
    if config.prompt_max_tokens < 0 or config.max_tokens < 1:
        parser.error("prompt cap must be nonnegative and output cap must be positive")
    if config.fixed_batch:
        if not config.ignore_eos or config.max_tokens <= FIXED_BATCH_END_PROGRESS:
            parser.error(
                f"--fixed-batch requires --ignore-eos and --max-tokens > {FIXED_BATCH_END_PROGRESS}"
            )
        if any(
            p.num_requests != p.max_concurrency or not math.isinf(p.request_rate_rps)
            for p in config.points
        ):
            parser.error("--fixed-batch requires each load point to be C:inf:C")
    if config.steady_concurrency and any(
        p.num_requests <= p.max_concurrency or not math.isinf(p.request_rate_rps)
        for p in config.points
    ):
        parser.error("--steady-concurrency requires each load point to be C:inf:N with N > C")
    summaries = asyncio.run(main_async(config))
    incomplete = [item for item in summaries if item.completed != item.num_requests]
    if incomplete:
        raise SystemExit("benchmark completed with failed requests: " + ", ".join(f"C={x.max_concurrency}: {x.completed}/{x.num_requests}" for x in incomplete))


if __name__ == "__main__":
    main()
