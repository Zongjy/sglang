"""No GPU required. Exercise the native prefill planner and real PSD packet assembly."""
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.speculative.psd_tbo.admission import PrefillAdmission
from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler
from sglang.srt.speculative.psd_tbo.target_executor import TargetExecutor


def new_scheduler(
    chunk=4, width=4, idle_eos=True, *, draft_algorithm="dflash", min_free_slots_delay=None
):
    rows = max(8, 2 * width)
    pool = NS(req_to_token=torch.arange(rows * 64).view(rows, 64))
    runner = NS(
        token_to_kv_pool_allocator=NS(available_size=lambda: max(8192, rows * 128), device="cpu"),
        req_to_token_pool=pool,
        model_config=NS(hf_eos_token_id=[99]),
    )
    args = NS(
        draft_algorithm=draft_algorithm,
        microbatch=width,
        prefill_token_budget=chunk,
        min_free_slots_delay=min_free_slots_delay,
        pending_packet_mib=64,
        slo_reserve_ratio=0.02,
        slo_rescue_max=8,
        slo_rescue_extra=2,
        block_size=16,
    )
    calls, releases, emitted = [], [], []

    def forward(*, ids, starts, counts, tokens, prefill):
        assert prefill
        calls.append((list(ids), list(starts), list(counts), tokens.tolist()))
        logits = torch.zeros(len(ids), 15)
        logits[:, 7] = 1
        return NS(next_token_logits=logits, hidden_states=tokens[:, None])

    class Executor:
        prefill = TargetExecutor.prefill
        prefill_chunks = TargetExecutor.prefill_chunks
        _sample_predictions = TargetExecutor._sample_predictions
        capabilities = NS(is_ar_draft=False)
        device = "cpu"
        context_bytes_per_token = 8
        window = 16
        request_count = 2 * width
        rows = list(range(2 * width))

    executor = Executor()
    executor.runner, executor.args = runner, args
    executor.forward, executor.release = forward, releases.extend
    def _record_event(ev):
        if ev.get("type") == "tokens_batch":
            for rid, delta, meta in ev["items"]:
                emitted.append(dict(type="tokens", rid=rid, output_ids=delta, meta_info=meta))
        else:
            emitted.append(ev)

    s = TwoMicroBatchScheduler(executor, None, args, 0, NS(put=_record_event))
    s.prefill_admission = PrefillAdmission(runner, chunk, 1024)
    s.calls, s.releases, s.emitted = calls, releases, emitted
    s.enqueue = lambda rid, tokens, limit=8: s.controls(
        [dict(type="request", rid=rid, tokens=tokens, limit=limit, ignore_eos=idle_eos)]
    )
    return s


@pytest.mark.parametrize("ignore_eos", [True, False])
def test_chunk_state_is_continued_first_and_sampled_only_at_end(ignore_eos):
    s = new_scheduler(idle_eos=ignore_eos)
    s.enqueue("a", list(range(10)))
    s.enqueue("b", [10, 11, 12])
    assert s.prefill() and not s.emitted
    assert s.prefill() and not s.emitted
    assert s.prefill()
    assert [v["rid"] for v in s.emitted] == ["a"]
    assert s.batches[0]["packet"]["counts"] == [10]
    assert s.batches[0]["tensors"]["features"].flatten().tolist() == list(range(10))
    assert s.prefill()
    assert [v["rid"] for v in s.emitted] == ["a", "b"]
    assert s.batches[0]["tensors"]["features"].flatten().tolist() == list(range(13))
    assert [v[1] for v in s.calls] == [[0], [4], [8, 0], [2]]
    assert [v[2] for v in s.calls] == [[4], [4], [2, 2], [1]]
    assert s.releases == [0, 1]
    assert not s.waiting and s.partial_prompt is None


def test_cancel_partial_at_full_capacity_releases_kv():
    s = new_scheduler(width=1)
    s.enqueue("long", list(range(9)))
    assert s.prefill()
    s.controls([dict(type="cancel", rid="long")])
    assert not s.prefill()
    assert s.kv_reserved_tokens == 0 and not s.members and not s.emitted
    assert s.partial_prompt is None and s.free[0] == [0]
    s.enqueue("short", [44], limit=1)
    assert s.prefill() and len(s.emitted) == 1 and not s.members
    assert not s.kv_reservations and s.emitted[0]["rid"] == "short"


def test_chunks_continue_even_when_both_lanes_are_full():
    s = new_scheduler(width=1)
    s.enqueue("a", [1])
    s.enqueue("b", list(range(6)))
    assert s.prefill() and s.prefill()
    assert not any(s.free) and s.partial_prompt
    assert s.prefill() and [v["rid"] for v in s.emitted] == ["a", "b"]


def test_fcfs_partial_after_full_and_cancel_before_admission():
    s = new_scheduler()
    s.enqueue("skip", [0])
    s.enqueue("first", [1, 2])
    s.enqueue("second", [3, 4, 5, 6])
    s.controls([dict(type="cancel", rid="skip")])
    assert s.prefill()
    assert [v["rid"] for v in s.emitted] == ["first"]
    assert s.calls[0][2] == [2, 2]
    assert s.prefill() and s.batches[0]["packet"]["counts"] == [2, 4]
    assert [v["rid"] for v in s.emitted] == ["first", "second"]


def test_packet_limit_and_chunk_metrics():
    s = new_scheduler()
    s.enqueue("a", [1, 2])
    s.enqueue("b", [3, 4, 5, 6, 7])
    assert s.prefill()
    assert s.stats["prefill_max_chunk_tokens"] == 4
    assert s.stats["prefill_continuations"] == 0
    s.pending_packet_bytes = 48
    assert not s.prefill()
    assert s.partial_prompt is not None
    s.pending_packet_bytes = 96
    assert s.prefill()
    assert s.stats["prefill_continuations"] == 1
    assert s.stats["prefill_batches"] == 2
    assert s.stats["prefill_max_chunk_tokens"] == 4


def test_native_min_free_slots_delayer_defaults_and_override():
    from sglang.srt.speculative.psd_tbo.scheduler import select_batch

    # DFlash auto-enables native MinFreeSlotsDelayer (threshold 4 at width=64, None at width=4).
    s_small = new_scheduler(width=4)
    assert s_small.min_free_slots_delay is None
    assert s_small.min_free_slots_delayer is None

    s_ar = new_scheduler(width=64, draft_algorithm="eagle3")
    assert s_ar.min_free_slots_delay is None
    assert s_ar.min_free_slots_delayer is None

    s_disabled = new_scheduler(width=64, min_free_slots_delay=1)
    assert s_disabled.min_free_slots_delay is None
    assert s_disabled.min_free_slots_delayer is None

    s = new_scheduler(chunk=256, width=64)
    assert s.min_free_slots_delay == 4
    assert s.min_free_slots_delayer is not None

    # Cold start (running_bs == 0) admits immediately without waiting.
    for i in range(61):
        s.enqueue(f"init-{i}", [1, 2])
    assert s.prefill()
    assert len(s.batches[0]["ids"]) == 61

    # Steady state with only 3 free slots in lane 0 (< 4): fresh prefill is delayed.
    s.ready[1] = ({}, None)
    s.free[1].clear()
    s.enqueue("wait-0", [3, 4])
    assert s._prefill_lane() is None
    assert not s.prefill()

    # Once a 4th slot frees up in lane 0 (running_bs=60, allocatable=4), admit immediately.
    freed = s.batches[0]["ids"][-1]
    s.batches[0] = select_batch(s.batches[0], list(range(60)))
    s.kv_reserved_tokens -= s.kv_reservations.pop(freed)
    del s.members[freed]
    s.free[0].append(freed)
    assert s._prefill_lane() == 0
    assert s.prefill()
    assert any(v["rid"] == "wait-0" for v in s.emitted)


def test_native_min_free_slots_delayer_never_blocks_chunk_continuation():
    s = new_scheduler(chunk=4, width=8)
    assert s.min_free_slots_delay == 2
    # Keep lane 1 occupied so both prefill batches go into lane 0.
    s.ready[1] = ({}, None)
    # Fill lane 0 with 6 short requests + start a chunked 7th request (leaving 1 free slot < 2).
    for i in range(6):
        s.enqueue(f"r{i}", [1])
    s.enqueue("long", list(range(10)))
    assert s.prefill()  # chunk 1: admits 4 short reqs into lane 0
    assert s.prefill()  # chunk 2: admits 2 short reqs + first 2 tokens of "long"
    assert s.partial_prompt is not None
    assert s.partial_prompt.lane == 0
    assert len(s.batches[0]["ids"]) == 6
    # Restrict free slots so only 1 slot remains (below min_free_slots_delay=2).
    s.free[1].clear()
    assert len(s.free[0]) == 1
    assert s._prefill_lane() == 0
    assert s.prefill()
    assert s.prefill()
    assert s.partial_prompt is None
    assert any(v["rid"] == "long" for v in s.emitted)


def test_parse_args_min_free_slots_delay():
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args

    base = [
        "--role", "target",
        "--host", "127.0.0.1",
        "--max-running-requests", "128",
        "--model", "m",
        "--draft-model", "d",
        "--context-capacity", "512",
    ]
    assert parse_args(base).min_free_slots_delay is None
    assert parse_args([*base, "--min-free-slots-delay", "4"]).min_free_slots_delay == 4
    assert parse_args([*base, "--min-free-slots-delay", "1"]).min_free_slots_delay == 1
    with pytest.raises(SystemExit):
        parse_args([*base, "--min-free-slots-delay", "0"])
