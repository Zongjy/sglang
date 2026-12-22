from dataclasses import replace

import pytest

from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel
from sglang.srt.speculative.psd_tbo.tail_merge import TailLane, choose_tail_merge


def cost_model():
    def rows(samples):
        return [
            dict(batch_size=batch, context=512, length=length, milliseconds=ms)
            for batch, length, ms in samples
        ]

    return CostModel(dict(
        format=PROFILE_FORMAT,
        verify_graph_tokens=[8, 16, 24, 32, 48, 64],
        overlap_committed=4,
        verify=rows([(8, 1, 1), (8, 3, 10)]),
        draft=rows([(8, 4, 4), (16, 4, 5)]),
        overlap_draft=rows([(8, 1, 4), (8, 3, 4)]),
        serial_verify=rows([(16, 1, 6), (16, 2, 7), (16, 3, 12)]),
    ))


def test_tail_merge_compares_two_separate_overlap_phases():
    left = TailLane(8, 512, 4, 3, 12, 192, paired_rpc_ms=4)
    right = TailLane(8, 512, 4, 1, 8, 192, paired_rpc_ms=3)
    result = choose_tail_merge(cost_model(), left, right)
    # Left verify dominates phase one; left draft dominates phase two.
    assert result == pytest.approx(dict(paired_ms=14, serial_ms=12, switch_ms=3))


def test_do_not_merge_when_the_remaining_work_cannot_pay_for_switch():
    left = TailLane(8, 512, 4, 3, 12, 12)
    right = TailLane(8, 512, 4, 1, 8, 8, paired_rpc_ms=3)
    assert choose_tail_merge(cost_model(), left, right) is None


def test_merged_verify_uses_its_own_graph_bucket():
    left = TailLane(8, 512, 4, 3, 12, 192)
    right = TailLane(8, 512, 4, 1, 8, 192)
    # At 32 total verify positions serial uses the 32-token graph.
    assert choose_tail_merge(cost_model(), left, right)["serial_ms"] == 12
    # One added logical position takes the merged verify to the 48-token graph.
    assert choose_tail_merge(
        cost_model(), left, replace(right, verify_tokens=9 / 8)
    ) is None


def test_tail_merge_skips_batches_without_serial_profile_coverage():
    left = TailLane(16, 512, 4, 1, 16, 192)
    right = TailLane(8, 512, 4, 1, 8, 192)
    assert choose_tail_merge(cost_model(), left, right) is None


def test_existing_profile_seeds_serial_costs_and_learns_them_separately():
    profile = cost_model().profile.copy()
    profile["verify"] = profile["verify"] + profile.pop("serial_verify")
    cost = CostModel(profile)
    left = TailLane(8, 512, 4, 3, 12, 192)
    right = TailLane(8, 512, 4, 1, 8, 192)
    assert choose_tail_merge(cost, left, right)["serial_ms"] == 12

    cost.observe("serial_verify", 16, 512, 2, 6)
    assert cost.predict("serial_verify", 16, 512, 2) < 7
    assert cost.predict("verify", 16, 512, 2) == 7


def test_tail_scheduler_drains_and_restores_lane_ownership(monkeypatch):
    from collections import deque
    from types import SimpleNamespace

    import torch

    from sglang.srt.speculative.psd_tbo import scheduler

    def batch(slot, count):
        bonus = torch.tensor([slot])
        return dict(
            ids=[slot], prefix=[512], output=[[slot]], bonus=bonus,
            packet=dict(op="draft", request_ids=[slot], starts=[512 - count],
                        counts=[count]),
            tensors=dict(features=torch.full((count, 2), slot), bonus=bonus),
        )

    s = scheduler.TwoMicroBatchScheduler.__new__(scheduler.TwoMicroBatchScheduler)
    s.args = SimpleNamespace(microbatch=4)
    s.cost, s.rank, s.turn = object(), 0, 1
    s.tail_merge_enabled = s._tail_merge_armed = True
    s._tail_slot_width = 4
    s._tail_merge_state = "paired"
    s._tail_merge_last_sizes = s._tail_merge_choice = None
    s._tail_paired_rpc = [None, None]
    s.deferred_handoff = s.aux_gate = None
    s.pending_lane, s.future = 1, object()
    s.ready = [None, None]
    s.waiting, s.cancelled = deque(), set()
    s.batches = [batch(2, 2), batch(5, 3)]
    s.members = {
        slot: dict(limit=64, verify_ct=1, kept=3, correct=1) for slot in (2, 5)
    }
    s.stats = {"tail_merge": dict(merges=0, restores=0, last_merge=None)}
    monkeypatch.setattr(scheduler, "choose_tail_merge", lambda *_: {"serial_ms": 5})
    monkeypatch.setattr(scheduler, "shared", lambda value, rank: value)

    assert not s.maybe_merge_tail()
    assert s._tail_merge_state == "merge_pending"
    assert not s.dispatch()

    s.pending_lane = s.future = None
    s.ready[1] = object()
    assert not s.maybe_merge_tail()
    s.ready[1] = None
    assert s.maybe_merge_tail()
    assert s._tail_merge_state == "merged"
    assert s.batches[0]["ids"] == [2, 5]
    assert s.batches[0]["tensors"]["features"][:, 0].tolist() == [2, 2, 5, 5, 5]
    assert s.batches[1] is None

    s.waiting.append({"rid": "new"})
    assert s.maybe_merge_tail()
    assert s._tail_merge_state == "paired"
    assert [b["ids"] for b in s.batches] == [[2], [5]]
    assert [b["packet"]["counts"] for b in s.batches] == [[2], [3]]
    assert s.stats["tail_merge"]["merges"] == s.stats["tail_merge"]["restores"] == 1


def test_serial_cut_planner_includes_serial_draft_overhead_and_serial_verify():
    from types import SimpleNamespace

    from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler

    def rows(samples):
        return [
            dict(batch_size=batch, context=512, length=length, milliseconds=ms)
            for batch, length, ms in samples
        ]

    # V alone jumps +5.5% from K=0 (tok=4) to K=4 (tok=8), while true serial
    # V+D (with D=10ms) only grows +2.9%. A +4% gain should be kept serially.
    cost = CostModel(dict(
        format=PROFILE_FORMAT,
        block_size=5,
        verify_graph_tokens=[4, 8, 12, 16, 20],
        overlap_committed=4,
        verify=rows([(4, 1, 11.0), (4, 2, 13.0)]),
        serial_verify=rows([(4, 1, 11.0), (4, 2, 11.6)]),
        draft=rows([(4, 4, 10.0)]),
        overlap_draft=rows([(4, 1, 10.0), (4, 2, 10.0)]),
    ))

    # Confidence gives +0.04 expected tokens per request for the 1st draft pos.
    conf = [[0.04, 0.0, 0.0, 0.0] for _ in range(4)]

    # Direct select without overhead_ms (old buggy behavior) cuts to K=0.
    buggy = cost.select(conf, [5] * 4, 512, None, 1.0, objective="tbo_period")
    assert buggy["keep"] == [1, 1, 1, 1]

    s = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    s.args = SimpleNamespace(block_size=5, auto_overlap_margin=1.0)
    s.batches = [
        dict(
            ids=[0, 1, 2, 3],
            prefix=[512] * 4,
            output=[[1]] * 4,
            packet=dict(counts=[4, 4, 4, 4]),
        ),
        None,
    ]
    s.members = {i: {"limit": 64} for i in range(4)}
    s.cost = cost
    s.cut_policy = "cut"
    s.slo_max_tokens = s.slo_reserve_ratio = 0
    s.slo_rescue_max = s.slo_rescue_extra = 1
    s.online_calibrator = None
    s.async_overlap = "off"

    decision = s._make_cut_planner(0, None)({"confidence": conf})
    assert decision["estimated_overhead_ms"] == pytest.approx(10.0)
    assert decision["estimated_verify_ms"] == pytest.approx(11.6)
    assert decision["estimated_period_ms"] == pytest.approx(21.6)
    assert decision["keep"] == [2, 2, 2, 2]
