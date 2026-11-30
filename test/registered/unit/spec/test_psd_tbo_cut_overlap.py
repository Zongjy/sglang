"""Regression tests for planning a completed draft during the other lane's verify."""

from types import SimpleNamespace

import numpy as np
import pytest

from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel
from sglang.srt.speculative.psd_tbo.online_calibration import OnlineAcceptanceCalibrator
from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_draft_response_uses_its_own_confidence_and_dispatch_costs():
    samples = [dict(batch_size=2, context=20, length=1, milliseconds=1)]
    cost = CostModel(dict(
        format=PROFILE_FORMAT, verify=samples, draft=samples, overlap_draft=samples
    ))
    scheduler = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    scheduler.args = SimpleNamespace(block_size=3, auto_overlap_margin=1.0)
    scheduler.batches = [None, dict(ids=[8, 2], prefix=[16, 24], output=[[3], [5]])]
    scheduler.members = {8: {"limit": 3}, 2: {"limit": 4}}
    scheduler.cost = cost
    scheduler.cut_policy = "cut"
    scheduler.slo_max_tokens = scheduler.slo_reserve_ratio = 0
    scheduler.slo_rescue_max = scheduler.slo_rescue_extra = 1
    scheduler.online_calibrator = None
    peer = (2, 20, 1)
    args = ([[1., 1.], [0., 0.]], [2, 3], 20, peer, 1.0)
    expected = cost.select(*args, objective="tbo_period")
    planner = scheduler._make_cut_planner(1, peer)
    cost.observe("verify", 2, 20, 1, 2)
    result = planner({"confidence": args[0]})
    assert result["keep"] == expected["keep"] == [2, 1]
    assert result["estimated_verify_ms"] == expected["estimated_verify_ms"]
    assert planner({"confidence": [[0., 0.], [1., 1.]]})["keep"] == [1, 3]


def test_interleaved_predictions_pair_with_their_own_lane():
    overlapping, serial = (OnlineAcceptanceCalibrator(2) for _ in range(2))
    a, b = [[0.8, 0.6]], [[0.2, 0.1], [0.7, 0.9]]
    overlapping.predict(a, lane=0)
    overlapping.predict(b, lane=1)
    with pytest.raises(RuntimeError, match="cannot reset"):
        overlapping.reset_metrics()
    overlapping.observe([1], [3], lane=0)
    overlapping.observe([2, 3], [3, 3], lane=1)
    serial.predict(a)
    serial.observe([1], [3])
    serial.predict(b)
    serial.observe([2, 3], [3, 3])
    np.testing.assert_allclose(overlapping.stats, serial.stats)
    np.testing.assert_array_equal(overlapping.label_counts, serial.label_counts)
    overlapping.reset_metrics()


def test_aux_gate_releases_only_at_graph_boundaries(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    from sglang.srt.speculative.psd_tbo.async_overlap import DraftGate, TargetGate, gated_forward

    messages, replies = Queue(), Queue()
    target_socket = SimpleNamespace(recv_json=lambda: messages.get(timeout=2), send_json=replies.put)
    draft_socket = SimpleNamespace(recv_json=lambda: replies.get(timeout=2), send_json=messages.put)
    gate = TargetGate(timeout=2)
    worker_gate = DraftGate(draft_socket)
    ran = []
    class Backend:
        def replay(self, value):
            ran.append(value)
            return value

    backend = Backend()
    runner = SimpleNamespace(decode_cuda_graph_runner=SimpleNamespace(backend=backend),
                             forward=lambda b: backend.replay(b))
    monkeypatch.setattr("torch.cuda.current_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    with ThreadPoolExecutor(max_workers=2) as pool:
        rpc = pool.submit(gate.exchange, target_socket)
        rpc.add_done_callback(gate.propagate_failure)
        draft = pool.submit(gated_forward, runner, "draft", worker_gate)
        gate.prepared.result(2)
        assert not ran
        gate.before()
        gate.after()
        assert ran == ["draft"] and not draft.done()
        gate.release.set()
        assert draft.result(2) == "draft"
        rpc.result(2)
    assert "replay" not in vars(backend)


def test_aux_gate_propagates_remote_failure():
    from concurrent.futures import ThreadPoolExecutor
    from sglang.srt.speculative.psd_tbo.async_overlap import TargetGate

    gate = TargetGate(timeout=2)
    socket = SimpleNamespace(recv_json=lambda: {"error": "model failed"})
    with ThreadPoolExecutor(max_workers=1) as pool:
        rpc = pool.submit(gate.exchange, socket)
        rpc.add_done_callback(gate.propagate_failure)
        for phase in (gate.prepared, gate.completed):
            with pytest.raises(RuntimeError, match="model failed"):
                phase.result(2)


def test_async_overlap_off_default_and_supported_scope():
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args

    base = ["--role", "target", "--host", "localhost", "--verify-cut", "auto",
            "--max-running-requests", "8", "--context-capacity", "512"]
    for tp in ("1", "2"):
        worker = base + ["--target-tp", tp]
        assert parse_args(worker).async_overlap == "off"
        enabled = parse_args(worker + ["--async_overlap"])
        assert enabled.async_overlap == "on"
        for mode in ("on", "off"):
            assert parse_args(worker + ["--async_overlap", mode]).async_overlap == mode
    for invalid in ("default", "legacy"):
        with pytest.raises(SystemExit):
            parse_args(base + ["--async_overlap", invalid])
    for unsupported in (["--target-tp", "3"], ["--verify-cut", "off"],
                        ["--disable-target-cuda-graph"], ["--draft-algorithm", "dspark"]):
        worker = base + unsupported
        assert parse_args(worker).async_overlap is None
        for mode in ("on", "off"):
            with pytest.raises(SystemExit):
                parse_args(worker + ["--async_overlap", mode])


def test_target_cut_only_uses_drafter_projected_prefixes():
    table = [dict(batch_size=2, context=20, length=n, milliseconds=1.0)
             for n in (1, 2, 3)]
    cost = CostModel(dict(format=PROFILE_FORMAT, verify=table, draft=table,
                          overlap_draft=table, verify_graph_tokens=[2, 4, 6]))
    scheduler = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    scheduler.args = SimpleNamespace(block_size=3, auto_overlap_margin=1.0)
    scheduler.cost = cost
    scheduler.cut_policy = "cut"
    scheduler.slo_max_tokens = 0
    scheduler.slo_reserve_ratio = 0.02
    scheduler.slo_rescue_max = 8
    scheduler.slo_rescue_extra = 2
    scheduler.online_calibrator = None
    scheduler.batches = [dict(ids=[8, 2], prefix=[18, 22], output=[[3], [5]])]
    scheduler.members = {8: {"limit": 3}, 2: {"limit": 4}}
    peer = (2, 20, 1)
    planner = scheduler._make_cut_planner(0, peer)
    q = [[1.0, 1.0], [1.0, 1.0]]
    assert planner({"confidence": q})["keep"] == [2, 3]
    assert planner({"confidence": q, "draft_candidate_limits": [0, 1]})["keep"] == [1, 2]
    with pytest.raises(RuntimeError, match="invalid projected candidate lengths"):
        planner({"confidence": q, "draft_candidate_limits": [2, 2]})


def test_draft_cut_forecast_uses_dense_reference_and_recent_pilot_history():
    chosen = []

    def choose(*args, **kwargs):
        chosen.append((args, kwargs))
        return 64, 32

    scheduler = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    scheduler.draft_cut = SimpleNamespace(choose=choose)
    scheduler.cancelled = set()
    scheduler.args = SimpleNamespace(block_size=16)
    scheduler.members = {
        3: {"limit": 48, "draft_cut_reference_keep": 9},
        5: {"limit": 4},
    }
    packet = dict(starts=[32, 16], counts=[9, 4])
    batch = dict(ids=[3, 5], prefix=[41, 20], output=[[1], [1, 2]], packet=packet)
    scheduler.batches = [dict(ids=[0]), batch]

    scheduler._plan_draft_cut(1, batch, packet, paired=True)
    assert packet["draft_cut_budget"] == [64, 32]
    assert packet["draft_cut_k"] == 10
    assert packet["probe_limits"] == [15, 1]
    assert packet["probe_history"] == [9, 9]
    assert chosen == [((2, (15, 1), 10), dict(context=30.5, paired=True, peer_batch_size=1))]

    scheduler._update_draft_cut_history(batch, {"draft_cut_budget": [64, 32]}, [3, 2])
    scheduler._plan_draft_cut(1, batch, packet, paired=True)
    assert packet["draft_cut_k"] == 10
    assert packet["probe_history"] == [2, 1]

    # A fallback at the worker is a full proposal and refreshes the VC forecast.
    scheduler._update_draft_cut_history(batch, {"draft_cut_budget": [0, 0]}, [6, 2])
    scheduler._plan_draft_cut(1, batch, packet, paired=True)
    assert packet["draft_cut_k"] == 6
    assert packet["probe_history"] == [5, 1]


def test_draft_cut_worker_only_exposes_on_off_flag():
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args

    base = ["--role", "target", "--host", "localhost", "--verify-cut", "auto",
            "--max-running-requests", "8", "--context-capacity", "512"]
    assert parse_args(base).draft_cut == "off"
    assert parse_args(base + ["--draft-cut", "on"]).draft_cut == "on"
    for removed in (["--draft-cut-plan", "bounded"], ["--draft-cut-mat-hint", "0.02"]):
        with pytest.raises(SystemExit):
            parse_args(base + ["--draft-cut", "on"] + removed)
    with pytest.raises(SystemExit):
        parse_args(base + ["--draft-cut", "on", "--disable-draft-cuda-graph"])
