"""Exercise the TBO cost-aware two-stage projection policy without CUDA."""

from sglang.srt.speculative.psd_tbo.draft_cut import BoundedDraftCut
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_DENSE = (0, 0)
_GEOMETRY = (64, [15] * 64, 576)
_CONTEXT = dict(context=640, paired=True, peer_batch_size=62)


def test_bounded_plan_uses_pilot_plus_cost_optimal_repair():
    policy = BoundedDraftCut(16)
    # Default bootstrap uses 1 row/req (64), periodic dense every 16 steps.
    plans = [policy.choose(*_GEOMETRY, **_CONTEXT) for _ in range(32)]
    assert plans == ([(640, 64)] * 15 + [_DENSE]) * 2
    # Cost-optimal repair_budget=0 naturally skips Stage 2 (one-pass).
    assert policy.choose(*_GEOMETRY, **_CONTEXT, repair_budget=0) == (640, 0)
    # Cost-optimal repair_budget=96 rounds to quantum 32.
    assert policy.choose(*_GEOMETRY, **_CONTEXT, repair_budget=96) == (640, 96)


def test_bounded_plan_keeps_separate_periodic_controls_by_geometry():
    policy = BoundedDraftCut(16)
    for _ in range(15):
        assert policy.choose(*_GEOMETRY, **_CONTEXT) == (640, 64)
    alternate = dict(_CONTEXT, peer_batch_size=61)
    assert policy.choose(*_GEOMETRY, **alternate) == (640, 64)
    assert policy.choose(*_GEOMETRY, **_CONTEXT) == _DENSE
    assert policy.choose(*_GEOMETRY, **_CONTEXT) == (640, 64)


def test_bounded_plan_respects_ragged_capacity_and_graph_quantum():
    policy = BoundedDraftCut(16, row_quantum=4)
    shape = (6, [15, 10, 0, 10, 7, 3], 19)
    # seed = 19 + 5 = 24, bootstrap repair = 6 -> ceil_4 = 8
    assert policy.choose(*shape, **_CONTEXT) == (24, 8)
    assert policy.choose(*shape, **dict(_CONTEXT, paired=False)) == _DENSE
    assert policy.choose(6, [0] * 6, 0, **_CONTEXT) == _DENSE

    policy = BoundedDraftCut(16)
    # 120 dense rows -> upper=96. estimated_k=97 exceeds upper -> dense.
    assert policy.choose(8, [15] * 8, 97, **_CONTEXT) == _DENSE
    # estimated_k=88 -> seed=96 -> room for repair is 0, so repair caps to 0.
    assert policy.choose(8, [15] * 8, 88, **_CONTEXT, repair_budget=64) == (96, 0)
