"""Exercise TBO draft-cut selection using only the chosen action's feedback."""

from sglang.srt.speculative.psd_tbo.online_draft_cut import OnlineDraftCut
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_DENSE = (0, 0)
_GEOMETRY = (64, [15] * 64, 576)
_CONTEXT = dict(context=640, paired=True)


def run_rounds(policy, rounds, *, sparse_commits=448, sparse_ms=15.0):
    actions = []
    for _ in range(rounds):
        plan = policy.choose(*_GEOMETRY, **_CONTEXT)
        policy.observe(
            *_GEOMETRY,
            **_CONTEXT,
            plan=plan,
            commits=448 if plan == _DENSE else sparse_commits,
            elapsed_ms=20.0 if plan == _DENSE else sparse_ms,
        )
        actions.append(plan)
    return actions


def test_cold_start_and_promote_using_only_own_observations():
    policy = OnlineDraftCut(16)
    observed = run_rounds(policy, 24)
    assert observed[:4] == [_DENSE] * 4
    assert observed[4] != _DENSE
    assert all(p % 32 == r % 32 == 0 for p, r in observed)
    assert all(576 <= p + r < 960 for p, r in observed if (p, r) != _DENSE)
    assert observed[12:].count(_DENSE) < 4
    metrics = policy.metrics()
    assert metrics["rounds_selected"] == metrics["rounds_observed"] == 24
    assert metrics["sparse_selected"] == metrics["sparse_observed"]
    assert metrics["selected_actions"] == metrics["observed_actions"]


def test_mat_hint_allows_lower_mat_after_observing_a_real_rate_gain():
    policy = OnlineDraftCut(16, mat_hint=0.02)
    actions = run_rounds(policy, 64, sparse_commits=384, sparse_ms=14.0)
    assert actions[16:].count(_DENSE) < 16
    assert policy.metrics()["above_mat_hint_incumbents"] > 0


def test_mat_loss_cannot_win_when_the_draft_saving_is_already_hidden():
    policy = OnlineDraftCut(16, mat_hint=0.02)
    actions = run_rounds(policy, 64, sparse_commits=384, sparse_ms=20.0)
    assert actions[16:].count(_DENSE) >= 40
    assert policy.metrics()["above_mat_hint_incumbents"] == 0


def test_dense_control_demotes_an_action_after_its_rate_regresses():
    policy = OnlineDraftCut(16)
    good = run_rounds(policy, 72)
    assert good[-32:].count(_DENSE) < 10
    worse = run_rounds(policy, 96, sparse_commits=384, sparse_ms=22.0)
    assert worse[-32:].count(_DENSE) >= 26


def test_above_hint_needs_more_feedback_than_a_small_mat_change():
    policy = OnlineDraftCut(16)
    a = (512, 160)
    for _ in range(4):
        policy.observe(*_GEOMETRY, **_CONTEXT, plan=_DENSE, commits=448, elapsed_ms=20)
        policy.observe(*_GEOMETRY, **_CONTEXT, plan=a, commits=384, elapsed_ms=14)
    state = next(iter(policy._contexts.values()))
    assert policy._incumbent(state, 576, 928, 64) == _DENSE
    for _ in range(4):
        policy.observe(*_GEOMETRY, **_CONTEXT, plan=a, commits=384, elapsed_ms=14)
    assert policy._incumbent(state, 576, 928, 64) == a


def test_adapts_to_ragged_legal_capacity_and_reads_matching_context():
    policy = OnlineDraftCut(16, row_quantum=4)
    shape = (6, [15, 5, 0, 8, 2, 1], 19)
    context = dict(context=640, paired=True)
    actions = []
    for _ in range(12):
        plan = policy.choose(*shape, **context)
        policy.observe(*shape, **context, plan=plan, commits=30, elapsed_ms=8.0)
        actions.append(plan)
    assert any(plan != _DENSE for plan in actions)
    for p, r in actions:
        if (p, r) != _DENSE:
            assert p >= 5
            assert 19 <= p + r <= sum(shape[1])
            assert p % 4 == r % 4 == 0
    assert policy.choose(*shape, context=2048, paired=True) == _DENSE
    assert policy.choose(*shape, context=640, paired=False) == _DENSE
    assert policy.choose(6, [0] * 6, 0, **context) == _DENSE
    assert policy.choose(*_GEOMETRY, **context) == _DENSE


def test_dropped_feedback_does_not_block_later_rounds():
    policy = OnlineDraftCut(16)
    for _ in range(8):
        assert policy.choose(*_GEOMETRY, **_CONTEXT) == _DENSE
    policy.observe(
        *_GEOMETRY, **_CONTEXT, plan=_DENSE, commits=448, elapsed_ms=float("nan")
    )
    assert policy.metrics()["rounds_observed"] == 0
    assert any(plan != _DENSE for plan in run_rounds(policy, 24))


def test_promotion_uses_full_cycle_throughput_and_selected_lane_mat():
    slow = OnlineDraftCut(16)
    fast = OnlineDraftCut(16)
    arm = (512, 160)
    for _ in range(8):
        for policy, elapsed in ((slow, 21.0), (fast, 18.0)):
            policy.observe(
                *_GEOMETRY, **_CONTEXT, plan=_DENSE, commits=448,
                elapsed_ms=20, cycle_commits=800,
            )
            policy.observe(
                *_GEOMETRY, **_CONTEXT, plan=arm, commits=390,
                elapsed_ms=elapsed, cycle_commits=820,
            )
    assert slow._incumbent(next(iter(slow._contexts.values())), 576, 928, 64) == _DENSE
    assert fast._incumbent(next(iter(fast._contexts.values())), 576, 928, 64) == arm
