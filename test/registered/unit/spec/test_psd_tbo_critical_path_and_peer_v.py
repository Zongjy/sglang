import queue
import types
import torch

from sglang.srt.speculative.block_cut.online_rk import select_online_rk_exact
from sglang.srt.speculative.psd_tbo.draft_cut import OnlineDraftCutController
from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler


def test_select_online_rk_exact_peer_verify_symmetric_and_asymmetric():
    # Symmetric case: V_B == V_A(K) and D_B == D_A -> matches legacy paired behavior.
    a_vals = torch.tensor([0.95, 0.90, 0.85, 0.80], dtype=torch.float32)
    b_vals = torch.tensor([0.75, 0.70, 0.65, 0.60], dtype=torch.float32)
    r_cands = [(0, 0, 0.0), (2, 2, 5.0), (4, 4, 10.0)]
    v_grid = [(4, 30.0, 0.0), (6, 30.0, 0.0), (8, 30.0, 0.0)]
    # When peer_verify_ms=40ms covers max draft (10 + 5 + 10 = 25ms), should pick full R=4 (free draft!).
    r_free, cap_free, k_free = select_online_rk_exact(
        a_vals, b_vals, bs=2, p_eval=4, u_cnt=4,
        r_candidates=r_cands, verify_grid=v_grid, head_p_ms=5.0,
        paired=True, draft_base_ms=10.0, peer_verify_ms=40.0, peer_draft_ms=25.0,
    )
    assert r_free == 4 and cap_free == 4

    # When peer_verify_ms=10ms is tiny (Draft-Bound!) and b_vals are tiny, should pick R=0.
    b_low = torch.tensor([0.01, 0.01, 0.01, 0.01], dtype=torch.float32)
    r_tight, _, _ = select_online_rk_exact(
        a_vals, b_low, bs=2, p_eval=4, u_cnt=4,
        r_candidates=[(0, 0, 0.0), (4, 4, 30.0)],
        verify_grid=[(4, 10.0, 0.0), (8, 25.0, 0.0)],
        head_p_ms=5.0, paired=True, draft_base_ms=15.0,
        peer_verify_ms=10.0, peer_draft_ms=20.0,
    )
    assert r_tight == 0


def test_online_draft_cut_uses_exact_peer_verify_ms():
    class FakeCost:
        draft_head_ms = {32: 2.0, 64: 4.0, 128: 8.0}

        def verify_grid_costs(self, bs, context, legal, paired=True):
            return [(32, 15.0, 0.0), (64, 25.0, 0.0)]

        def predict(self, kind, bs, context, committed):
            return 22.0  # dense draft = 22ms

        def predict_head_ms(self, bs, context, committed, rows, dense_rows):
            return 8.0

    ctrl = OnlineDraftCutController(block_size=16, min_sparse_batch=4)
    reqs = [{"draft_cut_hist": [4.0, 4.0]} for _ in range(8)]
    limits = (15,) * 8

    # Without peer_verify_ms, v_expected from self grid at p_est=32 is 15ms < 22ms -> runs online Draft-Cut.
    res_self = ctrl.plan_online_step(
        8, limits, reqs, cost=FakeCost(), context=128.0, committed=4.0,
        paired=True, include_aux=False,
    )
    assert res_self is not None

    # With exact peer_verify_ms=30ms >= 22ms -> skips Draft-Cut cleanly (0ms extra cycle)!
    res_peer_vb = ctrl.plan_online_step(
        8, limits, reqs, cost=FakeCost(), context=128.0, committed=4.0,
        paired=True, include_aux=False, peer_verify_ms=30.0, peer_draft_ms=22.0,
    )
    assert res_peer_vb is None
    assert ctrl.stats["dense_verify_bound_steps"] == 1


def test_emit_tokens_batched_delta_and_rank1_noop():
    events = queue.Queue()
    sched = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    sched.rank = 0
    sched.events = events
    sched.cancelled = set()
    sched.executor = types.SimpleNamespace(window=16)
    sched.members = {
        0: dict(rid="r0", tokens=[1, 2], limit=10, verify_ct=0, correct=0, kept=0, stopped=False, emitted_len=0),
        1: dict(rid="r1", tokens=[3, 4], limit=10, verify_ct=0, correct=0, kept=0, stopped=False, emitted_len=0),
    }
    sched.batches = [dict(ids=[0, 1], output=[[100], [200]]), None]

    # Step 1 (prefill first token)
    sched.emit_tokens(0)
    ev1 = events.get_nowait()
    assert events.empty()
    assert ev1["type"] == "tokens_batch"
    assert [(rid, delta) for rid, delta, _ in ev1["items"]] == [("r0", [100]), ("r1", [200])]

    # Step 2 (decode commits)
    sched.batches[0]["output"][0].extend([101, 102])
    sched.batches[0]["output"][1].extend([201])
    sched.members[0]["verify_ct"] = 1
    sched.members[0]["correct"] = 1
    sched.members[0]["kept"] = 4
    sched.members[1]["verify_ct"] = 1
    sched.members[1]["stopped"] = True
    sched.emit_tokens(0)
    ev2 = events.get_nowait()
    assert events.empty()
    assert [(rid, delta) for rid, delta, _ in ev2["items"]] == [("r0", [101, 102]), ("r1", [201])]
    assert ev2["items"][1][2]["finish_reason"] == {"type": "stop", "length": 2}

    # Rank 1 must not touch events or emitted_len
    sched.rank = 1
    sched.emit_tokens(0)
    assert events.empty()
