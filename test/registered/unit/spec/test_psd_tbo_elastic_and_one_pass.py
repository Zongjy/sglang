"""Unit tests for Cost-Aware Active-Frontier Repair, CostModel linkage, and Elastic Lane Controller."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.dflash_draft_probe import (
    active_frontier_swap_stats,
    select_repair_budget,
)
from sglang.srt.speculative.psd_tbo import scheduler as sched_mod
from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel
from sglang.srt.speculative.psd_tbo.draft_cut import BoundedDraftCut
from sglang.srt.speculative.psd_tbo.tail_merge import (
    TailLane,
    choose_serial_vs_tbo,
    choose_tail_merge,
    plan_lane_rebalance,
)


def _cost_model():
    def rows(samples):
        return [
            dict(batch_size=b, context=512, length=l, milliseconds=ms)
            for b, l, ms in samples
        ]

    return CostModel(
        dict(
            format=PROFILE_FORMAT,
            verify_graph_tokens=[8, 16, 24, 32, 48, 64, 96, 128],
            overlap_committed=4,
            verify=rows([(8, 1, 5), (8, 4, 10), (16, 1, 7), (16, 4, 15)]),
            draft=rows([(8, 4, 12), (16, 4, 18), (32, 4, 24)]),
            overlap_draft=rows([(8, 1, 12), (8, 4, 12), (16, 1, 18), (16, 4, 18)]),
            serial_verify=rows([(8, 1, 5), (8, 4, 10), (16, 1, 8), (16, 4, 14), (32, 4, 26)]),
        )
    )


def test_certified_monotone_pruning_and_exact_swap_gain():
    # 2 requests, depth 6, budget K=4.
    # Req 0: known [0.95, 0.95] -> boundary survival 0.9025 (alive!)
    # Req 1: known [0.90, 0.20, 0.20, 0.20] -> boundary survival 0.0072 (dead!)
    observed = torch.tensor([
        [0.95, 0.95, -1.0, -1.0, -1.0, -1.0],
        [0.90, 0.20, 0.20, 0.20, -1.0, -1.0],
    ])
    legal = torch.ones_like(observed, dtype=torch.bool)
    order, swap_gains, positive, base_gain = active_frontier_swap_stats(observed, 4, legal)
    # Top-4 known are: 0.95, 0.9025, 0.90, 0.18 -> threshold = 0.18.
    # Req 1 boundary (0.0072) < 0.18 -> certifiably pruned!
    # Req 0 unknown positions 2, 3, 4, 5 have high estimated survival > 0.18.
    pos_indices = order[positive]
    # All selected repair indices belong to req 0 (order % 2 == 0).
    assert bool(torch.all(pos_indices % 2 == 0))
    assert positive.sum().item() >= 1
    assert base_gain.item() == pytest.approx(2.0 + 0.95 + 0.9025 + 0.90 + 0.18, abs=1e-4)

    # Cost-aware argmax: free repair selects full demand; expensive repair selects 0.
    cum = swap_gains.cumsum(0).tolist()
    demand = int(positive.sum().item())
    assert select_repair_budget(base_gain.item(), cum, demand, [2, 4], lambda r: 10.0) > 0
    assert select_repair_budget(base_gain.item(), cum, demand, [2, 4], lambda r: 10.0 + (50.0 if r else 0.0)) == 0


def test_cost_model_select_repair_budget_uses_tbo_cycle_time():
    cost = _cost_model()
    cost.set_draft_head_ms({32: 2.0, 64: 3.0, 96: 4.5, 128: 6.0})
    swap_stats = dict(base_gain=40.0, repair_demand=80, cum_gains=[3.0, 5.5, 6.2, 6.2])
    # Case 1: peer_verify_ms = 25ms >> stage1_draft (~14ms) + head_ms(96)=4.5ms -> repair is FREE under V!
    r_free = cost.select_repair_budget(
        swap_stats, batch_size=16, context=512, committed=4,
        pilot_rows=96, dense_rows=240, peer_verify_ms=25.0, quantum=32, include_aux=False,
    )
    assert r_free == 96  # picks highest-gain bucket that fits under V!

    # Case 2: peer_verify_ms = 5ms (draft-bound) and tiny gain -> skips Stage 2 (R* = 0)!
    tiny_stats = dict(base_gain=80.0, repair_demand=32, cum_gains=[0.1, 0.1])
    r_skip = cost.select_repair_budget(
        tiny_stats, batch_size=16, context=512, committed=4,
        pilot_rows=96, dense_rows=240, peer_verify_ms=5.0, quantum=32, include_aux=False,
    )
    assert r_skip == 0


def test_cost_model_learns_cut_draft_head_fraction_and_aux_post():
    cost = _cost_model()
    dense = cost.predict("draft", 16, 512, 4)
    assert dense == 18.0
    for _ in range(30):
        cost.observe_draft_cut(16, 512, 4, row_ratio=0.5, milliseconds=12.6)
    assert cost.head_fraction(16, 512) == pytest.approx(0.60, abs=0.02)
    assert cost.predict_draft(16, 512, 4, row_ratio=0.5) == pytest.approx(12.6, abs=0.2)

    cost.observe_aux_post(1.0)
    cost.observe_aux_post(2.0)
    assert cost.aux_post_ms == pytest.approx(1.2)


def test_scheduler_plan_draft_cut_uses_lagged_repair_and_avoids_dense_feedback():
    s = sched_mod.TwoMicroBatchScheduler.__new__(sched_mod.TwoMicroBatchScheduler)
    s.args = SimpleNamespace(block_size=16)
    s.draft_cut = BoundedDraftCut(16)
    s._last_draft_row_ratio = [0.5, 0.5]
    s._lagged_repair_budget = [0, 64]
    s.cancelled = set()
    s.members = {i: {"limit": 100, "draft_cut_reference_keep": 6} for i in range(16)}
    packet = dict(starts=[512] * 16, counts=[4] * 16)
    batch1 = dict(ids=list(range(16)), prefix=[512] * 16, output=[[1]] * 16, packet=packet)
    s.batches = [dict(ids=list(range(16))), batch1]

    # Lane 1 uses lagged repair_budget=64 -> pilot=128 (96+16=112->128), repair=64
    s._plan_draft_cut(1, batch1, packet, paired=True)
    assert packet["draft_cut_budget"] == [128, 64]
    assert s._last_draft_row_ratio[1] < 0.9

    # Lane 0 uses lagged repair_budget=0 -> skips Stage 2!
    s.batches = [batch1, dict(ids=list(range(16)))]
    s._plan_draft_cut(0, batch1, packet, paired=True)
    assert packet["draft_cut_budget"] == [128, 0]


def test_choose_tail_merge_respects_cut_draft_row_ratio_and_small_bs_serial():
    cost = _cost_model()
    assert choose_serial_vs_tbo(cost, 16, 512, 4, 4, draft_row_ratio=0.5) is None
    assert choose_serial_vs_tbo(cost, 1, 512, 4, 4) is not None

    left = TailLane(8, 512, 4, 4, 16, 320, paired_rpc_ms=15, draft_row_ratio=0.5)
    right = TailLane(8, 512, 4, 4, 16, 320, paired_rpc_ms=15, draft_row_ratio=0.5)
    res = choose_tail_merge(cost, left, right)
    assert res is not None and res["serial_ms"] == pytest.approx(27.5)
    left_dense = TailLane(8, 512, 4, 4, 16, 320, paired_rpc_ms=15, draft_row_ratio=1.0)
    right_dense = TailLane(8, 512, 4, 4, 16, 320, paired_rpc_ms=15, draft_row_ratio=1.0)
    assert choose_tail_merge(cost, left_dense, right_dense) is None


def test_plan_lane_rebalance_migrates_longest_stragglers():
    # Small batches below min_heavy_lane do not interrupt TBO (left to tail_merge).
    assert plan_lane_rebalance([(i, 5.0) for i in range(10)], [(i, 2.0) for i in range(2)], max_lane_size=16) is None
    # Large imbalance (20 vs 4) migrates the 8 longest stragglers from lane 0 to lane 1.
    left = [(i, float(i + 1)) for i in range(20)]
    right = [(i, 2.0) for i in range(4)]
    plan = plan_lane_rebalance(left, right, max_lane_size=16)
    assert plan == (0, 1, list(range(12, 20)))
    # Balanced lanes do not trigger rebalance.
    assert plan_lane_rebalance([(i, 5.0) for i in range(16)], [(i, 5.0) for i in range(14)], max_lane_size=16) is None


def test_scheduler_rebalances_imbalanced_lanes_and_preserves_home_slots(monkeypatch):
    def make_batch(slots):
        bonus = torch.tensor(slots, dtype=torch.int64)
        return dict(
            ids=list(slots),
            prefix=[512] * len(slots),
            output=[[s] for s in slots],
            bonus=bonus,
            packet=dict(op="draft", request_ids=list(slots), starts=[510] * len(slots), counts=[2] * len(slots)),
            tensors=dict(features=torch.zeros((2 * len(slots), 2)), bonus=bonus),
        )

    s = sched_mod.TwoMicroBatchScheduler.__new__(sched_mod.TwoMicroBatchScheduler)
    s.args = SimpleNamespace(microbatch=24)
    s.cost = _cost_model()
    s.rank = 0
    s.turn = 0
    s.tail_merge_enabled = s._tail_merge_armed = True
    s._tail_slot_width = 24
    s._tail_merge_state = "paired"
    s._tail_merge_last_sizes = s._tail_merge_choice = None
    s._tail_paired_rpc = [None, None]
    s._rebalance_cooldown = 0
    s._rebalance_plan = None
    s.deferred_handoff = s.aux_gate = None
    s.pending_lane = s.future = None
    s.ready = [None, None]
    s.waiting, s.cancelled = deque(), set()
    left_slots = list(range(20))
    right_slots = list(range(24, 30))
    s.batches = [make_batch(left_slots), make_batch(right_slots)]
    s.members = {
        slot: dict(limit=100 + slot * 10, verify_ct=1, kept=4, correct=1, rid=f"r{slot}", stopped=False)
        for slot in left_slots + right_slots
    }
    s.free = [list(range(20, 24)), list(range(30, 48))]
    s.stats = {"tail_merge": dict(merges=0, restores=0, rebalances=0, last_merge=None)}
    monkeypatch.setattr(sched_mod, "shared", lambda value, rank: value)

    assert s.maybe_merge_tail()
    assert s._tail_merge_state == "paired"
    assert s.stats["tail_merge"]["rebalances"] == 1
    assert len(s.batches[0]["ids"]) == 13
    assert len(s.batches[1]["ids"]) == 13
    assert 19 in s.batches[1]["ids"] and 18 in s.batches[1]["ids"]
    assert s._rebalance_cooldown == 16


def test_mixed_prefill_decode_lane_keeps_draft_cut_active():
    from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler

    s = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    s.args = SimpleNamespace(block_size=16)
    s.draft_cut = BoundedDraftCut(16)
    s.cancelled = set()
    s._lagged_repair_budget = [64, 64]
    s._last_draft_row_ratio = [1.0, 1.0]
    # 15 decoding requests with reference keep + 1 newly prefilled request (start=0, no ref)
    s.members = {i: {"limit": 100, "draft_cut_reference_keep": 5} for i in range(15)}
    s.members[15] = {"limit": 100}
    batch = {
        "ids": list(range(16)),
        "prefix": [64] * 16,
        "output": [[1, 2]] * 15 + [[1]],
        "packet": {"counts": [4] * 15 + [32]},
    }
    s.batches = [batch, batch]

    # Mixed lane (15 decode + 1 new prefill) must stay sparse.
    mixed_packet = {"starts": [64] * 15 + [0]}
    s._plan_draft_cut(0, batch, mixed_packet, paired=True)
    assert mixed_packet["draft_cut_budget"][0] > 0

    # Pure cold-start prefill lane (all starts == 0) must stay dense.
    cold_packet = {"starts": [0] * 16}
    s._plan_draft_cut(0, batch, cold_packet, paired=True)
    assert cold_packet["draft_cut_budget"] == [0, 0]


def test_coalesced_prefill_and_defer_handoff():
    from collections import deque
    from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler

    s = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    s.args = SimpleNamespace(microbatch=64, target_tp=1)
    s._tail_merge_state = "paired"
    s._tail_slot_width = 64
    s._prefill_defer_steps = [0, 0]
    s.prefill_token_budget = 2048
    s.cancelled = set()
    s.pending_lane = 1
    s.rank = 0
    s.future = SimpleNamespace(done=lambda: True)
    s.members = {i: {"stopped": False, "limit": 100} for i in range(128)}
    b0 = {"ids": list(range(62)), "output": [[1]] * 62}
    b1 = {"ids": list(range(64, 128)), "output": [[1]] * 64}
    s.batches = [b0, b1]
    s.free = [[62, 63], []]
    s.waiting = deque([{"tokens": [1] * 128}, {"tokens": [1] * 128}])
    s.can_admit_next = lambda lane=None: True
    s.prefill_fits = lambda lane: True

    # Only 2 free slots (< 8), 256 waiting tokens (< 1024), 0 skips -> defer prefill!
    assert not s._prefill_coalesce_ready(0)
    # Handoff deferral is disabled so dispatch() always launches channel.send()
    # before the peer verify CUDA Graph occupies GPU0.
    assert not s.can_defer_handoff(0)

    # Still defers at 4 steps so small microbatches can coalesce more prefills.
    s._prefill_defer_steps[0] = 4
    assert not s._prefill_coalesce_ready(0)

    # After 8 deferred steps -> ready to prefill.
    s._prefill_defer_steps[0] = 8
    assert s._prefill_coalesce_ready(0)
    assert not s.can_defer_handoff(0)

    # Large prompts (>= prefill_token_budget // 2) -> prefill immediately even at 0 skips.
    s._prefill_defer_steps[0] = 0
    s.waiting = deque([{"tokens": [1] * 600}, {"tokens": [1] * 600}])
    assert s._prefill_coalesce_ready(0)

    # Enough free slots (>= 8) -> prefill immediately even with short prompts.
    s.batches[0] = {"ids": list(range(56)), "output": [[1]] * 56}
    s.free = [list(range(56, 64)), []]
    s.waiting = deque([{"tokens": [1] * 64} for _ in range(8)])
    assert s._prefill_coalesce_ready(0)


def test_target_feature_projector_equivalence_and_dual_width_draft(tmp_path):
    import json
    from safetensors.torch import save_file
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.speculative.psd_tbo.model import (
        RemoteDraftExecutor,
        TargetExecutor,
        TargetFeatureProjector,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return

    h, k = 64, 8
    eps = 1e-6
    torch.manual_seed(0)
    fc_w = torch.randn((h, k * h), dtype=torch.bfloat16) * 0.02
    norm_w = torch.ones((h,), dtype=torch.bfloat16) * 1.1
    ckpt = tmp_path / "mock_dflash"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"hidden_size": h, "rms_norm_eps": eps}))
    save_file({"fc.weight": fc_w, "hidden_norm.weight": norm_w}, str(ckpt / "model.safetensors"))

    proj_r0 = TargetFeatureProjector(str(ckpt), device=device, rank=0)
    proj_r1 = TargetFeatureProjector(str(ckpt), device=device, rank=1)
    assert proj_r0.in_features == k * h and proj_r0.out_features == h
    assert proj_r1.in_features == k * h and proj_r1.out_features == h
    assert proj_r1.fc_weight is None and proj_r1.hidden_norm is None

    raw = torch.randn((17, k * h), device=device, dtype=torch.bfloat16)
    out_r0 = proj_r0(raw)
    assert out_r0.shape == (17, h) and out_r0.dtype == torch.bfloat16

    # Bit-identical reference: draft nn.Linear + SGLang RMSNorm
    ref_fc = torch.nn.Linear(k * h, h, bias=False, device=device, dtype=torch.bfloat16)
    ref_fc.weight.data.copy_(fc_w.to(device))
    ref_norm = RMSNorm(h, eps=eps).to(device=device, dtype=torch.bfloat16)
    ref_norm.weight.data.copy_(norm_w.to(device))
    ref_out = ref_norm(ref_fc(raw))
    assert torch.equal(out_r0, ref_out)

    # Follower rank produces identical shape/dtype without running GEMM
    out_r1 = proj_r1(raw)
    assert out_r1.shape == (17, h) and out_r1.dtype == torch.bfloat16
    # Idempotent if already projected
    assert torch.equal(proj_r0(out_r0), out_r0)

    # TargetExecutor.context_bytes_per_token shrinks Kx
    te = TargetExecutor.__new__(TargetExecutor)
    te.feature_projector = proj_r0
    assert te.context_bytes_per_token == 2 * h

    # RemoteDraftExecutor.materialize_context skips project_target_hidden for pre-projected width
    called = []
    de = RemoteDraftExecutor.__new__(RemoteDraftExecutor)
    de.model = SimpleNamespace(
        fc=ref_fc,
        layers=[],
        project_target_hidden=lambda x: (called.append(x.shape[-1]), ref_norm(ref_fc(x)))[1],
    )
    de.materialize_context(out_r0, None, None)
    assert called == []
    de.materialize_context(raw, None, None)
    assert called == [k * h]


def test_bounded_draft_cut_lane_cadence_survives_batch_jitter():
    policy = BoundedDraftCut(16, control_interval=16)
    dense_steps = 0
    for step in range(32):
        bs = 64 - (step % 4)  # jitter 64, 63, 62, 61
        plan = policy.choose(
            bs, [15] * bs, bs * 6, context=512, paired=True, peer_batch_size=63, lane=0
        )
        if plan == (0, 0):
            dense_steps += 1
    assert dense_steps == 2


def test_plan_draft_cut_refreshes_dense_on_stale_or_collapsed_references():
    from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler

    s = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    s.args = SimpleNamespace(block_size=16)
    s.draft_cut = BoundedDraftCut(16)
    s.cancelled = set()
    s._lagged_repair_budget = [0, 0]
    s._last_draft_row_ratio = [1.0, 1.0]
    # 60 new requests (no ref) + 1 stale request with ref=0 -> MUST refresh dense!
    s.members = {i: {"limit": 100} for i in range(61)}
    s.members[0]["draft_cut_reference_keep"] = 0
    batch = {
        "ids": list(range(61)),
        "prefix": [64] * 61,
        "output": [[1, 2]] * 61,
        "packet": {"counts": [4] * 61},
    }
    s.batches = [batch, batch]
    pkt = {"starts": [64] * 61}
    s._plan_draft_cut(0, batch, pkt, paired=True)
    assert pkt["draft_cut_budget"] == [0, 0]


def test_predict_draft_uses_measured_head_ms_without_overdiscounting():
    profile = {
        "format": "psd_tbo_dcut_cost",
        "block_size": 16,
        "overlap_committed": 6,
        "verify": [{"batch_size": 64, "context": 512, "length": 6, "milliseconds": 45.0}],
        "draft": [{"batch_size": 64, "context": 512, "length": 6, "milliseconds": 50.0}],
        "overlap_draft": [{"batch_size": 64, "context": 512, "length": 6, "milliseconds": 50.0}],
    }
    cost = CostModel(profile)
    # Real LM head for 960 rows is 18 ms; for 480 rows is 10 ms -> saving = 8 ms (not 0.85*50*0.5=21ms!)
    cost.set_draft_head_ms({96: 3.0, 480: 10.0, 960: 18.0})
    pred_half = cost.predict_draft(64, 512, 6, row_ratio=0.5)
    assert abs(pred_half - 42.0) < 1e-6
    pred_tiny = cost.predict_draft(64, 512, 6, row_ratio=0.1)
    assert abs(pred_tiny - 35.0) < 1e-6


def test_draft_cut_overlap_gate_skips_sparse_when_dense_fits_under_verify():
    policy = BoundedDraftCut(16)
    # Dense draft (18ms) <= 0.95 * peer_verify (25ms) -> skip sparse cut (run dense).
    assert policy.choose(
        16, [15] * 16, 96, context=512, paired=True, peer_batch_size=16,
        dense_draft_ms=18.0, peer_verify_ms=25.0,
    ) == (0, 0)
    # Dense draft (24ms) > 0.95 * peer_verify (20ms) -> activate sparse cut.
    plan = policy.choose(
        16, [15] * 16, 96, context=512, paired=True, peer_batch_size=16,
        dense_draft_ms=24.0, peer_verify_ms=20.0,
    )
    assert plan[0] > 0


def test_scheduler_plan_draft_cut_overlap_gate_and_same_step_repair_ctx():
    s = sched_mod.TwoMicroBatchScheduler.__new__(sched_mod.TwoMicroBatchScheduler)
    s.args = SimpleNamespace(block_size=16)
    s.cost = _cost_model()
    s.async_overlap = "on"
    s.draft_cut = BoundedDraftCut(16)
    s._last_draft_row_ratio = [0.5, 0.5]
    s._lagged_repair_budget = [0, 0]
    s._last_peer_verify_ms = [25.0, 10.0]  # lane 0 verify=25 (hides lane 1 dense=18), lane 1 verify=10 (draft-bound)
    s.cancelled = set()
    s.members = {i: {"limit": 100, "draft_cut_reference_keep": 6} for i in range(16)}
    batch0 = dict(ids=list(range(16)), prefix=[512] * 16, output=[[1]] * 16, packet=dict(starts=[512] * 16, counts=[4] * 16))
    batch1 = dict(ids=list(range(16)), prefix=[512] * 16, output=[[1]] * 16, packet=dict(starts=[512] * 16, counts=[4] * 16))
    s.batches = [batch0, batch1]

    # Lane 1 sees peer lane 0 verify=25ms >> dense draft=18ms -> overlap-gated to dense!
    pkt1 = dict(starts=[512] * 16, counts=[4] * 16)
    s._plan_draft_cut(1, batch1, pkt1, paired=True)
    assert pkt1["draft_cut_budget"] == [0, 0]
    assert "draft_cut_repair_ctx" not in pkt1
    assert s._last_draft_row_ratio[1] == 1.0

    # Lane 0 sees peer lane 1 verify=10ms < dense draft=18ms -> sparse + same-step repair ctx piggybacked!
    pkt0 = dict(starts=[512] * 16, counts=[4] * 16)
    s._plan_draft_cut(0, batch0, pkt0, paired=True)
    assert pkt0["draft_cut_budget"][0] > 0
    assert pkt0["draft_cut_repair_ctx"]["peer_verify_ms"] == pytest.approx(10.0)
    assert pkt0["draft_cut_repair_ctx"]["dense_rows"] == 240


def test_draft_worker_same_step_repair_selector_repairs_burst_with_zero_lag():
    from sglang.srt.speculative.psd_tbo.model import RemoteDraftExecutor

    device = torch.device("cpu")
    # 8 requests, window=16 (depth=15), total=120 rows.
    # Req 0..3 have history=1 but high confidence 0.98 (bursty!), req 4..7 have history=6, conf=0.20 (dead).
    req_conf = torch.tensor([0.98, 0.98, 0.98, 0.98, 0.20, 0.20, 0.20, 0.20])
    # Encode (req_idx * 15 + pos + 1) in hidden[:, 0]
    hidden_full = torch.zeros((8, 16, 2))
    for b in range(8):
        for d in range(15):
            hidden_full[b, d + 1, 0] = b * 15 + d + 1
    calls = []

    def project(h):
        calls.append(h.shape[0])
        ids = h[:, 0].long()
        real = ids > 0
        req_idx = ((ids - 1) // 15).clamp(0, 7)
        scores = torch.where(real, req_conf[req_idx], torch.ones_like(req_idx, dtype=torch.float32))
        return torch.where(real, ids, torch.full_like(ids, 1000)), scores

    buckets = {32: True, 64: True, 96: True}
    head_ms = {32: 1.5, 64: 2.5, 96: 3.5}
    worker = SimpleNamespace(
        device=device, window=16, mask=0, embedding=torch.zeros(16, 2),
        bounded_head=SimpleNamespace(
            supports=lambda p, r: p in buckets and (r == 0 or r in buckets),
            project=project,
            buckets=buckets,
            head_ms=head_ms,
        ),
        bounded_graph=object(), dense_graph=object(),
        runner=SimpleNamespace(decode_cuda_graph_runner=None),
        last_graph=False,
        forward=lambda **_: SimpleNamespace(hidden_states=hidden_full.reshape(-1, 2)),
        draft_head=None,
    )
    # Lagged repair passed in budget is 0, but peer_verify_ms=30ms leaves plenty of free overlap slack!
    response, _ = RemoteDraftExecutor.propose(
        worker, list(range(8)), [0] * 8, torch.zeros(8, dtype=torch.int64),
        draft_cut_budget=[32, 0], draft_cut_k=24,
        probe_limits=[15] * 8, probe_history=[1, 1, 1, 1, 6, 6, 6, 6],
        draft_cut_repair_ctx=dict(
            stage1_ms=10.0, peer_verify_ms=30.0, aux_ms=0.0, dense_rows=120, quantum=32,
        ),
    )
    # Same-step selector overrides lagged repair=0 -> runs Stage-2 repair=32 or 64 immediately!
    assert response["draft_cut_budget"][0] == 32
    assert response["draft_cut_budget"][1] >= 32
    assert calls == [32, response["draft_cut_budget"][1]]
    assert response["draft_cut_counts"]["repair_rows"] > 0


def test_update_draft_cut_history_preserves_prior_on_right_censored_ceiling_hit():
    s = sched_mod.TwoMicroBatchScheduler.__new__(sched_mod.TwoMicroBatchScheduler)
    s.draft_cut = BoundedDraftCut(16)
    s.members = {
        0: {"draft_cut_keep": 10},  # hit offered ceiling=6 -> do NOT shrink below 10
        1: {"draft_cut_keep": 10},  # stopped early at 4 < offered 6 -> shrink normally to 4
    }
    batch = {"ids": [0, 1]}
    response = {"draft_cut_budget": [32, 0], "draft_candidate_limits": [6, 6]}
    s._update_draft_cut_history(batch, response, keep=[7, 5])  # keep includes anchor (+1)
    assert s.members[0]["draft_cut_keep"] == 10
    assert s.members[1]["draft_cut_keep"] == 4


def test_select_batch_full_keep_clones_without_aliasing():
    import torch
    from sglang.srt.speculative.psd_tbo.scheduler import select_batch

    features = torch.arange(20, dtype=torch.float32).view(5, 4)
    tokens = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int64)
    bonus = torch.tensor([100, 200], dtype=torch.int64)
    batch = dict(
        ids=[7, 9],
        prefix=[12, 20],
        bonus=bonus,
        output=[[1, 2], [3]],
        packet=dict(request_ids=[7, 9], starts=[10, 18], counts=[2, 3]),
        tensors=dict(features=features, bonus=bonus, tokens=tokens),
    )

    kept_all = select_batch(batch, [0, 1])
    assert kept_all["ids"] == [7, 9]
    assert kept_all["packet"]["counts"] == [2, 3]
    assert torch.equal(kept_all["tensors"]["features"], features)
    assert torch.equal(kept_all["tensors"]["tokens"], tokens)
    assert torch.equal(kept_all["bonus"], bonus)
    # Must own independent storage so VerifyWorkspace reuse cannot corrupt it.
    assert kept_all["tensors"]["features"].data_ptr() != features.data_ptr()
    assert kept_all["tensors"]["tokens"].data_ptr() != tokens.data_ptr()
    assert kept_all["bonus"].data_ptr() != bonus.data_ptr()

    kept_sub = select_batch(batch, [1])
    assert kept_sub["ids"] == [9]
    assert kept_sub["packet"]["counts"] == [3]
    assert torch.equal(kept_sub["tensors"]["features"], features[2:])
    assert torch.equal(kept_sub["tensors"]["tokens"], tokens[2:])
    assert torch.equal(kept_sub["bonus"], bonus[1:])
