"""Unit tests for Cost-Aware Active-Frontier Repair, CostModel linkage, and Elastic Lane Controller."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.dflash_draft_probe import active_frontier_swap_stats
from sglang.srt.speculative.psd_tbo import scheduler as sched_mod
from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel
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




def test_prefill_uses_native_min_free_slots_delayer():
    from sglang.srt.speculative.psd_tbo.admission import build_min_free_slots_delayer

    s = sched_mod.TwoMicroBatchScheduler.__new__(sched_mod.TwoMicroBatchScheduler)
    s.args = SimpleNamespace(microbatch=64)
    s._tail_merge_state = "paired"
    s._tail_slot_width = 64
    s.pending_lane = 1
    s.turn = 0
    s.partial_prompt = None
    s.ready = [None, None]
    s.batches = [{"ids": list(range(63))}, {"ids": list(range(64, 128))}]
    s.free = [[63], []]
    s.waiting = deque([{"tokens": [1]}])
    s.can_admit_next = lambda lane: True
    s.prefill_fits = lambda lane: True

    # With delayer disabled (min_free_slots_delay=1), 1 free slot admits immediately.
    s.min_free_slots_delay, s.min_free_slots_delayer = build_min_free_slots_delayer(
        1, 64, is_dflash_family=True
    )
    assert s.min_free_slots_delayer is None
    assert s._prefill_lane() == 0
    assert not s.can_defer_handoff(0)
    s.prefill_fits = lambda lane: False
    assert s._prefill_lane() is None

    # With native DFlash default (4 free slots), 1-3 free slots delay and 4 free slots admit.
    s.prefill_fits = lambda lane: True
    s.min_free_slots_delay, s.min_free_slots_delayer = build_min_free_slots_delayer(
        None, 64, is_dflash_family=True
    )
    assert s.min_free_slots_delay == 4
    assert s._prefill_lane() is None
    s.batches[0]["ids"] = list(range(61))
    s.free[0] = [61, 62, 63]
    assert s._prefill_lane() is None
    s.batches[0]["ids"] = list(range(60))
    s.free[0] = [60, 61, 62, 63]
    assert s._prefill_lane() == 0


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
