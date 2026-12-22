"""Unit tests for JointBudgetAllocator (rho=0.9, right-censored Beta-Geometric, probe-based replay)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.speculative.block_cut.frontier import (
    prior_survival_mask,
    project_bounded_draft_cut,
)
from sglang.srt.speculative.psd_tbo.dcut import CostModel
from sglang.srt.speculative.psd_tbo.draft_cut import (
    JointBudgetAllocator,
    extract_head_plateaus,
)
from sglang.srt.speculative.psd_tbo.model import RemoteDraftExecutor
from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_cost_model(*, draft_ms=54.4, head_ms=None, verify_pts=None):
    if verify_pts is None:
        verify_pts = [(1.0, 20.26), (2.0, 25.25), (4.0, 35.62), (8.0, 60.57), (12.0, 87.39), (16.0, 111.89)]
    profile = {
        "format": "psd_tbo_dcut_cost",
        "block_size": 16,
        "overlap_committed": 6,
        "verify_graph_tokens": [8, 16, 24, 32, 48, 64, 128, 192, 256, 320, 352, 384, 448, 512, 640, 768, 960, 1024],
        "verify": [
            {"batch_size": 64, "context": 512, "length": l, "milliseconds": ms}
            for l, ms in verify_pts
        ],
        "serial_verify": [
            {"batch_size": 64, "context": 512, "length": l, "milliseconds": ms * 0.9}
            for l, ms in verify_pts
        ],
        "draft": [
            {"batch_size": 64, "context": 512, "length": 6, "milliseconds": draft_ms},
        ],
        "overlap_draft": [
            {"batch_size": 64, "context": 512, "length": l, "milliseconds": draft_ms}
            for l, _ in verify_pts
        ],
    }
    cost = CostModel(profile)
    if head_ms is None:
        head_ms = {
            32: 3.10, 64: 3.20, 96: 3.30, 128: 3.35,
            160: 5.20, 192: 5.25, 224: 5.28, 256: 5.30,
            288: 7.25, 320: 7.31, 352: 7.33, 384: 7.35,
            416: 9.50, 448: 9.56, 480: 9.58, 512: 9.60,
            544: 11.86, 576: 11.93, 608: 11.94, 640: 11.96,
            672: 14.20, 704: 14.25, 768: 14.40, 896: 16.80, 928: 19.30,
        }
    cost.set_draft_head_ms(head_ms)
    return cost


def test_right_censored_beta_geometric_update_rho_09():
    ctrl = JointBudgetAllocator(16, rho=0.9)
    # New request starts at Laplace prior 0.5
    req_new = {}
    assert ctrl.request_prior(req_new) == pytest.approx(0.5)

    # Censored request (accepted all 5 verified draft tokens) -> rej stays 0, prior rises sharply
    req_cens = {}
    ctrl.update_request(req_cens, verified_draft=5, accepted_draft=5)
    assert req_cens["draft_cut_acc"] == pytest.approx(5.0)
    assert req_cens["draft_cut_rej"] == pytest.approx(0.0)
    assert ctrl.request_prior(req_cens) == pytest.approx(6.0 / 7.0)

    # Uncensored rejection (accepted 1 of 5) -> rej increments by 1
    req_rej = {}
    ctrl.update_request(req_rej, verified_draft=5, accepted_draft=1)
    assert req_rej["draft_cut_acc"] == pytest.approx(1.0)
    assert req_rej["draft_cut_rej"] == pytest.approx(1.0)
    assert ctrl.request_prior(req_rej) == pytest.approx(2.0 / 4.0)

    # Discounting with rho=0.9 on second step
    ctrl.update_request(req_cens, verified_draft=6, accepted_draft=2)
    assert req_cens["draft_cut_acc"] == pytest.approx(0.9 * 5.0 + 2.0)
    assert req_cens["draft_cut_rej"] == pytest.approx(1.0)

    # verified_draft=0 (anchor only) must not record a spurious rejection
    snap = dict(req_rej)
    ctrl.update_request(req_rej, verified_draft=0, accepted_draft=0)
    assert req_rej == snap


def test_prior_survival_mask_is_prefix_closed_and_respects_limits():
    priors = torch.tensor([0.90, 0.50, 0.20, 0.85])
    limits = torch.tensor([10, 10, 10, 2])
    legal = torch.arange(10)[None, :] < limits[:, None]
    mask = prior_survival_mask(priors, pilot=12, legal=legal)
    assert int(mask.sum().item()) == 12
    assert bool((mask & ~legal).sum().item() == 0)
    # Prefix-closed: no False followed by True along depth dimension
    for b in range(4):
        row = mask[b].tolist()
        seen_false = False
        for v in row:
            if not v:
                seen_false = True
            else:
                assert not seen_false, f"non-prefix mask for req {b}: {row}"
    # High-prior req 0 gets strictly more rows than low-prior req 2
    assert mask[0].sum().item() > mask[2].sum().item()
    # Req 3 capped by limit=2
    assert mask[3].sum().item() <= 2


def test_extract_head_plateaus_adapts_to_stepped_and_linear_gpus():
    a10 = {32: 3.1, 64: 3.2, 96: 3.3, 128: 3.35, 160: 5.2, 256: 5.3, 384: 7.35, 512: 9.6}
    p_a10 = [r for r, _ in extract_head_plateaus(a10, max_rows=512)]
    assert 128 in p_a10 and 256 in p_a10 and 384 in p_a10 and 512 in p_a10
    assert 32 not in p_a10 and 64 not in p_a10

    h100 = {32: 1.80, 64: 1.81, 128: 1.83, 256: 1.88, 384: 2.78, 512: 2.85}
    p_h100 = [r for r, _ in extract_head_plateaus(h100, max_rows=512)]
    assert p_h100 == [256, 512]

    linear = {r: 0.8 + 0.02 * r for r in range(32, 929, 32)}
    p_lin = extract_head_plateaus(linear, max_rows=928, max_points=8)
    assert 2 <= len(p_lin) <= 8


def test_joint_budget_picks_1stage_on_low_var_and_dense_on_strong_verify_bound():
    B, D = 64, 15
    limits = [D] * B
    reqs = [{"draft_cut_acc": 2.0, "draft_cut_rej": 1.0} for _ in range(B)]
    # Low-variance short acceptance (~2 tokens/req): 1-stage should easily beat Dense and 2-stage!
    q_short = np.full((B, D), 0.15, dtype=np.float32)
    q_short[:, 0] = 0.85
    q_short[:, 1] = 0.75
    q_short[:, 2] = 0.45
    q_short.setflags(write=False)  # verify read-only numpy buffer from _bin_frames works!

    cost_db = _make_cost_model(draft_ms=54.4)
    ctrl_db = JointBudgetAllocator(16, rho=0.9)
    priors = [ctrl_db.request_prior(r) for r in reqs]
    best_plan, best_k = ctrl_db.observe_dense_probe(
        q_short, limits, priors, bs=B, context=512.0, committed=3.0, paired=True, cost=cost_db
    )
    assert best_plan[0] > 0 and best_plan[1] == 0  # picks 1-Stage (R=0)!
    assert best_k <= 384

    # Strong Verify-bound (D_dense=25ms << V(K*)=60ms): MUST pick Dense (0, 0) to protect MAT!
    q_long = np.full((B, D), 0.90, dtype=np.float32)
    cost_vb = _make_cost_model(draft_ms=25.0)
    ctrl_vb = JointBudgetAllocator(16, rho=0.9)
    best_vb, _ = ctrl_vb.observe_dense_probe(
        q_long, limits, priors, bs=B, context=512.0, committed=6.0, paired=True, cost=cost_vb
    )
    assert best_vb == (0, 0)


def test_joint_budget_picks_2stage_on_high_variance_bursts():
    B, D = 64, 15
    limits = [D] * B
    # Half requests looked cold in history (prior low) but suddenly burst to 12 high-conf tokens!
    reqs = []
    q_burst = np.full((B, D), 0.10, dtype=np.float32)
    for i in range(B):
        if i < 20:
            reqs.append({"draft_cut_acc": 0.5, "draft_cut_rej": 2.0})  # low prior ~0.33
            q_burst[i, :12] = 0.95  # sudden burst!
        elif i < 40:
            reqs.append({"draft_cut_acc": 9.0, "draft_cut_rej": 0.5})  # high prior ~0.87
            q_burst[i, :1] = 0.15  # sudden drop!
        else:
            reqs.append({"draft_cut_acc": 4.0, "draft_cut_rej": 1.0})
            q_burst[i, :5] = 0.88

    cost = _make_cost_model(draft_ms=54.4)
    ctrl = JointBudgetAllocator(16, rho=0.9)
    priors = [ctrl.request_prior(r) for r in reqs]
    best_plan, _ = ctrl.observe_dense_probe(
        q_burst, limits, priors, bs=B, context=512.0, committed=5.0, paired=True, cost=cost
    )
    # 2-Stage (R > 0) catches the 20 bursty requests without paying full Dense!
    assert best_plan[0] > 0 and best_plan[1] > 0


def test_project_bounded_with_priors_zero_sync_and_budget_gt_pilot():
    # Even when budget (k_ref=40) > pilot (32), Stage-2 repair works cleanly with zero NaN.
    limits = torch.tensor([10] * 8)
    history = torch.zeros(8, dtype=torch.int64)
    priors = torch.tensor([0.9, 0.85, 0.8, 0.75, 0.3, 0.3, 0.2, 0.2])
    hidden = torch.arange(1, 81, dtype=torch.float32).view(8, 10, 1)
    req_conf = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.96, 0.95, 0.94, 0.93])
    calls = []

    def head(h):
        calls.append(h.shape[0])
        ids = h.squeeze(1).long()
        real = ids > 0
        req_idx = ((ids - 1) // 10).clamp(0, 7)
        scores = torch.where(real, req_conf[req_idx], torch.ones_like(req_idx, dtype=torch.float32))
        return torch.where(real, ids, torch.full_like(ids, 1000)), scores

    tokens, scores, lengths, repairs = project_bounded_draft_cut(
        hidden, head, limits, priors, budget=40, pilot=32, repair=16,
    )
    assert calls == [32, 16]
    assert int(repairs.sum().item()) == 16
    assert bool(torch.isfinite(scores).all())
    assert int(repairs[4:].sum().item()) > int(repairs[:4].sum().item())


def test_scheduler_joint_budget_receives_head_ms_on_dense_step1_and_runs_worker():
    cost = _make_cost_model(draft_ms=54.4, head_ms={})
    assert cost.draft_head_ms == {}

    s = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    s.rank = 0
    s.args = SimpleNamespace(block_size=16, auto_overlap_margin=1.0)
    s.cost = cost
    s.draft_cut = JointBudgetAllocator(16, rho=0.9, min_sparse_batch=4)
    s.cancelled = set()
    s.async_overlap = "on"
    s.pending_lane = 0
    s.pending_verifies = []
    s.pending_choices = []
    s.pending_had_prefill = False
    s._tail_pending_rpc = None
    s._last_draft_row_ratio = [1.0, 1.0]
    s._last_draft_plan = [None, None]
    s._pending_probe_meta = [None, None]
    s._lagged_repair_budget = [None, None]
    s._last_peer_verify_ms = [0.0, 0.0]
    s.ready = [None, None]
    s.executor = SimpleNamespace(device="cpu")
    s.stats = dict(
        draft_rpc_ms=0.0,
        aux_draft_wait_ms=0.0,
        draft_rpc_wall_overlap_steps=0,
        draft_rpc_wall_overlap_ms=0.0,
        rpc_io={k: dict(calls=0, rpc_ms=0.0, rpc_max_ms=0.0, upload_bytes=0, download_bytes=0) for k in ("prefill", "decode")},
        lane_stats={"0": dict(draft_rpc_ms=0.0, draft_calls=0), "1": dict(draft_rpc_ms=0.0, draft_calls=0)},
    )
    s.members = {i: {"limit": 100, "draft_cut_acc": 2.0, "draft_cut_rej": 1.0} for i in range(8)}
    pkt = dict(starts=[64] * 8, counts=[4] * 8)
    batch = dict(ids=list(range(8)), prefix=[512] * 8, output=[[1]] * 8, packet=pkt)
    s.batches = [batch, batch]

    # Step 1: cost has no draft_head_ms yet -> plans Dense [0, 0]
    s._plan_draft_cut(0, batch, pkt, paired=True)
    assert pkt["draft_cut_budget"] == [0, 0]
    assert "probe_priors" not in pkt

    # Worker responds on Dense step 1 carrying draft_head_ms -> MUST be ingested!
    head_ms = {32: 3.1, 64: 5.2, 96: 7.3, 128: 12.0}
    resp = dict(
        target_rpc_start_ns=0,
        target_rpc_end_ns=50_000_000,
        draft_cut_budget=[0, 0],
        draft_head_ms=head_ms,
        confidence=[[0.8, 0.7] + [0.1] * 13 for _ in range(8)],
    )
    s.accept_ready((resp, [[0] * 16 for _ in range(8)]))
    assert s.cost.draft_head_ms == head_ms

    # Step 2: 1 cold probe runs Dense and immediately calibrates JointBudgetAllocator!
    pkt_p = dict(starts=[64] * 8, counts=[4] * 8)
    batch["packet"] = pkt_p
    s.pending_lane = 0
    s._plan_draft_cut(0, batch, pkt_p, paired=True)
    assert pkt_p["draft_cut_budget"] == [0, 0]
    assert s._pending_probe_meta[0]["is_probe"] is True
    s.accept_ready((resp, [[0] * 16 for _ in range(8)]))
    assert s.draft_cut.stats["cold_probes"] == 1

    # Step 3: calibrated -> switches immediately to sparse plan with probe_priors!
    pkt_s = dict(starts=[64] * 8, counts=[4] * 8)
    batch["packet"] = pkt_s
    s._plan_draft_cut(0, batch, pkt_s, paired=True)
    assert pkt_s["draft_cut_budget"][0] > 0
    assert len(pkt_s["probe_priors"]) == 8
    assert "draft_cut_repair_ctx" not in pkt_s

    # Short peer prefills must NOT trigger spurious Dense probes before probe_period!
    st = s.draft_cut._get_bucket(8, True)
    st["steps_since_probe"] = 8
    s.waiting = [object()]
    s.free = [[], [99]]
    pkt_f = dict(starts=[64] * 8, counts=[4] * 8)
    batch["packet"] = pkt_f
    s._plan_draft_cut(0, batch, pkt_f, paired=True)
    assert pkt_f["draft_cut_budget"][0] > 0
    assert s._pending_probe_meta[0] is None

    # Verify RemoteDraftExecutor.propose runs probe_priors with ZERO swap_stats
    hidden_full = torch.zeros((8, 16, 2))
    for b in range(8):
        for d in range(15):
            hidden_full[b, d + 1, 0] = b * 15 + d + 1
    calls = []

    def project(h):
        calls.append(h.shape[0])
        ids = h[:, 0].long()
        return ids, torch.full((ids.numel(),), 0.6)

    worker = SimpleNamespace(
        device=torch.device("cpu"), window=16, mask=0, embedding=torch.zeros(16, 2),
        bounded_head=SimpleNamespace(
            supports=lambda p, r: p in head_ms and (r == 0 or r in head_ms),
            project=project,
            buckets=head_ms,
            head_ms=head_ms,
        ),
        bounded_graph=object(), dense_graph=object(),
        runner=SimpleNamespace(decode_cuda_graph_runner=None),
        last_graph=False,
        forward=lambda **_: SimpleNamespace(hidden_states=hidden_full.reshape(-1, 2)),
        draft_head=None,
    )
    out_resp, _ = RemoteDraftExecutor.propose(
        worker, list(range(8)), [0] * 8, torch.zeros(8, dtype=torch.int64),
        draft_cut_budget=[64, 0], draft_cut_k=32,
        probe_limits=[15] * 8, probe_history=[0] * 8,
        probe_priors=[0.75] * 8,
    )
    assert calls == [64]
    assert out_resp["draft_cut_budget"] == [64, 0]
    assert "draft_cut_swap_stats" not in out_resp
    assert out_resp["draft_cut_counts"]["repair_rows"] == 0

def test_native_serial_joint_budget_picks_sparse_and_syncs_tp():
    from sglang.srt.speculative.dflash_probe_graph import NativeSerialCostAdapter

    class FakeSpsTable:
        # Dense step time = 25ms + 0.04 * (bs + k) ms (serial draft + verify)
        def lookup(self, total_tokens):
            ms = 25.0 + 0.04 * float(total_tokens)
            return 1000.0 / ms

    class FakePlanner:
        def _cost_table_for_graph(self, bs, grid, draft_bs=None):
            return FakeSpsTable()

    head_ms = {16: 1.5, 32: 1.6, 64: 1.7, 128: 1.8, 256: 3.5, 512: 6.5, 768: 9.5, 1024: 13.0}
    runner = SimpleNamespace(
        decode_cuda_graph_runner=SimpleNamespace(
            ragged_verify_mode=True,
            capture_num_tokens=[64, 128, 192, 256, 384, 512, 768, 1024],
        )
    )
    adapter = NativeSerialCostAdapter(FakePlanner(), head_ms, runner, depth=15)
    # Check exact serial step time reconstruction: v_eff + predict_draft_plan(0, 0) == dense_step_ms
    vgrid = adapter.verify_grid_costs(64, 0.0, 64 * 15, paired=False)
    assert len(vgrid) >= 4
    k0, v_eff0, ov0 = vgrid[0]
    assert ov0 == 0.0
    assert v_eff0 + adapter.predict_draft_plan(64, 0.0, 1.0, (0, 0)) == pytest.approx(
        25.0 + 0.04 * (64 + k0)
    )

    # Low-variance short acceptance on native serial: should pick 1-Stage sparse (P < dense, R = 0)
    B, D = 64, 15
    q_short = np.full((B, D), 0.12, dtype=np.float32)
    q_short[:, 0] = 0.85
    q_short[:, 1] = 0.70
    priors = [0.65] * B
    ctrl_r0 = JointBudgetAllocator(16, row_quantum=16, rho=0.9)
    ctrl_r1 = JointBudgetAllocator(16, row_quantum=16, rho=0.9)

    p0, k0, is_p0, r0 = ctrl_r0.plan_native_step(B, B * D, B, has_head_ms=True, supported_buckets=head_ms)
    p1, k1, is_p1, r1 = ctrl_r1.plan_native_step(B, B * D, B, has_head_ms=True, supported_buckets=head_ms)
    assert is_p0 and is_p1 and p0 == (0, 0) and p1 == (0, 0)
    best_plan, best_k = ctrl_r0.observe_dense_probe(
        q_short, [D] * B, priors, bs=B, context=0.0, committed=1.0,
        paired=False, cost=adapter, probe_reason=r0,
    )
    ctrl_r1.set_bucket_plan(B, False, best_plan, best_k)

    # Next step: both TP ranks pick identical sparse 1-stage plan with ZERO divergence!
    plan_r0, kref_r0, probe_r0, _ = ctrl_r0.plan_native_step(B, B * D, B, has_head_ms=True, supported_buckets=head_ms)
    plan_r1, kref_r1, probe_r1, _ = ctrl_r1.plan_native_step(B, B * D, B, has_head_ms=True, supported_buckets=head_ms)
    assert not probe_r0 and not probe_r1
    assert plan_r0 == plan_r1
    assert kref_r0 == kref_r1
    assert plan_r0[0] > 0 and plan_r0[1] == 0
    assert plan_r0[0] in head_ms


def test_coarse_batch_buckets_prevent_cold_probe_storms():
    ctrl = JointBudgetAllocator(16, row_quantum=32, rho=0.9)
    # Jitter within [193..256] shares a single bucket 256 (no extra cold probes)
    assert len({ctrl.batch_bucket(b) for b in range(193, 257)}) == 1
    assert ctrl.batch_bucket(240) == 256
    assert ctrl.batch_bucket(100) == 128
    assert ctrl.batch_bucket(60) == 64


def test_native_exact_verify_cut_respects_projected_cap_and_td_plus_tv():
    from sglang.srt.speculative.dflash_dcut import DFlashDcutPlanner
    from sglang.srt.speculative.dspark_components.dspark_sps import SpsAdditiveCostTable

    # Additive dense step cost: 20ms + 0.1ms * (bs + k)
    sps_table = SpsAdditiveCostTable(
        bias_seconds=0.020,
        bs_probes=[1, 64],
        alpha_seconds=[0.0, 0.0],
        m_probes=[16, 1024],
        theta_seconds=[0.0016, 0.1024],
    )
    planner = DFlashDcutPlanner.__new__(DFlashDcutPlanner)
    planner.mode = "auto"
    planner.window = 16
    planner.draft_request_ratio = 1.0
    from sglang.srt.speculative.dspark_components.dspark_planner import DSparkScheduleConfig
    planner.cfg = DSparkScheduleConfig(gamma=15, survival_eps=0.0)
    planner.table = sps_table
    planner._graph_cost_tables = {}
    planner.kept_tokens = planner.total_tokens = planner.graph_tokens = planner.steps = 0
    planner.drafted_requests = planner.total_requests = 0
    planner._staged_bs = planner._staged_draft_bs = planner._staged_confidence = planner._staged_event = None
    planner.calibrator = planner.forced_budget_frac = planner.last_predicted_step_ms = None
    planner.metrics = planner._metric_pending = None

    runner = SimpleNamespace(
        decode_cuda_graph_runner=SimpleNamespace(
            ragged_verify_mode=True,
            capture_num_tokens=[64, 128, 256, 512, 768, 1024],
        )
    )

    bs, depth = 64, 15
    # Suppose Draft Cut only projected 3 tokens per request (total P+R = 192), all high confidence.
    # Unprojected positions are set to 0.0 (NOT imputed!).
    conf = torch.zeros((bs, depth), dtype=torch.float32)
    conf[:, :3] = 0.95
    proj_lens = torch.full((bs,), 3, dtype=torch.long)

    # Exact Verify Cut MUST strictly satisfy K <= P + R = 192 and open the 256-token graph (NOT 512!)
    layout = planner.plan(
        confidence=conf,
        model_runner=runner,
        projected_lens=proj_lens,
        exact_budget=True,
        head_delta_ms=-5.0,
    )
    chosen_k = int(layout.total_verify_tokens - bs)
    assert chosen_k <= int(proj_lens.sum().item())
    assert chosen_k == 192
    assert int(layout.graph_num_tokens) == 256
    assert int(layout.verify_lens.sum().item() - bs) == chosen_k
    # Exact path must NOT populate lagged staged buffer
    assert planner._staged_confidence is None

    # Now test that smaller t_d (negative head_delta_ms) shifts optimal K cleanly with current real q:
    # 3 strong tokens/req (192 total), 4 weak tokens/req (next 256 total with ~0.25 survival)
    conf2 = torch.zeros((bs, depth), dtype=torch.float32)
    conf2[:, :3] = 0.95
    conf2[:, 3:7] = 0.72
    proj_lens2 = torch.full((bs,), 7, dtype=torch.long)
    layout_dense_td = planner.plan(
        confidence=conf2, model_runner=runner, projected_lens=proj_lens2,
        exact_budget=True, head_delta_ms=0.0,
    )
    layout_fast_td = planner.plan(
        confidence=conf2, model_runner=runner, projected_lens=proj_lens2,
        exact_budget=True, head_delta_ms=-18.0,
    )
    # With smaller t_d, marginal cost of larger verify bucket is relatively steeper -> K_fast <= K_dense
    assert int(layout_fast_td.total_verify_tokens) <= int(layout_dense_td.total_verify_tokens)
    assert int(layout_fast_td.total_verify_tokens - bs) <= int(proj_lens2.sum().item())
