"""Unit tests for Phase 1-2 block_cut, block_proposer, DFlash2 selector, and sparse rejection sampling."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.speculative.block_cut import (
    HostOnlineAcceptanceCalibrator,
    best_period_budget,
    chain_keep,
    rank_chain,
    ranked_gains,
    select_tbo_repair_budget,
)
from sglang.srt.speculative.block_proposer import (
    BoundedTopKHead,
    DraftCapabilities,
    IndependentBlockProposer,
    SelectorBlockProposer,
    calibrated_selector_confidence,
    capabilities_for,
    compute_topk_and_lse,
    draft_capabilities,
    ragged_prefix_selector_walk,
)
from sglang.srt.speculative.psd_tbo.draft_executor import RemoteDraftExecutor
from sglang.srt.speculative.psd_tbo.executor_base import greedy_commit
from sglang.srt.speculative.psd_tbo.target_executor import (
    _target_probs_row,
    sparse_topk_rejection_accept,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_selector(vocab=64, hidden=16, rank=8, top_k=8, seed=0):
    torch.manual_seed(seed)
    sel = CandidateSelector(
        hidden_size=hidden, vocab_size=vocab, state_rank=rank, top_k=top_k
    )
    sel.predecessor_codebook.data.normal_(0.0, 0.25)
    sel.successor_codebook.data.normal_(0.0, 0.25)
    sel.hidden_projection.weight.data.normal_(0.0, 0.25)
    return sel


def test_draft_capabilities_resolution_and_selector_auto_upgrade():
    c1 = capabilities_for("dflash")
    assert c1.is_block_draft and c1.supports_verify_cut and c1.supports_draft_cut
    assert not c1.supports_selector_walk and not c1.supports_sparse_rejection

    c2 = capabilities_for("dflash2")
    assert c2.is_block_draft and c2.is_dflash_family
    assert c2.supports_selector_walk and c2.supports_sparse_rejection
    assert c2.supports_verify_cut and c2.supports_draft_cut and c2.supports_async_overlap

    # Model with candidate_selector auto-upgrades even when args.draft_algorithm == "dflash"
    args = SimpleNamespace(draft_algorithm="dflash")
    model_v2 = SimpleNamespace(candidate_selector=object())
    auto_c2 = draft_capabilities(args, model=model_v2)
    assert auto_c2.supports_selector_walk and auto_c2.supports_sparse_rejection

    c_ar = capabilities_for("eagle3")
    assert c_ar.is_ar_draft and c_ar.uses_target_features and not c_ar.supports_draft_cut


def test_bounded_topk_head_lse_all_exact_full_vocab_calibration():
    torch.manual_seed(42)
    vocab, hidden, top_k, n = 128, 16, 8, 12
    weight = torch.randn((vocab, hidden), dtype=torch.float32) * 0.4
    h = torch.randn((n, hidden), dtype=torch.float32)

    head = BoundedTopKHead(weight, max_rows=32, top_k=top_k, row_quantum=4)
    cand_ids, unary_logits, lse_all = head.project(h)

    # Dense reference
    full_logits = h @ weight.T
    full_probs = torch.softmax(full_logits, dim=-1)
    top1_prob_ref = full_probs.amax(dim=-1)

    # Zero selector edge delta -> calibrated_selector_confidence MUST equal exact full-vocab top1 prob!
    chosen_idx = unary_logits.argmax(dim=-1)
    cal_conf = calibrated_selector_confidence(
        unary_logits, chosen_idx, unary_logits, lse_all
    )
    assert torch.allclose(cal_conf, top1_prob_ref, atol=1e-5)

    # Naive Top-K-only softmax strictly overestimates when tail mass > 0
    naive_topk_conf = torch.softmax(unary_logits, dim=-1).amax(dim=-1)
    assert bool(torch.all(cal_conf <= naive_topk_conf + 1e-6))
    assert float((naive_topk_conf - cal_conf).mean().item()) > 0.10


def test_ragged_prefix_selector_walk_matches_candidate_selector_and_stage2_resume():
    vocab, hidden, rank, top_k, bs, depth = 64, 16, 8, 8, 4, 6
    sel = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=7)
    weight = torch.randn((vocab, hidden), dtype=torch.float32) * 0.5
    hs = torch.randn((bs, depth, hidden), dtype=torch.float32)
    anchors = torch.randint(0, vocab, (bs,), dtype=torch.int64)

    cand_flat, unary_flat, lse_flat = compute_topk_and_lse(
        hs.reshape(bs * depth, hidden), weight, top_k
    )
    cand_ids = cand_flat.view(bs, depth, top_k)
    unary_logits = unary_flat.view(bs, depth, top_k)
    lse_all = lse_flat.view(bs, depth)

    # 1. Exact equivalence with CandidateSelector.build_lattice + sample_path (mixed greedy + sampling)
    temps = torch.tensor([1.0, 0.7, 1.2, 1.0], dtype=torch.float32)
    greedy_mask = torch.tensor([True, False, False, True], dtype=torch.bool)
    uniforms = torch.rand((bs, depth), dtype=torch.float32)

    scores_ref = sel.build_lattice(
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        hidden_states=hs,
        anchor_token_ids=anchors,
    )
    tok_ref, q_ref = sel.sample_path(
        candidate_ids=cand_ids,
        scores=scores_ref,
        uniforms=uniforms,
        temperatures=temps,
        greedy_mask=greedy_mask,
    )
    tok_walk, conf_walk, q_walk = ragged_prefix_selector_walk(
        sel,
        hidden_states=hs,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        lse_all=lse_all,
        anchor_token_ids=anchors,
        temperatures=temps,
        greedy_mask=greedy_mask,
        uniforms=uniforms,
    )
    assert torch.equal(tok_walk, tok_ref)
    assert torch.allclose(q_walk, q_ref, atol=1e-5)
    assert bool(torch.all((conf_walk >= 0.0) & (conf_walk <= 1.0)))

    # 2. Stage-1 ragged prefix + Stage-2 resume MUST match full dense walk identically!
    stage1_lens = torch.tensor([2, 3, 1, 4], dtype=torch.int64)
    pos = torch.arange(depth)[None, :]
    mask1 = pos < stage1_lens[:, None]
    tok1, conf1, q1 = ragged_prefix_selector_walk(
        sel,
        hidden_states=hs,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        lse_all=lse_all,
        anchor_token_ids=anchors,
        valid_mask=mask1,
        temperatures=temps,
        greedy_mask=greedy_mask,
        uniforms=uniforms,
    )
    assert bool(torch.all(conf1[~mask1] == -1.0))
    assert torch.equal(tok1[mask1], tok_ref[mask1])

    # Resume from Stage-1 to full mask -> bit-exact suffix continuation!
    tok2, conf2, q2 = ragged_prefix_selector_walk(
        sel,
        hidden_states=hs,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        lse_all=lse_all,
        anchor_token_ids=anchors,
        valid_mask=torch.ones_like(mask1),
        temperatures=temps,
        greedy_mask=greedy_mask,
        uniforms=uniforms,
        start_tokens=tok1,
        start_pos=stage1_lens,
    )
    combined_tok = torch.where(mask1, tok1, tok2)
    combined_conf = torch.where(mask1, conf1, conf2)
    combined_q = torch.where(mask1.unsqueeze(-1), q1, q2)
    assert torch.equal(combined_tok, tok_ref)
    assert torch.allclose(combined_conf, conf_walk, atol=1e-6)
    assert torch.allclose(combined_q, q_ref, atol=1e-5)


def test_selector_block_proposer_tbo_bounded_same_step_repair_and_sparse_sampling():
    vocab, hidden, rank, top_k, bs, depth = 64, 16, 8, 8, 8, 15
    sel = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=11)
    # Create sharp logits for bursty requests 0..3 and flat logits for hard requests 4..7
    weight = torch.zeros((vocab, hidden), dtype=torch.float32)
    weight[0, 0] = 6.0  # makes reqs with h[:,0]>0 very confident (~0.97)
    weight[1:, 1:] = torch.randn((vocab - 1, hidden - 1)) * 0.05
    hs = torch.zeros((bs, depth, hidden), dtype=torch.float32)
    hs[:4, :, 0] = 1.5
    hs[4:, :, 1:] = torch.randn((4, depth, hidden - 1)) * 0.1
    anchors = torch.zeros((bs,), dtype=torch.int64)

    topk_head = BoundedTopKHead(weight, max_rows=bs * depth, top_k=top_k, row_quantum=16)
    topk_head.head_ms = {16: 1.0, 32: 1.8, 48: 2.5, 64: 3.2}
    proposer = SelectorBlockProposer(selector=sel, topk_head=topk_head, window=depth + 1)

    limits = torch.full((bs,), depth, dtype=torch.int64)
    history = torch.tensor([1, 1, 1, 1, 5, 5, 5, 5], dtype=torch.int64)
    sampling = [(0.8, 0, 1.0, 0.0)] * 4 + [None] * 4

    # Free overlap slack (peer_verify_ms=30 >> stage1_ms=8) triggers same-step repair!
    proposal = proposer.propose_bounded(
        hs,
        anchor_token_ids=anchors,
        limits=limits,
        history=history,
        budget=24,
        pilot=32,
        repair=0,
        repair_ctx=dict(stage1_ms=8.0, peer_verify_ms=30.0, aux_ms=0.0, dense_rows=120, quantum=16),
        sampling=sampling,
    )
    assert proposal.repair_rows_budget >= 16
    assert proposal.repair_rows_executed > 0
    assert proposal.candidate_ids.shape == (bs, depth, top_k)
    assert proposal.q_rows.shape == (bs, depth, top_k)
    # Sampling rows sum to 1 on every projected position
    for b in range(4):
        for d in range(proposal.candidate_limits[b]):
            assert proposal.q_rows[b, d].sum().item() == pytest.approx(1.0, abs=1e-5)

    # RemoteDraftExecutor.propose integration returns candidate_ids & q_rows when sampling is active
    full_hidden = torch.cat([torch.zeros((bs, 1, hidden)), hs], dim=1)
    worker = SimpleNamespace(
        device=torch.device("cpu"), window=depth + 1, mask=0, embedding=torch.zeros(vocab, hidden),
        bounded_head=topk_head, bounded_graph=object(), dense_graph=object(),
        runner=SimpleNamespace(decode_cuda_graph_runner=None),
        last_graph=False,
        forward=lambda **_: SimpleNamespace(hidden_states=full_hidden.reshape(-1, hidden)),
        draft_head=None,
        selector_proposer=proposer,
    )
    resp, tensors = RemoteDraftExecutor.propose(
        worker, list(range(bs)), [0] * bs, anchors,
        draft_cut_budget=[32, 0], draft_cut_k=24,
        probe_limits=[depth] * bs, probe_history=history.tolist(),
        draft_cut_repair_ctx=dict(stage1_ms=8.0, peer_verify_ms=30.0, aux_ms=0.0, dense_rows=120, quantum=16),
        sampling=sampling,
    )
    assert "candidate_ids" in tensors and "q_rows" in tensors
    assert resp["draft_cut_budget"][1] >= 16
    assert resp["draft_cut_counts"]["repair_rows"] > 0

    # Under greedy (sampling=None), candidate_ids and q_rows are omitted to save bandwidth
    _, tensors_greedy = RemoteDraftExecutor.propose(
        worker, list(range(bs)), [0] * bs, anchors, sampling=None
    )
    assert "candidate_ids" not in tensors_greedy and "q_rows" not in tensors_greedy


def test_sparse_topk_rejection_accept_exact_target_distribution_and_ragged_keep():
    # Prove mathematically & statistically that sparse_topk_rejection_accept preserves
    # exact target marginal distribution p(v) even when Top-K draft q is heavily biased!
    torch.manual_seed(123)
    vocab, top_k = 16, 4
    logits_0 = torch.tensor(
        [1.8, 1.4, 1.0, 0.7, 0.5, 0.4, 0.2, 0.1, -0.2, -0.5, -0.7, -1.0, -1.2, -1.5, -1.8, -2.0],
        dtype=torch.float32,
    )
    params = (0.9, 0, 0.95, 0.0)
    p_exact = _target_probs_row(logits_0, params)

    # Deliberately biased Top-K draft distribution over tokens [0, 1, 2, 3]
    cids_single = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    q_single = torch.tensor([0.55, 0.25, 0.15, 0.05], dtype=torch.float32)

    num_trials = 6000
    gen = torch.Generator().manual_seed(2026)
    drawn_idx = torch.multinomial(q_single, num_trials, replacement=True, generator=gen)
    draft_toks = cids_single[drawn_idx]

    candidates = torch.zeros((num_trials, 2), dtype=torch.int64)
    candidates[:, 1] = draft_toks
    target_logits = logits_0.unsqueeze(0).expand(num_trials * 2, vocab).contiguous()
    cand_ids = cids_single.view(1, 1, top_k).expand(num_trials, 1, top_k).contiguous()
    q_rows = q_single.view(1, 1, top_k).expand(num_trials, 1, top_k).contiguous()

    preds = sparse_topk_rejection_accept(
        candidates=candidates,
        target_logits=target_logits,
        keep=[2] * num_trials,
        sampling=[params] * num_trials,
        candidate_ids=cand_ids,
        q_rows=q_rows,
        generator=gen,
    )
    # First emitted token for each trial is preds[2*i] (either accepted draft_tok or residual bonus)
    emitted = preds[0::2]
    hist = torch.bincount(emitted, minlength=vocab).float() / num_trials
    tv_distance = 0.5 * (hist - p_exact).abs().sum().item()
    assert tv_distance < 0.025, f"TV distance too large: {tv_distance:.4f}"

    # Verify ragged keep + mixed greedy/sampling works cleanly with greedy_commit
    ragged_keep = [1, 3, 2]
    cands_r = torch.tensor([[5, 0, 1, 2], [5, 0, 1, 2], [5, 1, 2, 3]], dtype=torch.int64)
    logits_r = logits_0.unsqueeze(0).expand(sum(ragged_keep), vocab).contiguous()
    cids_r = cids_single.view(1, 1, top_k).expand(3, 3, top_k).contiguous()
    q_r = q_single.view(1, 1, top_k).expand(3, 3, top_k).contiguous()
    preds_r = sparse_topk_rejection_accept(
        candidates=cands_r,
        target_logits=logits_r,
        keep=ragged_keep,
        sampling=[None, params, (0.0, 0, 1.0, 0.0)],
        candidate_ids=cids_r,
        q_rows=q_r,
        generator=gen,
    )
    assert preds_r.shape == (sum(ragged_keep),)
    # Req 0 (keep=1, greedy): commits 1 token = argmax(logits_0) = 0
    off = 0
    for i, k in enumerate(ragged_keep):
        n_comm, gen_toks = greedy_commit(
            cands_r[i, :k].tolist(), preds_r[off : off + k].tolist()
        )
        assert 1 <= n_comm <= k and len(gen_toks) == n_comm
        off += k
    assert preds_r[0].item() == 0


def test_native_dflash2_worker_propose_verify_cut_and_draft_cut():
    from sglang.srt.speculative.block_cut.frontier import empty_counts
    from sglang.srt.speculative.dflash_worker_v2 import (
        DFlashWorkerV2,
        _SelectorDraftSampler,
    )

    vocab, hidden, rank, top_k, bs, block_size = 64, 16, 8, 8, 4, 9
    gamma = block_size - 1
    sel = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=99)
    weight = torch.randn((vocab, hidden), dtype=torch.float32) * 0.5
    lm_head = SimpleNamespace(weight=weight, org_vocab_size=vocab, shard_indices=None)
    draft_cfg = SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None)
    draft_model = SimpleNamespace(
        candidate_selector=sel, lm_head=lm_head, draft_config=draft_cfg
    )

    # 1. _SelectorDraftSampler with record_confidence=True populates calibrated confidence_out
    sampler = _SelectorDraftSampler(
        draft_model=draft_model,
        block_size=block_size,
        max_bs=bs,
        device=torch.device("cpu"),
        sampling_enabled=True,
        record_confidence=True,
    )
    hs_full = torch.randn((bs * block_size, hidden), dtype=torch.float32)
    input_ids = torch.zeros((bs * block_size,), dtype=torch.int64)
    sampler(hs_full, input_ids)
    assert sampler.confidence_out is not None
    assert bool(torch.all((sampler.confidence_out >= 0.0) & (sampler.confidence_out <= 1.0)))

    # 2. _propose_selector_block with verify-cut + draft-cut enabled
    worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
    worker.draft_model = draft_model
    worker.selector = sel
    worker.block_size = block_size
    worker._selector_sampling_enabled = True
    worker._selector_sample = None
    worker._selector_proposer = None
    worker._selector_draft_cut_enabled = True
    worker._selector_probe_counts = empty_counts()
    worker._selector_probe_history = {i: 3 for i in range(bs)}
    worker._selector_last_projected_lens = None
    worker._selector_last_staged_budget = None
    worker._dcut_last_confidence = None
    worker.model_runner = None
    # bs=4, gamma=8 -> 32 total rows. Use block_size=17 (gamma=16, 64 rows) to test bounded pilot=32!
    block_size_dc = 17
    worker.block_size = block_size_dc
    worker._dcut_planner = SimpleNamespace(prepare_draft_cut_budget=lambda b, mr: 20)
    hs_dc = torch.randn((bs * block_size_dc, hidden), dtype=torch.float32)
    out = DFlashWorkerV2._propose_selector_block(
        worker,
        draft_logits_output=SimpleNamespace(hidden_states=hs_dc),
        bs=bs,
        lm_head=lm_head,
        anchor_token_ids=torch.zeros((bs,), dtype=torch.int64),
        sampling_info=None,
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
    )
    assert out.shape == (bs, block_size_dc - 1)
    assert worker._dcut_last_confidence.shape == (bs, block_size_dc - 1)
    assert worker._selector_last_projected_lens is not None
    assert worker._selector_probe_counts["active_steps"] == 1
    assert worker._selector_probe_counts["evaluated_rows"] < bs * (block_size_dc - 1)
