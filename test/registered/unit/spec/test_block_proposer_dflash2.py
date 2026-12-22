"""Unit tests for Phase 1-2 block_cut, block_proposer, DFlash2 selector, and sparse rejection sampling."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.speculative.block_cut import (
    best_period_budget,
    chain_keep,
    rank_chain,
    ranked_gains,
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

    # Fixed-capacity Joint Budget Allocator repair budget + priors
    priors = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8], dtype=torch.float32)
    proposal = proposer.propose_bounded(
        hs,
        anchor_token_ids=anchors,
        limits=limits,
        history=history,
        priors=priors,
        budget=24,
        pilot=32,
        repair=16,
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
        draft_cut_budget=[32, 16], draft_cut_k=24,
        probe_limits=[depth] * bs, probe_history=history.tolist(),
        probe_priors=priors.tolist(),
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



def test_pre_sample_confidence_eliminates_post_sample_verify_cut_bias():
    """Verify confidence is independent of sampling uniforms and Verify-Cut at T>0 stays lossless."""
    vocab, hidden, rank, top_k, bs, depth = 32, 16, 8, 6, 4, 5
    sel = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=21)
    weight = torch.randn((vocab, hidden), dtype=torch.float32) * 0.6
    hs = torch.randn((bs, depth, hidden), dtype=torch.float32)
    anchors = torch.randint(0, vocab, (bs,), dtype=torch.int64)

    cand_flat, unary_flat, lse_flat = compute_topk_and_lse(
        hs.reshape(bs * depth, hidden), weight, top_k
    )
    cand_ids = cand_flat.view(bs, depth, top_k)
    unary_logits = unary_flat.view(bs, depth, top_k)
    lse_all = lse_flat.view(bs, depth)

    temps = torch.full((bs,), 0.7, dtype=torch.float32)
    greedy_mask = torch.zeros((bs,), dtype=torch.bool)

    # 1. Exact uniform-invariance: extreme mode draws vs extreme tail draws give IDENTICAL confidence.
    u_mode = torch.full((bs, depth), 0.001, dtype=torch.float32)
    u_tail = torch.full((bs, depth), 0.999, dtype=torch.float32)
    tok_m, conf_m, _ = ragged_prefix_selector_walk(
        sel, hidden_states=hs, candidate_ids=cand_ids, unary_logits=unary_logits,
        lse_all=lse_all, anchor_token_ids=anchors, temperatures=temps,
        greedy_mask=greedy_mask, uniforms=u_mode,
    )
    tok_t, conf_t, _ = ragged_prefix_selector_walk(
        sel, hidden_states=hs, candidate_ids=cand_ids, unary_logits=unary_logits,
        lse_all=lse_all, anchor_token_ids=anchors, temperatures=temps,
        greedy_mask=greedy_mask, uniforms=u_tail,
    )
    assert not torch.equal(tok_m, tok_t)
    assert torch.equal(conf_m, conf_t)

    # 2. Monte-Carlo proof on a 2-request batch where req 0 has p == q == (0.85, 0.15, ...)
    # and active Verify-Cut budget only keeps 1 of the 2 draft tokens per step:
    # Old post-sample confidence selectively pruned the 0.15 tail draw (inflating token 0 to ~0.977),
    # whereas pre-sample confidence preserves exact target p(0) == 0.85!
    sel_zero = CandidateSelector(hidden_size=4, vocab_size=8, state_rank=2, top_k=4)
    # Zero codebooks -> scores == unary_logits
    logits_req0 = torch.tensor([1.7346, 0.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0])  # softmax = (0.85, 0.15)
    logits_req1 = torch.tensor([0.6, 0.4, 0.1, -0.2, -1.0, -2.0, -3.0, -4.0])
    params = (1.0, 0, 1.0, 0.0)
    p0_exact = _target_probs_row(logits_req0, params)

    n_mc = 8000
    cids_pair = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.int64).expand(2 * n_mc, 1, 4).clone()
    # Interleave req0 (even) and req1 (odd)
    unary_pair = torch.empty((2 * n_mc, 1, 4), dtype=torch.float32)
    unary_pair[0::2, 0] = logits_req0[:4]
    unary_pair[1::2, 0] = logits_req1[:4]
    lse_pair = torch.empty((2 * n_mc, 1), dtype=torch.float32)
    lse_pair[0::2, 0] = torch.logsumexp(logits_req0, dim=-1)
    lse_pair[1::2, 0] = torch.logsumexp(logits_req1, dim=-1)

    gen = torch.Generator().manual_seed(20261216)
    u_mc = torch.rand((2 * n_mc, 1), generator=gen)
    tok_mc, conf_mc, q_mc = ragged_prefix_selector_walk(
        sel_zero,
        hidden_states=torch.zeros((2 * n_mc, 1, 4)),
        candidate_ids=cids_pair,
        unary_logits=unary_pair,
        lse_all=lse_pair,
        anchor_token_ids=torch.zeros((2 * n_mc,), dtype=torch.int64),
        temperatures=torch.ones((2 * n_mc,)),
        greedy_mask=torch.zeros((2 * n_mc,), dtype=torch.bool),
        uniforms=u_mc,
    )
    # Apply Verify-Cut threshold at 0.50 (prunes req1 whose expected conf < 0.50, keeps req0 regardless of draw!)
    # Even if we randomly prune half of req0 trials using a pre-sample threshold, req0 stays exact p0_exact!
    keep_mc = [2 if float(conf_mc[i, 0]) >= 0.50 else 1 for i in range(2 * n_mc)]
    cands_mc = torch.cat([torch.zeros((2 * n_mc, 1), dtype=torch.int64), tok_mc], dim=1)
    t_logits_list = []
    for i, k in enumerate(keep_mc):
        base_l = logits_req0 if (i % 2 == 0) else logits_req1
        t_logits_list.append(base_l.unsqueeze(0).expand(k, -1))
    t_logits_mc = torch.cat(t_logits_list, dim=0)

    preds_mc = sparse_topk_rejection_accept(
        candidates=cands_mc,
        target_logits=t_logits_mc,
        keep=keep_mc,
        sampling=[params] * (2 * n_mc),
        candidate_ids=cids_pair,
        q_rows=q_mc,
        generator=gen,
    )
    # Collect emitted token 0 for both req0 (kept) and req1 (pruned to bonus!)
    off = 0
    out_req0, out_req1 = [], []
    for i, k in enumerate(keep_mc):
        _, gen_toks = greedy_commit(cands_mc[i, :k].tolist(), preds_mc[off : off + k].tolist())
        if i % 2 == 0:
            out_req0.append(gen_toks[0])
        else:
            out_req1.append(gen_toks[0])
        off += k
    hist0 = torch.bincount(torch.tensor(out_req0), minlength=8).float() / n_mc
    hist1 = torch.bincount(torch.tensor(out_req1), minlength=8).float() / n_mc
    p1_exact = _target_probs_row(logits_req1, params)
    assert 0.5 * (hist0 - p0_exact).abs().sum().item() < 0.02
    assert 0.5 * (hist1 - p1_exact).abs().sum().item() < 0.02


def test_target_probs_filter_semantics_joint_and_min_p():
    from sglang.srt.speculative.psd_tbo.target_executor import _build_sampled_target_probs_cuda

    logits = torch.tensor([2.2, 1.9, 1.5, 0.8, 0.2, -0.5, -1.2, -2.5], dtype=torch.float32)
    # Joint top_k=3 + top_p=0.75: raw probs has sum(top-3) < 1, joint keeps intersection on raw probs
    p_joint = _target_probs_row(logits, (1.0, 3, 0.75, 0.0))
    assert p_joint.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert (p_joint > 0).sum().item() <= 3

    # min_p order: top_k_renorm -> top_p_renorm -> min_p -> renorm
    p_minp = _target_probs_row(logits, (0.8, 4, 0.9, 0.15))
    assert p_minp.sum().item() == pytest.approx(1.0, abs=1e-6)

    if torch.cuda.is_available():
        logits_cuda = torch.stack([logits, logits * 0.7, logits * 1.3]).cuda()
        items = [
            (0, 1, 1.0, 0, 1.0, 0.0),
            (1, 1, 1.0, 3, 0.75, 0.0),
            (2, 1, 0.8, 4, 0.9, 0.15),
        ]
        probs_cuda = _build_sampled_target_probs_cuda(logits_cuda, items).cpu()
        assert torch.allclose(probs_cuda[0], _target_probs_row(logits, (1.0, 0, 1.0, 0.0)), atol=1e-5)
        assert torch.allclose(probs_cuda[1], _target_probs_row(logits * 0.7, (1.0, 3, 0.75, 0.0)), atol=1e-5)
        assert torch.allclose(probs_cuda[2], _target_probs_row(logits * 1.3, (0.8, 4, 0.9, 0.15)), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton test")
def test_cuda_triton_selector_walk_cuda_graph_and_sparse_rejection():
    torch.manual_seed(77)
    vocab, hidden, rank, top_k, bs, depth = 256, 32, 16, 16, 8, 7
    sel_cpu = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=77)
    sel_gpu = _make_selector(vocab=vocab, hidden=hidden, rank=rank, top_k=top_k, seed=77).cuda()

    weight_cpu = torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.4
    weight_gpu = weight_cpu.cuda()
    hs_cpu = torch.randn((bs, depth, hidden), dtype=torch.bfloat16)
    hs_gpu = hs_cpu.cuda()
    anchors_cpu = torch.randint(0, vocab, (bs,), dtype=torch.int64)
    anchors_gpu = anchors_cpu.cuda()

    # 1. compute_topk_and_lse (FlashInfer BF16 TopK + online_lse_triton with softcap) matches CPU FP32
    c_cpu, u_cpu, lse_cpu = compute_topk_and_lse(
        hs_cpu.reshape(-1, hidden), weight_cpu, top_k,
        output_multiplier=0.85, final_logit_softcapping=30.0,
    )
    c_gpu, u_gpu, lse_gpu = compute_topk_and_lse(
        hs_gpu.reshape(-1, hidden), weight_gpu, top_k,
        output_multiplier=0.85, final_logit_softcapping=30.0,
    )
    from sglang.kernels.ops.speculative.dflash import online_lse_triton
    raw_logits_bf16 = (hs_gpu.reshape(-1, hidden) @ weight_gpu.T).contiguous()
    ref_lse = torch.logsumexp(torch.tanh((raw_logits_bf16.float() * 0.85) / 30.0) * 30.0, dim=-1)
    assert torch.allclose(online_lse_triton(raw_logits_bf16, output_multiplier=0.85, final_logit_softcapping=30.0), ref_lse, atol=1e-4)
    ref_u, _ = torch.topk(torch.tanh((raw_logits_bf16.float() * 0.85) / 30.0) * 30.0, top_k, dim=-1)
    assert torch.allclose(u_gpu, ref_u, atol=1e-5)
    assert torch.allclose(lse_gpu.cpu(), lse_cpu, atol=4e-2)
    assert torch.allclose(u_gpu.cpu(), u_cpu, atol=4e-2)

    # Use identical candidate_ids/unary/lse to verify exact CPU vs Triton walk + Stage-2 resume parity
    cids3_cpu = c_cpu.view(bs, depth, top_k)
    u3_cpu = u_cpu.view(bs, depth, top_k)
    lse2_cpu = lse_cpu.view(bs, depth)
    cids3_gpu, u3_gpu, lse2_gpu = cids3_cpu.cuda(), u3_cpu.cuda(), lse2_cpu.cuda()

    temps_cpu = torch.tensor([1.0, 0.6, 0.9, 1.1, 0.7, 1.0, 0.5, 1.3], dtype=torch.float32)
    gmask_cpu = torch.tensor([True, False, False, True, False, True, False, False])
    unif_cpu = torch.rand((bs, depth), dtype=torch.float32)
    s1_lens_cpu = torch.tensor([2, 3, 1, 4, 0, 5, 2, 3], dtype=torch.int64)
    mask1_cpu = torch.arange(depth)[None, :] < s1_lens_cpu[:, None]

    tok_c, conf_c, q_c = ragged_prefix_selector_walk(
        sel_cpu, hidden_states=hs_cpu.float(), candidate_ids=cids3_cpu,
        unary_logits=u3_cpu, lse_all=lse2_cpu, anchor_token_ids=anchors_cpu,
        temperatures=temps_cpu, greedy_mask=gmask_cpu, uniforms=unif_cpu,
    )
    tok_g, conf_g, q_g = ragged_prefix_selector_walk(
        sel_gpu, hidden_states=hs_gpu.float(), candidate_ids=cids3_gpu,
        unary_logits=u3_gpu, lse_all=lse2_gpu, anchor_token_ids=anchors_gpu,
        temperatures=temps_cpu.cuda(), greedy_mask=gmask_cpu.cuda(), uniforms=unif_cpu.cuda(),
    )
    assert torch.equal(tok_g.cpu(), tok_c)
    assert torch.allclose(conf_g.cpu(), conf_c, atol=1e-5)
    assert torch.allclose(q_g.cpu(), q_c, atol=1e-5)

    # Stage-1 + Stage-2 resume on Triton GPU matches dense walk identically
    tok1_g, conf1_g, q1_g = ragged_prefix_selector_walk(
        sel_gpu, hidden_states=hs_gpu.float(), candidate_ids=cids3_gpu,
        unary_logits=u3_gpu, lse_all=lse2_gpu, anchor_token_ids=anchors_gpu,
        valid_mask=mask1_cpu.cuda(), temperatures=temps_cpu.cuda(),
        greedy_mask=gmask_cpu.cuda(), uniforms=unif_cpu.cuda(),
    )
    tok2_g, conf2_g, q2_g = ragged_prefix_selector_walk(
        sel_gpu, hidden_states=hs_gpu.float(), candidate_ids=cids3_gpu,
        unary_logits=u3_gpu, lse_all=lse2_gpu, anchor_token_ids=anchors_gpu,
        valid_mask=torch.ones_like(mask1_cpu).cuda(), temperatures=temps_cpu.cuda(),
        greedy_mask=gmask_cpu.cuda(), uniforms=unif_cpu.cuda(),
        start_tokens=tok1_g, start_pos=s1_lens_cpu.cuda(),
    )
    m1_g = mask1_cpu.cuda()
    assert torch.equal(torch.where(m1_g, tok1_g, tok2_g), tok_g)
    assert torch.allclose(torch.where(m1_g, conf1_g, conf2_g), conf_g, atol=1e-5)
    assert torch.allclose(torch.where(m1_g.unsqueeze(-1), q1_g, q2_g), q_g, atol=1e-5)

    # 2. CUDA Graph capture safety check (zero host-device syncs inside walk!)
    temps_gpu, gmask_gpu, unif_gpu, hs_f_gpu = temps_cpu.cuda(), gmask_cpu.cuda(), unif_cpu.cuda(), hs_gpu.float()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ragged_prefix_selector_walk(
            sel_gpu, hidden_states=hs_f_gpu, candidate_ids=cids3_gpu,
            unary_logits=u3_gpu, lse_all=lse2_gpu, anchor_token_ids=anchors_gpu,
            temperatures=temps_gpu, greedy_mask=gmask_gpu, uniforms=unif_gpu,
        )
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        gt, gc, gq = ragged_prefix_selector_walk(
            sel_gpu, hidden_states=hs_f_gpu, candidate_ids=cids3_gpu,
            unary_logits=u3_gpu, lse_all=lse2_gpu, anchor_token_ids=anchors_gpu,
            temperatures=temps_gpu, greedy_mask=gmask_gpu, uniforms=unif_gpu,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(gt, tok_g) and torch.allclose(gc, conf_g, atol=1e-5)

    # 3. CUDA Triton ragged_sparse_topk_rejection_triton exact target marginal distribution test
    v_small, k_small = 32, 6
    logits_0 = torch.linspace(2.0, -2.5, v_small, device="cuda", dtype=torch.float32)
    params = (0.85, 12, 0.92, 0.0)
    p_exact = _target_probs_row(logits_0.cpu(), params)
    cids_s = torch.tensor([0, 1, 2, 3, 4, 5], device="cuda", dtype=torch.int64)
    q_s = torch.tensor([0.50, 0.20, 0.12, 0.08, 0.06, 0.04], device="cuda", dtype=torch.float32)

    n_trials = 8000
    gen_cuda = torch.Generator(device="cuda").manual_seed(9876)
    drawn = torch.multinomial(q_s, n_trials, replacement=True, generator=gen_cuda)
    cands_cuda = torch.zeros((n_trials, 2), device="cuda", dtype=torch.int64)
    cands_cuda[:, 1] = cids_s[drawn]
    preds_cuda = sparse_topk_rejection_accept(
        candidates=cands_cuda,
        target_logits=logits_0.unsqueeze(0).expand(n_trials * 2, v_small).contiguous(),
        keep=[2] * n_trials,
        sampling=[params] * n_trials,
        candidate_ids=cids_s.view(1, 1, k_small).expand(n_trials, 1, k_small).contiguous(),
        q_rows=q_s.view(1, 1, k_small).expand(n_trials, 1, k_small).contiguous(),
        generator=gen_cuda,
    )
    hist_cuda = torch.bincount(preds_cuda[0::2].cpu(), minlength=v_small).float() / n_trials
    tv_cuda = 0.5 * (hist_cuda - p_exact).abs().sum().item()
    assert tv_cuda < 0.025, f"CUDA Triton sparse rejection TVD too large: {tv_cuda:.4f}"
