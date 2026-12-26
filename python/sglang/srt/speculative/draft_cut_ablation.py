"""Native Serial Online Two-Stage Draft-Cut (V2-Online default) + ablation switches.

Default behavior when `--speculative-dflash-draft-cut on` is passed (env unset):
  - mode = "v2_online"
  - p_mode = "len" (recent t=4 step average accepted draft length)
  - pack_free_slots = True (fill paid-for spare slots in cap_P at 0 ms extra cost)
  - dense_guard = True (fallback to dense if 2-stage cannot beat dense head_ms)
  - impute = "mean" (Stage-1 mean confidence tail imputation)

Optional env overrides for ablations:
  - SGLANG_DRAFT_CUT_ABLATION=v2_online|dense|onestage|v1_intuitive|probe
  - SGLANG_DRAFT_CUT_HIST_T=4
  - SGLANG_DRAFT_CUT_P_MODE=len|prob
  - SGLANG_DRAFT_CUT_IMPUTE=mean|boundary
  - SGLANG_DRAFT_CUT_PACK_FREE=1|0
  - SGLANG_DRAFT_CUT_DENSE_GUARD=1|0
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import Optional

import torch

from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
    compute_sort_survival,
    schedule_verify_lens_topk_from_survival,
)
from sglang.srt.speculative.block_cut.online_rk import (
    compute_stage1_plan_from_avg_len,
    extract_repair_plateaus,
    select_online_rk_exact,
)
from sglang.srt.speculative.dflash_draft_probe import empty_counts
from sglang.srt.speculative.dflash_probe_graph import NativeSerialCostAdapter
from sglang.srt.speculative.dspark_components.dspark_planner import (
    ragged_capture_num_tokens,
)

logger = logging.getLogger(__name__)

VALID_MODES = ("v2_online", "dense", "onestage", "v1_intuitive", "probe", "off")


@dataclass(frozen=True)
class AblationConfig:
    mode: str = "v2_online"
    hist_t: int = 4
    p_mode: str = "len"
    impute: str = "mean"
    pack_free_slots: bool = True
    dense_guard: bool = True
    plateau_tol: float = 0.05

    @classmethod
    def from_env(cls) -> "AblationConfig":
        raw_mode = os.environ.get("SGLANG_DRAFT_CUT_ABLATION", "v2_online").strip().lower()
        if raw_mode not in VALID_MODES:
            raise ValueError(f"Unknown SGLANG_DRAFT_CUT_ABLATION={raw_mode!r}; expected {VALID_MODES}")
        hist_t = max(1, int(os.environ.get("SGLANG_DRAFT_CUT_HIST_T", "4")))
        p_mode = os.environ.get("SGLANG_DRAFT_CUT_P_MODE", "len").strip().lower()
        if p_mode not in ("prob", "len"):
            raise ValueError(f"Unknown SGLANG_DRAFT_CUT_P_MODE={p_mode!r}")
        impute = os.environ.get("SGLANG_DRAFT_CUT_IMPUTE", "mean").strip().lower()
        if impute not in ("mean", "boundary"):
            raise ValueError(f"Unknown SGLANG_DRAFT_CUT_IMPUTE={impute!r}")
        pack_free = os.environ.get("SGLANG_DRAFT_CUT_PACK_FREE", "1").strip() not in ("0", "false", "False")
        dense_guard = os.environ.get("SGLANG_DRAFT_CUT_DENSE_GUARD", "1").strip() not in ("0", "false", "False")
        plateau_tol = float(os.environ.get("SGLANG_DRAFT_CUT_PLATEAU_TOL", "0.05"))
        return cls(
            mode=raw_mode,
            hist_t=hist_t,
            p_mode=p_mode,
            impute=impute,
            pack_free_slots=pack_free,
            dense_guard=dense_guard,
            plateau_tol=plateau_tol,
        )

    @property
    def enabled(self) -> bool:
        return self.mode not in ("off", "probe")


def _empty_ablation_stats() -> dict:
    return dict(
        steps=0,
        total_bs=0,
        available_rows=0,
        stage1_raw_rows=0,
        stage1_rows=0,
        stage1_cap_rows=0,
        stage2_rows=0,
        stage2_cap_rows=0,
        stage2_skip_steps=0,
        dense_fallback_steps=0,
        repair_hit_rows=0,
        final_verified_draft_rows=0,
        est_head_ms_sum=0.0,
        dense_head_ms_sum=0.0,
    )


class DraftCutAblationController:
    """Manages recent-t history, V2-Online (and ablation modes), and zero-sync stats."""

    def __init__(self, cfg: AblationConfig, depth: int):
        self.cfg = cfg
        self.depth = int(depth)
        self.hist_k: Optional[torch.Tensor] = None
        self.hist_a: Optional[torch.Tensor] = None
        self.hist_ptr: Optional[torch.Tensor] = None
        self.hist_cnt: Optional[torch.Tensor] = None
        self.slot_rid: dict[int, str] = {}
        self.last_tau: float = 0.25
        self._last_repair_mask: Optional[torch.Tensor] = None
        self._gpu_repair_hits: Optional[torch.Tensor] = None
        self._gpu_verified_rows: Optional[torch.Tensor] = None
        self._logged_plateaus = False
        self.stats = _empty_ablation_stats()

    def reset_stats(self) -> None:
        self.stats = _empty_ablation_stats()
        if self._gpu_repair_hits is not None:
            self._gpu_repair_hits.zero_()
        if self._gpu_verified_rows is not None:
            self._gpu_verified_rows.zero_()

    def dump_stats(self) -> dict:
        s = dict(self.stats)
        if self._gpu_repair_hits is not None:
            s["repair_hit_rows"] = int(self._gpu_repair_hits.item())
        if self._gpu_verified_rows is not None:
            s["final_verified_draft_rows"] = int(self._gpu_verified_rows.item())
        steps = max(1, s["steps"])
        total_bs = max(1, s["total_bs"])
        s["mode"] = self.cfg.mode
        s["hist_t"] = self.cfg.hist_t
        s["p_mode"] = self.cfg.p_mode
        s["impute"] = self.cfg.impute
        s["pack_free_slots"] = self.cfg.pack_free_slots
        s["dense_guard"] = self.cfg.dense_guard
        s["avg_p_raw_per_req"] = s["stage1_raw_rows"] / total_bs
        s["avg_p_per_req"] = s["stage1_rows"] / total_bs
        s["avg_r_per_req"] = s["stage2_rows"] / total_bs
        s["avg_v_per_req"] = s["final_verified_draft_rows"] / total_bs
        s["stage2_skip_rate"] = s["stage2_skip_steps"] / steps
        s["dense_fallback_rate"] = s["dense_fallback_steps"] / steps
        s["repair_hit_rate"] = (
            s["repair_hit_rows"] / s["stage2_rows"] if s["stage2_rows"] > 0 else 0.0
        )
        s["avg_est_head_ms"] = s["est_head_ms_sum"] / steps
        s["avg_dense_head_ms"] = s["dense_head_ms_sum"] / steps
        return s

    def prepare_slots(self, pool_size: int, slots: list[int], rids: list[str], device: torch.device) -> None:
        if self.hist_k is None:
            t = self.cfg.hist_t
            self.hist_k = torch.zeros((pool_size, t), dtype=torch.float32, device=device)
            self.hist_a = torch.zeros((pool_size, t), dtype=torch.float32, device=device)
            self.hist_ptr = torch.zeros(pool_size, dtype=torch.long, device=device)
            self.hist_cnt = torch.zeros(pool_size, dtype=torch.long, device=device)
            self._gpu_repair_hits = torch.zeros((), dtype=torch.long, device=device)
            self._gpu_verified_rows = torch.zeros((), dtype=torch.long, device=device)
        reset = []
        for slot, rid in zip(slots, rids):
            if self.slot_rid.get(slot) != rid:
                self.slot_rid[slot] = rid
                reset.append(slot)
        if reset:
            reset_t = torch.tensor(reset, dtype=torch.long, device=device)
            self.hist_k.index_fill_(0, reset_t, 0.0)
            self.hist_a.index_fill_(0, reset_t, 0.0)
            self.hist_ptr.index_fill_(0, reset_t, 0)
            self.hist_cnt.index_fill_(0, reset_t, 0)

    def _replay_mask(self, graphs, row_indices: torch.Tensor, cap: int) -> None:
        m = int(row_indices.numel())
        if m > 0:
            graphs.rows[:m].copy_(row_indices)
        if m < cap:
            graphs.rows[m:cap].fill_(graphs.n)
        graphs.heads[cap].replay()

    def _compute_stage1_plan(
        self,
        *,
        idx_slots: torch.Tensor,
        bs: int,
        depth: int,
        graphs,
        dense_cap: int,
        dense_head_ms: float,
        device: torch.device,
    ) -> tuple[int, Optional[torch.Tensor], int, int]:
        k_win = self.hist_k.index_select(0, idx_slots)
        a_win = self.hist_a.index_select(0, idx_slots)
        cnt = self.hist_cnt.index_select(0, idx_slots)
        has_hist = cnt > 0
        if not bool(has_hist.any().item()):
            return 0, None, bs * depth, bs * depth

        limits = torch.full((bs,), depth, dtype=torch.long, device=device)

        if self.cfg.p_mode == "len":
            avg_a = a_win.sum(dim=1) / cnt.clamp_min(1).float()
            avg_a = torch.where(has_hist, avg_a, torch.full_like(avg_a, -1.0))
            return compute_stage1_plan_from_avg_len(
                avg_a,
                limits,
                graphs.capacities,
                graphs.head_ms,
                depth=depth,
                dense_cap=dense_cap,
                dense_head_ms=dense_head_ms,
                pack_free_slots=self.cfg.pack_free_slots,
                dense_guard=self.cfg.dense_guard,
            )

        # Optional ablation mode "prob" (recent-t smoothed acceptance prob + last_tau).
        sum_k = k_win.sum(dim=1)
        sum_a = a_win.sum(dim=1)
        p_bar = ((sum_a + 1.0) / (sum_k + 2.0)).clamp(1e-4, 0.999)
        mean_p = p_bar[has_hist].mean().clamp(1e-4, 0.999)
        p_bar = torch.where(has_hist, p_bar, mean_p)
        tau = max(0.02, min(0.95, float(self.last_tau)))
        p_len = torch.floor(math.log(tau) / torch.log(p_bar)).long().clamp(1, depth)
        depths = torch.arange(depth, device=device)
        stage1_mask = depths[None, :] < p_len[:, None]
        p_raw = int(stage1_mask.sum().item())
        n = bs * depth
        if p_raw >= n:
            return 0, None, n, n
        cap_p = graphs._capacity(p_raw)
        if cap_p >= dense_cap:
            return 0, None, n, n
        return int(cap_p), stage1_mask, p_raw, p_raw

    def run_probe(
        self,
        *,
        hidden: torch.Tensor,
        graphs,
        dcut_planner,
        model_runner,
        idx_slots: torch.Tensor,
        tp_rank: int,
        tp_size: int,
    ):
        bs, depth, width = hidden.shape
        device = hidden.device
        n = bs * depth
        dense_cap = graphs._capacity(n)
        dense_head_ms = float(graphs.head_ms.get(dense_cap, 0.0))

        if not self._logged_plateaus and tp_rank == 0 and graphs.head_ms:
            self._logged_plateaus = True
            plats = extract_repair_plateaus(
                graphs.head_ms, graphs.capacities, max(graphs.capacities),
                rel_tol=self.cfg.plateau_tol, max_points=10,
            )
            logger.info(
                "OnlineDraftCut mode=%s hist_t=%d p_mode=%s impute=%s pack_free=%s dense_guard=%s plateaus=%s",
                self.cfg.mode,
                self.cfg.hist_t,
                self.cfg.p_mode,
                self.cfg.impute,
                self.cfg.pack_free_slots,
                self.cfg.dense_guard,
                [(c, round(ms, 3)) for _, c, ms in plats if c > 0],
            )

        graphs.hidden[:n].view(bs, depth, width).copy_(hidden)
        graphs.ids[:n].zero_()
        graphs.q[:n].fill_(-1.0)

        counts = empty_counts()
        counts.update(steps=1, available_rows=n, dense_reference_rows=dense_cap)
        self._last_repair_mask = None

        if self.cfg.mode == "dense":
            self._replay_mask(graphs, graphs.row_ids[:n], dense_cap)
            counts.update(evaluated_rows=n, projected_rows=dense_cap)
            self._record_step(
                bs=bs, n=n, s1_raw=n, s1_rows=n, s1_cap=dense_cap, s2_rows=0, s2_cap=0,
                dense_fb=True, est_ms=dense_head_ms, dense_ms=dense_head_ms,
            )
            return (
                graphs.ids[:n].view(bs, depth).clone(),
                graphs.q[:n].view(bs, depth).clone(),
                counts,
                0.0,
            )

        # Stage 1 plan
        cap_p, stage1_mask, p_raw, p_eval = self._compute_stage1_plan(
            idx_slots=idx_slots,
            bs=bs,
            depth=depth,
            graphs=graphs,
            dense_cap=dense_cap,
            dense_head_ms=dense_head_ms,
            device=device,
        )
        if tp_size > 1:
            cap_p, p_eval, _ = graphs.broadcast_budget_plan(cap_p, p_eval, 0)

        if cap_p <= 0 or stage1_mask is None or p_eval >= n:
            self._replay_mask(graphs, graphs.row_ids[:n], dense_cap)
            counts.update(evaluated_rows=n, projected_rows=dense_cap)
            self._record_step(
                bs=bs, n=n, s1_raw=n, s1_rows=n, s1_cap=dense_cap, s2_rows=0, s2_cap=0,
                dense_fb=True, est_ms=dense_head_ms, dense_ms=dense_head_ms,
            )
            return (
                graphs.ids[:n].view(bs, depth).clone(),
                graphs.q[:n].view(bs, depth).clone(),
                counts,
                0.0,
            )

        s1_idx = torch.nonzero(stage1_mask.reshape(-1), as_tuple=False).squeeze(1)
        self._replay_mask(graphs, s1_idx, cap_p)
        head_p_ms = float(graphs.head_ms.get(cap_p, 0.0))

        if self.cfg.mode == "onestage":
            counts.update(
                active_steps=1, evaluated_rows=p_eval, projected_rows=cap_p, repair_rows=0
            )
            self._record_step(
                bs=bs, n=n, s1_raw=p_raw, s1_rows=p_eval, s1_cap=cap_p, s2_rows=0, s2_cap=0,
                dense_fb=False, est_ms=head_p_ms, dense_ms=dense_head_ms,
            )
            return (
                graphs.ids[:n].view(bs, depth).clone(),
                graphs.q[:n].view(bs, depth).clone(),
                counts,
                head_p_ms - dense_head_ms,
            )

        # Tail confidence imputation for Stage 2
        observed = graphs.q[:n].view(bs, depth)
        s1_lens = stage1_mask.sum(dim=1)
        if self.cfg.impute == "boundary":
            fill_c = observed.gather(1, (s1_lens - 1).clamp_min(0)[:, None]).squeeze(1).clamp(0.0, 1.0)
        else:
            s1_sum = (observed.clamp_min(0.0) * stage1_mask.float()).sum(dim=1)
            fill_c = (s1_sum / s1_lens.float().clamp_min(1.0)).clamp(0.0, 1.0)
        est_conf = torch.where(
            stage1_mask, observed.clamp(0.0, 1.0), fill_c[:, None].expand(bs, depth)
        )

        repair_mask: Optional[torch.Tensor] = None
        r_exec = 0
        cap_r = 0
        depths = torch.arange(depth, device=device)

        if self.cfg.mode == "v1_intuitive":
            grid = ragged_capture_num_tokens(model_runner=model_runner)
            k_star, est_surv = dcut_planner._select_budget_exact_device(
                est_conf, bs=bs, draft_bs=bs, grid=grid, projected_lens=None, head_delta_ms=0.0,
            )
            q_lens = (
                schedule_verify_lens_topk_from_survival(
                    survival_probs=est_surv, budget=k_star, cfg=dcut_planner.cfg
                )
                - 1
            )
            rmask = (depths[None, :] >= s1_lens[:, None]) & (depths[None, :] < q_lens[:, None])
            r_raw = int(rmask.sum().item())
            cap_r = graphs._capacity(r_raw) if r_raw > 0 else 0
            if tp_size > 1:
                cap_r, r_raw, _ = graphs.broadcast_budget_plan(cap_r, r_raw, 0)
            if cap_r > 0 and r_raw > 0:
                r_idx = torch.nonzero(rmask.reshape(-1), as_tuple=False).squeeze(1)[:cap_r]
                self._replay_mask(graphs, r_idx, cap_r)
                r_exec = int(r_idx.numel())
                repair_mask = rmask

        elif self.cfg.mode == "v2_online":
            est_surv = compute_sort_survival(est_conf)
            a_vals = est_surv[stage1_mask].sort(descending=True).values
            b_scores = est_surv.masked_fill(stage1_mask, -1.0)
            b_vals, b_order = b_scores.T.contiguous().flatten().sort(descending=True, stable=True)
            u_cnt = n - p_eval

            best_eff_r, best_cap_r = 0, 0
            if tp_rank == 0 and u_cnt > 0:
                r_candidates = extract_repair_plateaus(
                    graphs.head_ms, graphs.capacities, u_cnt,
                    rel_tol=self.cfg.plateau_tol, max_points=8,
                )
                adapter = NativeSerialCostAdapter(dcut_planner, graphs.head_ms, model_runner, depth)
                verify_grid = adapter.verify_grid_costs(bs, 0.0, n, paired=False)
                best_eff_r, best_cap_r, _ = select_online_rk_exact(
                    a_vals=a_vals,
                    b_vals=b_vals,
                    bs=bs,
                    p_eval=p_eval,
                    u_cnt=u_cnt,
                    r_candidates=r_candidates,
                    verify_grid=verify_grid,
                    head_p_ms=head_p_ms,
                    paired=False,
                    draft_base_ms=0.0,
                )
            if tp_size > 1:
                best_cap_r, best_eff_r, _ = graphs.broadcast_budget_plan(best_cap_r, best_eff_r, 0)
            cap_r = best_cap_r
            if cap_r > 0 and best_eff_r > 0:
                chosen_dm = b_order[:best_eff_r]
                row_major = chosen_dm.remainder(bs) * depth + chosen_dm.div(bs, rounding_mode="floor")
                self._replay_mask(graphs, row_major, cap_r)
                r_exec = int(best_eff_r)
                repair_mask = torch.zeros((bs, depth), dtype=torch.bool, device=device)
                repair_mask.reshape(-1).index_fill_(0, row_major, True)

        head_r_ms = float(graphs.head_ms.get(cap_r, 0.0)) if cap_r > 0 else 0.0
        est_ms = head_p_ms + head_r_ms
        counts.update(
            active_steps=1,
            evaluated_rows=p_eval + r_exec,
            projected_rows=cap_p + cap_r,
            repair_rows=r_exec,
        )
        self._last_repair_mask = repair_mask
        self._record_step(
            bs=bs, n=n, s1_raw=p_raw, s1_rows=p_eval, s1_cap=cap_p, s2_rows=r_exec, s2_cap=cap_r,
            dense_fb=False, est_ms=est_ms, dense_ms=dense_head_ms,
        )
        return (
            graphs.ids[:n].view(bs, depth).clone(),
            graphs.q[:n].view(bs, depth).clone(),
            counts,
            est_ms - dense_head_ms,
        )

    def _record_step(
        self, *, bs: int, n: int, s1_raw: int, s1_rows: int, s1_cap: int, s2_rows: int, s2_cap: int,
        dense_fb: bool, est_ms: float, dense_ms: float,
    ) -> None:
        self.stats["steps"] += 1
        self.stats["total_bs"] += bs
        self.stats["available_rows"] += n
        self.stats["stage1_raw_rows"] += s1_raw
        self.stats["stage1_rows"] += s1_rows
        self.stats["stage1_cap_rows"] += s1_cap
        self.stats["stage2_rows"] += s2_rows
        self.stats["stage2_cap_rows"] += s2_cap
        if s2_cap == 0:
            self.stats["stage2_skip_steps"] += 1
        if dense_fb:
            self.stats["dense_fallback_steps"] += 1
        self.stats["est_head_ms_sum"] += est_ms
        self.stats["dense_head_ms_sum"] += dense_ms

    def observe_layout(
        self,
        *,
        layout,
        confidence: torch.Tensor,
        bs: int,
        projected_lens: Optional[torch.Tensor],
    ) -> None:
        """Zero-sync GPU stats update (+ optional tau update only for p_mode==prob)."""
        if layout is None or bs <= 0:
            return
        v_draft_lens = (layout.verify_lens[:bs].long() - 1).clamp_min(0)
        if self._gpu_verified_rows is not None:
            self._gpu_verified_rows.add_(v_draft_lens.sum())

        if self._last_repair_mask is not None:
            depths = torch.arange(self.depth, device=v_draft_lens.device)
            verified_mask = depths[None, :] < v_draft_lens[:, None]
            if self._gpu_repair_hits is not None:
                self._gpu_repair_hits.add_((self._last_repair_mask & verified_mask).sum())
            self._last_repair_mask = None

        if self.cfg.p_mode != "prob":
            return

        k_final = int(v_draft_lens.sum().item())
        if k_final <= 0:
            self.last_tau = 0.95
            return
        surv = compute_sort_survival(confidence[:bs])
        if projected_lens is not None:
            depths = torch.arange(self.depth, device=surv.device)
            surv = surv.masked_fill(depths[None, :] >= projected_lens[:bs, None], -1.0)
        vals = surv.reshape(-1).sort(descending=True).values
        idx = min(k_final - 1, int(vals.numel()) - 1)
        tau_val = float(vals[idx].item())
        if math.isfinite(tau_val) and tau_val > 0.0:
            self.last_tau = max(0.02, min(0.95, tau_val))

    def observe_acceptance(
        self,
        idx_slots: torch.Tensor,
        k_d: torch.Tensor,
        a_d: torch.Tensor,
    ) -> None:
        if self.hist_k is None:
            return
        valid = k_d > 0
        if not bool(valid.any().item()):
            return
        v_slots = idx_slots[valid]
        ptrs = self.hist_ptr.index_select(0, v_slots)
        col = ptrs.remainder(self.cfg.hist_t)
        self.hist_k[v_slots, col] = k_d[valid]
        self.hist_a[v_slots, col] = a_d[valid]
        self.hist_ptr.index_copy_(0, v_slots, ptrs + 1)
        new_cnt = (self.hist_cnt.index_select(0, v_slots) + 1).clamp_max(self.cfg.hist_t)
        self.hist_cnt.index_copy_(0, v_slots, new_cnt)
