"""Draft-cut planners for PSD TBO decode.

JointBudgetAllocator implements training-free, distribution-free joint (P, R, K)
selection via:
  1. Right-censored Beta-Geometric conjugate survival scores (rho=0.9) for
     Stage-1 per-request priority (zero cold-start / censoring special cases).
  2. Automatic Pareto plateau extraction from the profiled LM-head curve
     head_ms(rows) (no hardcoded 128-row assumption across GPUs/models).
  3. Probe-based counterfactual replay: occasional Dense probe
     steps (preferentially piggybacked on peer Prefill windows) evaluate every
     candidate (P, R, K) in parallel against real draft confidences and pick
     the global steady-state optimum over max(T_D(P, R), T_V(K)).

"""

from __future__ import annotations

from collections import deque

import torch

from ..block_cut.frontier import active_frontier_swap_stats, prior_survival_mask

_DENSE = (0, 0)
_BATCH_TIERS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def extract_head_plateaus(head_ms_map, *, max_rows, rel_tol=0.08, max_points=8):
    """Extract non-dominated plateau tops from a profiled {rows: ms} LM-head map.

    Any smaller row count whose measured latency stays within `rel_tol` of a
    larger row count is Pareto-dominated (strictly less information at the same
    GPU wave latency) and merged into the plateau right endpoint.
    """
    pts = sorted(
        (int(r), float(ms))
        for r, ms in (head_ms_map or {}).items()
        if 0 < int(r) <= int(max_rows) and float(ms) > 0.0
    )
    if not pts:
        return []

    def _merge(tol):
        out = []
        anchor_ms = pts[0][1]
        best_r, best_ms = pts[0]
        for r, ms in pts[1:]:
            if ms <= anchor_ms * (1.0 + tol):
                best_r, best_ms = r, ms
            else:
                out.append((best_r, best_ms))
                anchor_ms = ms
                best_r, best_ms = r, ms
        out.append((best_r, best_ms))
        return out

    tol = float(rel_tol)
    plateaus = _merge(tol)
    while len(plateaus) > max_points and tol < 0.50:
        tol = min(0.50, tol * 1.35 + 0.02)
        plateaus = _merge(tol)
    if len(plateaus) > max_points:
        step = (len(plateaus) - 1) / max(1, max_points - 1)
        idxs = sorted({int(round(i * step)) for i in range(max_points)})
        plateaus = [plateaus[i] for i in idxs]
    return plateaus


class JointBudgetAllocator:
    """Training-free joint (P, R, K) budget allocator via probe-based Dense replay."""

    def __init__(
        self,
        block_size: int,
        row_quantum: int = 32,
        *,
        rho: float = 0.9,
        probe_period: int = 64,
        plateau_rel_tol: float = 0.08,
        min_sparse_batch: int = 8,
    ):
        if block_size < 2 or row_quantum < 1:
            raise ValueError("invalid joint budget allocator settings")
        if not (0.0 <= rho <= 1.0):
            raise ValueError("rho must be in [0, 1]")
        self.depth = int(block_size) - 1
        self.quantum = int(row_quantum)
        self.rho = float(rho)
        self.probe_period = max(4, int(probe_period))
        self.plateau_rel_tol = float(plateau_rel_tol)
        self.min_sparse_batch = max(1, int(min_sparse_batch))
        self._buckets: dict[tuple[int, bool], dict] = {}
        self.stats = dict(
            probes=0,
            cold_probes=0,
            periodic_probes=0,
            drift_probes=0,
            dense_refresh_probes=0,
        )

    @staticmethod
    def batch_bucket(bs: int) -> int:
        n = max(1, int(bs))
        for tier in _BATCH_TIERS:
            if n <= tier:
                return tier
        return ((n + 127) // 128) * 128

    @staticmethod
    def request_prior(request: dict) -> float:
        acc = float(request.get("draft_cut_acc", 0.0))
        rej = float(request.get("draft_cut_rej", 0.0))
        return (acc + 1.0) / (acc + rej + 2.0)

    def update_request(self, request: dict, verified_draft: int, accepted_draft: int) -> None:
        """Right-censored Beta-Geometric posterior update (rho-discounted)."""
        k = int(verified_draft)
        if k <= 0:
            return
        a = max(0, min(k, int(accepted_draft)))
        censored = a >= k
        acc = self.rho * float(request.get("draft_cut_acc", 0.0)) + a
        rej = self.rho * float(request.get("draft_cut_rej", 0.0)) + (0.0 if censored else 1.0)
        request["draft_cut_acc"] = acc
        request["draft_cut_rej"] = rej

    def _get_bucket(self, bs: int, paired: bool) -> dict:
        key = (self.batch_bucket(bs), bool(paired))
        st = self._buckets.get(key)
        if st is None:
            st = dict(
                ema_map={},
                n_probes=0,
                best_plan=_DENSE,
                best_k_per_req=float(self.depth),
                steps_since_probe=self.probe_period,
                obs_mat_ema=None,
                drift_streak=0,
            )
            self._buckets[key] = st
        return st

    def observe_realized_mat(self, bs: int, paired: bool, mat: float) -> None:
        if bs < self.min_sparse_batch or mat <= 0.0:
            return
        st = self._buckets.get((self.batch_bucket(bs), bool(paired)))
        if st is None or st["n_probes"] < 1:
            return
        prev = st["obs_mat_ema"]
        if prev is None:
            st["obs_mat_ema"] = float(mat)
            return
        if abs(mat - prev) / max(1.0, prev) > 0.25:
            st["drift_streak"] += 1
        else:
            st["drift_streak"] = 0
        st["obs_mat_ema"] = 0.85 * prev + 0.15 * float(mat)

    def plan_step(
        self,
        bs: int,
        limits,
        requests,
        *,
        paired: bool,
        has_head_ms: bool,
        supported_buckets=None,
    ):
        """Return (plan, k_ref, priors, is_probe, probe_reason)."""
        priors = [self.request_prior(req) for req in requests]
        legal = sum(int(x) for x in limits)
        if (
            bs < self.min_sparse_batch
            or not has_head_ms
            or legal <= self.quantum
        ):
            return _DENSE, 0, priors, False, None

        known = sum(
            1
            for req in requests
            if req.get("draft_cut_acc", 0.0) > 0.0 or req.get("draft_cut_rej", 0.0) > 0.0
        )
        if known * 2 < bs:
            return _DENSE, 0, priors, False, None

        st = self._get_bucket(bs, paired)
        reason = None
        if st["n_probes"] < 1:
            reason = "cold"
        elif st["best_plan"] == _DENSE:
            if st["steps_since_probe"] >= 16:
                reason = "dense_refresh"
        elif st["drift_streak"] >= 2 and st["steps_since_probe"] >= 8:
            reason = "drift"
        elif st["steps_since_probe"] >= self.probe_period:
            reason = "periodic"

        if reason is not None:
            st["steps_since_probe"] = 0
            st["drift_streak"] = 0
            return _DENSE, 0, priors, True, reason

        st["steps_since_probe"] += 1
        pilot, repair = st["best_plan"]
        if (pilot, repair) == _DENSE:
            return _DENSE, 0, priors, False, None

        max_sparse = min(legal, bs * self.depth - 1) // self.quantum * self.quantum
        if pilot <= 0 or pilot + repair > max_sparse:
            return _DENSE, 0, priors, False, None
        if supported_buckets is not None:
            if pilot not in supported_buckets or (repair > 0 and repair not in supported_buckets):
                return _DENSE, 0, priors, False, None

        k_ref = max(1, min(legal, int(round(st["best_k_per_req"] * bs))))
        return (pilot, repair), k_ref, priors, False, None

    def plan_native_step(
        self,
        bs: int,
        legal: int,
        known_count: int,
        *,
        has_head_ms: bool,
        supported_buckets=None,
    ):
        """Serial native-worker step planner (priors stay on GPU). Return (plan, k_ref, is_probe, reason)."""
        if (
            bs < self.min_sparse_batch
            or not has_head_ms
            or int(legal) <= self.quantum
            or int(known_count) * 2 < bs
        ):
            return _DENSE, 0, False, None

        st = self._get_bucket(bs, False)
        reason = None
        if st["n_probes"] < 1:
            reason = "cold"
        elif st["best_plan"] == _DENSE:
            if st["steps_since_probe"] >= 16:
                reason = "dense_refresh"
        elif st["steps_since_probe"] >= self.probe_period:
            reason = "periodic"

        if reason is not None:
            st["steps_since_probe"] = 0
            return _DENSE, 0, True, reason

        st["steps_since_probe"] += 1
        pilot, repair = st["best_plan"]
        if (pilot, repair) == _DENSE:
            return _DENSE, 0, False, None

        max_sparse = min(int(legal), bs * self.depth - 1) // self.quantum * self.quantum
        if pilot <= 0 or pilot + repair > max_sparse:
            return _DENSE, 0, False, None
        if supported_buckets is not None:
            if pilot not in supported_buckets or (repair > 0 and repair not in supported_buckets):
                return _DENSE, 0, False, None

        k_ref = max(1, min(int(legal), int(round(st["best_k_per_req"] * bs))))
        return (pilot, repair), k_ref, False, None

    def set_bucket_plan(self, bs: int, paired: bool, plan, k_ref: int) -> None:
        """Synchronize a calibrated (plan, k_ref) across TP ranks after a probe step."""
        st = self._get_bucket(bs, paired)
        st["best_plan"] = (int(plan[0]), int(plan[1]))
        st["best_k_per_req"] = float(max(1, int(k_ref))) / max(1, int(bs))
        st["n_probes"] = max(st["n_probes"] + 1, 1)

    def build_candidate_plans(self, bs, legal, cost, context, committed, *, include_aux=False):
        """Build hardware-driven candidate [(pilot, repair), ...] menu."""
        dense_rows = bs * self.depth
        max_sparse = min(int(legal), dense_rows - 1) // self.quantum * self.quantum
        plans = [_DENSE]
        head_ms = getattr(cost, "draft_head_ms", None) or {}
        if max_sparse < self.quantum or not head_ms:
            return plans

        plateaus = extract_head_plateaus(
            head_ms, max_rows=max_sparse, rel_tol=self.plateau_rel_tol, max_points=8
        )
        if not plateaus:
            return plans

        dense_head = cost.predict_head_ms(bs, context, committed, dense_rows, dense_rows)
        min_pilot = max(self.quantum, min(bs, max_sparse))
        p_caps = [r for r, ms in plateaus if r >= min_pilot and ms < dense_head]
        # Repair caps: up to first 3 hardware plateaus within 1/3 of dense rows (or <= 256).
        r_limit = max(256, dense_rows // 3)
        r_caps = [r for r, ms in plateaus if r <= r_limit and ms < dense_head][:3]

        for p in p_caps:
            plans.append((p, 0))
        for p in p_caps:
            p_ms = head_ms[p]
            for r in r_caps:
                if p + r <= max_sparse and (p_ms + head_ms[r]) < dense_head:
                    plans.append((p, r))
        return plans

    def observe_dense_probe(
        self,
        confidence,
        limits,
        priors,
        *,
        bs: int,
        context: float,
        committed: float,
        paired: bool,
        cost,
        include_aux: bool = False,
        probe_reason: str | None = None,
    ):
        """Run full-information probe-based replay evaluation on one Dense step."""
        if cost is None or not getattr(cost, "draft_head_ms", None) or bs < self.min_sparse_batch:
            return None

        legal_list = [int(x) for x in limits]
        legal_sum = sum(legal_list)
        if legal_sum <= self.quantum:
            return None

        verify_grid = cost.verify_grid_costs(bs, context, legal_sum, paired=paired)
        if not verify_grid:
            return None

        plans = self.build_candidate_plans(
            bs, legal_sum, cost, context, committed, include_aux=include_aux
        )
        t_draft = {
            plan: float(
                cost.predict_draft_plan(
                    bs, context, committed, plan, include_aux=include_aux
                )
            )
            for plan in plans
        }

        q_true = torch.tensor(confidence, dtype=torch.float32)
        if q_true.ndim != 2 or q_true.shape[0] != bs:
            return None
        depth = q_true.shape[1]
        lim_t = torch.tensor(legal_list, dtype=torch.long)
        legal_mask = torch.arange(depth)[None, :] < lim_t[:, None]
        s_true = q_true.clamp(0.0, 1.0).masked_fill(~legal_mask, 0.0).double().cumprod(dim=1).float()
        flat_true = s_true.masked_fill(~legal_mask, -1.0).T.contiguous().flatten()
        priors_t = torch.tensor(priors, dtype=torch.float32)

        def _cycle_ms(t_d, v_ms, ov_delta):
            if paired:
                return max(v_ms, t_d + ov_delta)
            return v_ms + t_d

        # Evaluate Dense first so every 2-stage plan can pick an exact matched k_ref.
        dense_vals, _ = flat_true.sort(descending=True)
        dense_cum = dense_vals.clamp_min(0.0).cumsum(0)
        dense_n = int(legal_mask.sum().item())
        dense_commits = {
            k: (bs + (float(dense_cum[min(k, dense_n) - 1].item()) if min(k, dense_n) > 0 else 0.0))
            for k, _, _ in verify_grid
        }

        cur_mat_per_req: dict[tuple[tuple[int, int], int], float] = {}
        for k, _, _ in verify_grid:
            cur_mat_per_req[(_DENSE, k)] = dense_commits[k] / bs

        mask1_cache: dict[int, torch.Tensor] = {}
        count = bs * depth
        rank_vec = torch.arange(count)

        for plan in plans[1:]:
            pilot, repair = plan
            m1 = mask1_cache.get(pilot)
            if m1 is None:
                m1 = prior_survival_mask(priors_t, pilot, legal_mask)
                mask1_cache[pilot] = m1
            if repair <= 0:
                proj_mask = m1
            else:
                t_d = t_draft[plan]
                # Match Stage-2 frontier threshold to the verify bucket best paired with T_D(plan).
                k_ref = max(
                    verify_grid,
                    key=lambda item: dense_commits[item[0]] / max(1e-6, _cycle_ms(t_d, item[1], item[2])),
                )[0]
                obs_q = q_true.masked_fill(~m1, -1.0)
                order, _, positive, _ = active_frontier_swap_stats(obs_q, int(k_ref), legal_mask)
                take = positive & (rank_vec < repair)
                m2 = torch.zeros_like(take).scatter_(0, order, take).view(depth, bs).T
                proj_mask = m1 | m2

            masked_s = flat_true.masked_fill(~proj_mask.T.contiguous().flatten(), -1.0)
            vals, _ = masked_s.sort(descending=True)
            cum_v = vals.clamp_min(0.0).cumsum(0)
            n_proj = int(proj_mask.sum().item())
            for k, _, _ in verify_grid:
                eff_k = min(k, n_proj)
                commits = bs + (float(cum_v[eff_k - 1].item()) if eff_k > 0 else 0.0)
                cur_mat_per_req[(plan, k)] = commits / bs

        st = self._get_bucket(bs, paired)
        st["n_probes"] += 1
        eta = max(0.35, 1.0 / st["n_probes"])
        ema_map = st["ema_map"]
        for key, val in cur_mat_per_req.items():
            prev = ema_map.get(key)
            ema_map[key] = val if prev is None else (1.0 - eta) * prev + eta * val

        best_plan = _DENSE
        best_k = verify_grid[-1][0]
        best_tps = -1.0
        for plan in plans:
            t_d = t_draft[plan]
            for k, v_ms, ov_delta in verify_grid:
                mat_est = ema_map.get((plan, k))
                if mat_est is None:
                    continue
                tps = mat_est / max(1e-6, _cycle_ms(t_d, v_ms, ov_delta))
                if tps > best_tps:
                    best_tps = tps
                    best_plan = plan
                    best_k = k

        st["best_plan"] = best_plan
        st["best_k_per_req"] = best_k / bs
        self.stats["probes"] += 1
        if probe_reason is not None:
            rkey = f"{probe_reason}_probes"
            if rkey in self.stats:
                self.stats[rkey] += 1
        return best_plan, best_k

    def snapshot_summary(self) -> dict:
        buckets = {}
        for (b_cap, paired), st in sorted(self._buckets.items()):
            p, r = st["best_plan"]
            label = "dense" if (p, r) == _DENSE else (f"one({p})" if r == 0 else f"two({p}+{r})")
            buckets[f"b{b_cap}_{tbo if paired else serial}"] = dict(
                plan=label,
                k_per_req=round(st["best_k_per_req"], 2),
                probes=st["n_probes"],
            )
        return dict(rho=self.rho, probe_period=self.probe_period, stats=dict(self.stats), buckets=buckets)


class OnlineDraftCutController:
    """Training-free, zero-probe V2-Online Draft-Cut controller for Cross-Batch PSD.

    Tracks each request's recent-t accepted draft lengths for Stage 1 and passes the
    verify bucket cost grid + non-head draft base latency to the Draft GPU so Stage 2
    solves the exact online (R*, K*) swap-gain problem under max(T_V(K), T_D(P, R)).
    """

    def __init__(
        self,
        block_size: int,
        *,
        hist_t: int = 4,
        min_sparse_batch: int = 4,
    ):
        if block_size < 2 or hist_t < 1:
            raise ValueError("invalid online draft cut settings")
        self.depth = int(block_size) - 1
        self.hist_t = int(hist_t)
        self.min_sparse_batch = max(1, int(min_sparse_batch))
        self.stats = dict(steps=0, online_steps=0, dense_cold_steps=0)

    @staticmethod
    def request_avg_len(request: dict) -> float:
        hist = request.get("draft_cut_hist")
        if not hist:
            return -1.0
        return float(sum(hist)) / float(len(hist))

    def update_request(self, request: dict, verified_draft: int, accepted_draft: int) -> None:
        k = int(verified_draft)
        if k <= 0:
            return
        a = max(0, min(k, int(accepted_draft)))
        hist = request.get("draft_cut_hist")
        if hist is None or not isinstance(hist, deque) or hist.maxlen != self.hist_t:
            hist = deque(maxlen=self.hist_t)
            request["draft_cut_hist"] = hist
        hist.append(a)

    def observe_realized_mat(self, bs: int, paired: bool, mat: float) -> None:
        del bs, paired, mat

    def plan_online_step(
        self,
        bs: int,
        limits,
        requests,
        *,
        cost,
        context: float,
        committed: float,
        paired: bool,
        include_aux: bool,
    ):
        self.stats["steps"] += 1
        avg_lens = [self.request_avg_len(req) for req in requests]
        legal = sum(int(x) for x in limits)
        head_ms = getattr(cost, "draft_head_ms", None) if cost is not None else None
        if (
            bs < self.min_sparse_batch
            or cost is None
            or not head_ms
            or legal <= 0
            or not any(v >= 0.0 for v in avg_lens)
        ):
            self.stats["dense_cold_steps"] += 1
            return None

        verify_grid = cost.verify_grid_costs(bs, context, legal, paired=paired)
        if not verify_grid:
            self.stats["dense_cold_steps"] += 1
            return None

        dense_rows = max(1, int(bs) * self.depth)
        dense_draft_ms = float(cost.predict("draft", bs, context, committed))
        dense_head_ms = float(
            cost.predict_head_ms(bs, context, committed, dense_rows, dense_rows)
        )
        aux_ms = float(getattr(cost, "aux_post_ms", 0.0)) if include_aux else 0.0
        draft_base_ms = max(0.001, dense_draft_ms - dense_head_ms) + aux_ms
        self.stats["online_steps"] += 1
        return dict(
            avg_lens=avg_lens,
            verify_grid=[[int(k), float(v), float(ov)] for k, v, ov in verify_grid],
            draft_base_ms=draft_base_ms,
            dense_head_ms=dense_head_ms,
            paired=bool(paired),
        )

    def snapshot_summary(self) -> dict:
        return dict(algo="v2_online", hist_t=self.hist_t, stats=dict(self.stats))
