"""DFlash D-Cut: confidence sources and shared DSpark verify scheduling.

The verify window includes the anchor. A budget counts only draft tokens.
Request-level draft selection is orthogonal: only a prefix of the batch is
drafted. Auto budgets apply to that drafted subset. Undrafted
requests add one anchor each. Graph padding never silently increases the
requested budget.
"""

from __future__ import annotations

from bisect import bisect_left
import logging
import math
from typing import Protocol

import torch

from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
    ScheduleVerifyLensTopk,
    compute_sort_survival,
    schedule_verify_lens_topk_from_survival,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    compute_verify_token_budget,
    ragged_capture_num_tokens,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsAdditiveCostTable,
    SpsCostTable,
    load_sps_table_from_path,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout, round_up_grid

logger = logging.getLogger(__name__)


class DraftConfidenceSource(Protocol):
    aux_width: int

    def local(self, hs: torch.Tensor, logits: torch.Tensor) -> torch.Tensor: ...

    def finalize(self, aux: torch.Tensor, n: int) -> torch.Tensor: ...


class MaxProbConfidence:
    """Global softmax(argmax), excluding vocabulary padding before reduction."""

    aux_width = 2

    def __init__(self, *, log_prob=False):
        # Online calibration consumes log(q_max), avoiding an exp/log round trip.
        self.log_prob = log_prob

    def local(self, hs, logits):
        logits = logits.float()
        return torch.stack((logits.amax(-1), torch.logsumexp(logits, -1))).flatten()

    def finalize(self, aux, n):
        shards = aux.view(-1, 2, n)
        log_prob = shards[:, 0].amax(0) - torch.logsumexp(shards[:, 1], dim=0)
        return (
            log_prob.clamp_max(0) if self.log_prob else torch.exp(log_prob).clamp_(0, 1)
        )


class DSparkHeadConfidence:
    """A head trained on this DFlash drafter, with optional per-position STS."""

    aux_width = 0

    def __init__(self, *, path, hidden_size, gamma, device, dtype):
        from safetensors.torch import load_file

        from sglang.srt.models.dspark import DSparkConfidenceHead

        state = load_file(path)
        self.head = (
            DSparkConfidenceHead(
                hidden_size=hidden_size, markov_rank=0, with_markov=False, dtype=dtype
            )
            .to(device)
            .eval()
        )
        self.head.load_state_dict(
            {
                key: state[f"confidence_head.{key}"]
                for key in ("proj.weight", "proj.bias")
            }
        )
        self.head.requires_grad_(False)
        temperature = state.get("sts_temperatures", torch.ones(()))
        if temperature.numel() not in (1, gamma):
            raise ValueError(f"D-Cut STS needs 1 or {gamma} temperatures")
        if not bool(torch.isfinite(temperature).all() and (temperature > 0).all()):
            raise ValueError("D-Cut STS temperatures must be finite and positive")
        self.head.sts_temperatures = temperature.to(
            device=device, dtype=torch.float32
        ).reshape(-1)
        self.gamma = gamma

    def local(self, hs, logits):
        raw = self.head(hs).view(-1, self.gamma)
        return self.head.apply_sts(raw).flatten()

    def finalize(self, aux, n):
        return aux.reshape(n)


def batch_size_jumped(previous: int, current: int) -> bool:
    """The lagged verify budget is reused until the batch changes sharply.

    A one-request arrival is normal at a saturated batch. Recomputing there
    puts a device sync back between draft and verify. A jump of at least four
    requests, and at least a quarter of the previous batch, is large enough
    that last step's token budget no longer prices this step.
    """
    if previous < 0 or current < 0:
        raise ValueError("Batch size must be nonnegative")
    delta = abs(int(current) - int(previous))
    limit = max(4, math.ceil(0.25 * int(previous)))
    return delta >= limit


def fixed_draft_request_count(*, bs: int, ratio: float) -> int:
    """Deterministically select a prefix of the current batch, without a GPU sync."""
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("Draft request ratio must be finite and in [0, 1]")
    if bs < 0:
        raise ValueError("Batch size must be nonnegative")
    return min(bs, math.ceil(bs * ratio))


def plan_partial_draft_layout(*, bs, draft_bs, window, model_runner, device):
    """Full verify window on the drafted prefix; one anchor on the rest.

    Used when D-Cut token pruning is off. No confidence or top-k.
    """
    if not 0 <= draft_bs <= bs:
        raise ValueError("Drafted request count must be in [0, batch_size]")
    if window < 1:
        raise ValueError("Verify window must be positive")
    grid = ragged_capture_num_tokens(model_runner=model_runner)
    total = bs + draft_bs * (window - 1)
    graph_tokens = round_up_grid(total, grid) if grid and total <= grid[-1] else total
    lens = torch.ones(bs, dtype=torch.int32, device=device)
    if draft_bs:
        lens[:draft_bs] = window
    return RaggedVerifyLayout._assemble_device(
        verify_lens=lens, graph_num_tokens=graph_tokens, total_verify_tokens=total
    )


class DFlashDcutPlanner:
    def __init__(
        self,
        *,
        mode,
        window,
        table_path=None,
        draft_request_ratio=1.0,
        online_calibration=False,
        record_metrics=False,
        device=None,
    ):
        if mode != "auto":
            raise ValueError("D-Cut planner requires auto mode; off skips pruning")
        self.mode = mode
        self.window = window
        self.draft_request_ratio = draft_request_ratio
        fixed_draft_request_count(bs=1, ratio=draft_request_ratio)
        # No probability threshold: zero/underflowed survival remains eligible
        # whenever the measured cost objective selects the full window.
        self.cfg = DSparkScheduleConfig(gamma=window - 1, survival_eps=0.0)
        self.cfg.validate()
        self.table = load_sps_table_from_path(table_path) if table_path else None
        if self.table is None:
            raise ValueError("D-Cut requires a profiled SPS table")
        if draft_request_ratio < 1:
            logger.warning(
                "D-Cut partial drafting uses the supplied cost table at the full "
                "request count and actual verify graph size. Calibrate the table "
                "with --draft-request-ratio=%s for accurate costs; an old full-draft "
                "table does not model draft savings. Uniform table scaling does "
                "not change the auto argmax.",
                draft_request_ratio,
            )
        self._graph_cost_tables = {}
        self.kept_tokens = self.total_tokens = self.graph_tokens = self.steps = 0
        self.drafted_requests = self.total_requests = 0
        # Previous step's confidence, copied off the critical path, prices the
        # next stable batch. ``_staged_event`` orders that copy.
        self._staged_bs = None
        self._staged_draft_bs = None
        self._staged_confidence = None
        self._staged_event = None
        self.calibrator = None
        self.forced_budget_frac = None
        self.last_predicted_step_ms = None
        self.metrics = None
        self._metric_pending = None
        if record_metrics:
            from sglang.srt.speculative.cut_metrics import CutMetrics

            self.metrics = CutMetrics(
                window - 1,
                device,
                sources=("raw", "calibrated") if online_calibration else ("raw",),
                raw_log=online_calibration,
            )
        if online_calibration:
            from sglang.srt.speculative.online_acceptance_calibration import (
                OnlineAcceptanceCalibrator,
            )

            self.calibrator = OnlineAcceptanceCalibrator(window - 1, device)

    def calibrate_confidence(self, confidence):
        prediction = (
            self.calibrator.predict(confidence)
            if self.calibrator is not None
            else confidence
        )
        if self.metrics is not None:
            self._metric_pending = (confidence, prediction)
        return prediction

    def observe_acceptance(self, correct, verify_lens):
        if self.metrics is not None and self._metric_pending is not None:
            self.metrics.observe(*self._metric_pending, correct, verify_lens)
            self._metric_pending = None
        if self.calibrator is not None:
            self.calibrator.observe(correct, verify_lens)

    def _cost_table_for_graph(self, bs, grid, draft_bs=None):
        """Price candidate budgets at their executed graph size, before argmax.

        Keep the full target request count: alpha(B) is a fitted whole-step
        term, not an isolated draft timer. Tables can be calibrated for a fixed
        draft ratio without changing their schema. Cache the CPU conversion.
        """
        if not grid:
            return self.table
        draft_bs = bs if draft_bs is None else draft_bs
        key = (bs, draft_bs, tuple(grid))
        if key not in self._graph_cost_tables:
            probes = list(range(bs, bs + draft_bs * (self.window - 1) + 1))
            sps = []
            for total in probes:
                executed = round_up_grid(total, grid) if total <= grid[-1] else total
                if isinstance(self.table, SpsAdditiveCostTable):
                    seconds = self.table.step_time(num_reqs=bs, budget=executed - bs)
                    value = 1.0 / seconds if seconds > 0 else math.nan
                else:
                    value = self.table.lookup(executed)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        "D-Cut cost table must predict finite positive step times"
                    )
                sps.append(value)
            self._graph_cost_tables[key] = SpsCostTable(
                sample_batch_tokens=probes,
                sample_steps_per_sec=sps,
                max_batch_tokens=probes[-1],
            )
        return self._graph_cost_tables[key]

    def _budget_from_confidence(self, confidence, *, bs, draft_bs, grid):
        survival = compute_sort_survival(confidence)
        if survival.device.type != "cpu":
            survival = survival.cpu()
        decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=self._cost_table_for_graph(bs, grid, draft_bs),
            cfg=self.cfg,
            num_anchor_requests=bs,
        )
        self.last_predicted_step_ms = (
            decision.predicted_step_seconds * 1000.0
            if decision.predicted_step_seconds is not None
            else None
        )
        return decision.budget

    def _budget_from_staged(self, grid):
        if self._staged_event is not None:
            self._staged_event.synchronize()
            self._staged_event = None
        return self._budget_from_confidence(
            self._staged_confidence,
            bs=self._staged_bs,
            draft_bs=self._staged_draft_bs,
            grid=grid,
        )

    def _stage_confidence(self, confidence, *, bs, draft_bs):
        # Finish any in-flight copy before reusing the pinned buffer.
        if self._staged_event is not None:
            self._staged_event.synchronize()
            self._staged_event = None
        self._staged_bs = int(bs)
        self._staged_draft_bs = int(draft_bs)
        if confidence.device.type == "cuda":
            if (
                self._staged_confidence is None
                or self._staged_confidence.shape != confidence.shape
            ):
                self._staged_confidence = torch.empty(
                    confidence.shape, dtype=torch.float32, pin_memory=True
                )
            self._staged_confidence.copy_(confidence.float(), non_blocking=True)
            self._staged_event = torch.cuda.Event()
            self._staged_event.record()
            return
        self._staged_confidence = (
            confidence.detach().to(dtype=torch.float32, device="cpu").clone()
        )

    def prepare_draft_cut_budget(self, bs, model_runner):
        if self._staged_bs is None or batch_size_jumped(self._staged_bs, bs):
            # A first step or sharp batch change is priced from dense logits.
            return None
        grid = ragged_capture_num_tokens(model_runner=model_runner)
        return min(self._budget_from_staged(grid), bs * (self.window - 1))

    def _select_budget_exact_device(
        self, confidence, *, bs, draft_bs, grid, projected_lens=None, head_delta_ms=0.0
    ):
        """Select K <= projected_total maximizing expected_mat(K) / (t_d(P,R) + t_v(K))."""
        device = confidence.device
        depth = self.window - 1
        survival = compute_sort_survival(confidence)
        if projected_lens is not None:
            depths = torch.arange(depth, device=device)
            valid_mask = depths[None, :] < projected_lens[:, None]
            survival = survival.masked_fill(~valid_mask, -torch.inf)
            max_valid_k_t = valid_mask.sum()
        else:
            max_valid_k_t = None
        n_cand = draft_bs * depth
        if n_cand <= 0:
            return 0, survival
        vals = survival.reshape(-1).sort(descending=True).values
        cum = vals.masked_fill(~torch.isfinite(vals), 0.0).clamp_min(0.0).cumsum(0)
        sps_table = self._cost_table_for_graph(bs, grid, draft_bs)
        cand_k: list[int] = []
        cand_ms: list[float] = []
        delta_ms = float(head_delta_ms)
        if grid:
            first = bisect_left(grid, bs)
            last = min(len(grid) - 1, bisect_left(grid, bs + n_cand))
            seen: set[int] = set()
            if first < len(grid):
                for total in grid[first : last + 1]:
                    k = min(n_cand, max(0, int(total) - bs))
                    if k in seen:
                        continue
                    seen.add(k)
                    sps = float(sps_table.lookup(bs + k))
                    if sps <= 0.0:
                        continue
                    cand_k.append(k)
                    cand_ms.append(max(0.001, (1000.0 / sps) + delta_ms))
        if not cand_k:
            for k in range(0, n_cand + 1):
                if isinstance(sps_table, SpsAdditiveCostTable):
                    sec = float(sps_table.step_time(num_reqs=bs, budget=k))
                    ms = max(0.001, 1000.0 * sec + delta_ms)
                else:
                    sps = float(sps_table.lookup(bs + k))
                    ms = max(0.001, (1000.0 / sps) + delta_ms) if sps > 0.0 else float("inf")
                cand_k.append(k)
                cand_ms.append(ms)
        cand_k_t = torch.tensor(cand_k, dtype=torch.long, device=device)
        cand_ms_t = torch.tensor(cand_ms, dtype=torch.float32, device=device)
        eff_k_t = torch.minimum(cand_k_t, max_valid_k_t) if max_valid_k_t is not None else cand_k_t
        gain = torch.where(
            eff_k_t > 0,
            cum.index_select(0, (eff_k_t - 1).clamp_min(0)),
            torch.zeros(len(cand_k), dtype=cum.dtype, device=device),
        )
        best_idx = ((float(bs) + gain) / cand_ms_t).argmax()
        budget = int(eff_k_t.index_select(0, best_idx).item())
        return budget, survival

    def plan(
        self, *, confidence, model_runner, batch_size=None, staged_budget=None,
        projected_lens=None, staging_confidence=None,
        exact_budget=False, head_delta_ms=0.0,
    ):
        # Confidence contains only the selected prefix; AR rows never participate
        # in the top-k, even when all candidate probabilities underflow to zero.
        draft_bs = confidence.shape[0]
        bs = draft_bs if batch_size is None else batch_size
        if not 0 <= draft_bs <= bs or confidence.shape[1] != self.window - 1:
            raise ValueError("Invalid D-Cut confidence shape or full batch size")
        grid = ragged_capture_num_tokens(model_runner=model_runner)
        precomputed_survival = None
        if draft_bs == 0:
            budget = 0
        elif self.forced_budget_frac is not None:
            # Native SPS profiling pins the extra-token budget independently of
            # predictions, then measures this same compact verify/commit path.
            budget = int(self.forced_budget_frac * draft_bs * (self.window - 1))
        elif exact_budget:
            budget, precomputed_survival = self._select_budget_exact_device(
                confidence,
                bs=bs,
                draft_bs=draft_bs,
                grid=grid,
                projected_lens=projected_lens,
                head_delta_ms=head_delta_ms,
            )
        else:
            # Token ids are chosen with this step's confidence either way.
            # Only the budget integer lags, and only while the batch size stays
            # near last step. A jump synchronizes and prices the current confidence.
            if staged_budget is not None:
                budget = staged_budget
            elif self._staged_bs is None or batch_size_jumped(self._staged_bs, bs):
                budget = self._budget_from_confidence(
                    confidence, bs=bs, draft_bs=draft_bs, grid=grid
                )
            else:
                budget = self._budget_from_staged(grid)
            next_confidence = confidence if staging_confidence is None else staging_confidence
            self._stage_confidence(next_confidence, bs=bs, draft_bs=draft_bs)
        # A lagged auto budget can exceed the current candidate count after
        # requests finish or the drafted subset shrinks. Cap it before deriving
        # layout metadata and graph padding; every retained token must exist.
        budget = max(0, min(int(budget), draft_bs * (self.window - 1)))
        total = bs + budget
        graph_tokens = (
            round_up_grid(total, grid) if grid and total <= grid[-1] else total
        )
        # Use the deterministic reference scheduler; it keeps ties prefix-closed
        # and all TP ranks choose the same lengths, including underflow ties.
        lens = torch.ones(bs, dtype=torch.int32, device=confidence.device)
        if draft_bs and precomputed_survival is not None:
            lens[:draft_bs] = schedule_verify_lens_topk_from_survival(
                survival_probs=precomputed_survival, budget=budget, cfg=self.cfg,
            )
        elif draft_bs and projected_lens is None:
            lens[:draft_bs] = ScheduleVerifyLensTopk.torch(
                confidence=confidence, budget=budget, cfg=self.cfg
            )
        elif draft_bs:
            # Even legitimately scored zero-probability positions can win ties.
            # Keep all unprojected rows outside the verify candidate window.
            depths = torch.arange(self.window - 1, device=confidence.device)
            survival = compute_sort_survival(confidence).masked_fill(
                depths >= projected_lens[:, None], -torch.inf
            )
            lens[:draft_bs] = schedule_verify_lens_topk_from_survival(
                survival_probs=survival, budget=budget, cfg=self.cfg,
            )
        layout = RaggedVerifyLayout._assemble_device(
            verify_lens=lens, graph_num_tokens=graph_tokens, total_verify_tokens=total
        )
        self.steps += 1
        self.drafted_requests += draft_bs
        self.total_requests += bs
        self.kept_tokens += total
        self.total_tokens += bs * self.window
        self.graph_tokens += graph_tokens
        if self.steps == 1 or self.steps % 100 == 0:
            logger.info(
                "D-Cut mode=%s steps=%d kept_tokens=%d total_tokens=%d keep_ratio=%.6f graph_ratio=%.6f "
                "draft_requests=%d batch_requests=%d drafted_request_ratio=%.6f",
                self.mode,
                self.steps,
                self.kept_tokens,
                self.total_tokens,
                self.kept_tokens / self.total_tokens,
                self.graph_tokens / self.total_tokens,
                draft_bs,
                bs,
                self.drafted_requests / self.total_requests,
            )
        return layout
