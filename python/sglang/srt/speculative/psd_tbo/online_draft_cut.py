"""Choose TBO draft projection shapes from ordinary paired decode feedback."""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from math import isfinite, sqrt


_DENSE = (0, 0)
_MIN_SAMPLES = 4
_WINDOW = 32
_CONTROL_INTERVAL = 8
_MAX_CONTEXTS = 128
_MAX_PLANS = 32


@dataclass
class _Samples:
    values: deque = field(default_factory=lambda: deque(maxlen=_WINDOW))
    mat_sum: float = 0.0
    commits_sum: int = 0
    commits_square_sum: int = 0
    ms_sum: float = 0.0
    ms_square_sum: float = 0.0
    commits_ms_sum: float = 0.0

    def add(self, mat, cycle_commits, elapsed_ms):
        if len(self.values) == _WINDOW:
            old_mat, old_commits, old_ms = self.values[0]
            self.mat_sum -= old_mat
            self.commits_sum -= old_commits
            self.commits_square_sum -= old_commits * old_commits
            self.ms_sum -= old_ms
            self.ms_square_sum -= old_ms * old_ms
            self.commits_ms_sum -= old_commits * old_ms
        self.values.append((mat, cycle_commits, elapsed_ms))
        self.mat_sum += mat
        self.commits_sum += cycle_commits
        self.commits_square_sum += cycle_commits * cycle_commits
        self.ms_sum += elapsed_ms
        self.ms_square_sum += elapsed_ms * elapsed_ms
        self.commits_ms_sum += cycle_commits * elapsed_ms

    @property
    def count(self):
        return len(self.values)

    @property
    def mat(self):
        return self.mat_sum / self.count

    @property
    def rate(self):
        return self.commits_sum / self.ms_sum

    @property
    def rate_error(self):
        if self.count < 2:
            return float("inf")
        # The residual variance accounts for commits and elapsed time moving together.
        rate = self.rate
        residual_square_sum = max(
            0.0,
            self.commits_square_sum - 2 * rate * self.commits_ms_sum + rate * rate * self.ms_square_sum,
        )
        return sqrt(residual_square_sum * self.count / (self.count - 1)) / self.ms_sum


@dataclass
class _Context:
    samples: OrderedDict = field(
        default_factory=lambda: OrderedDict([(_DENSE, _Samples())])
    )
    picks: int = 0
    last_trial: dict = field(default_factory=dict)

    def record(self, plan, mat, cycle_commits, elapsed_ms):
        trials = self.samples.get(plan)
        if trials is None:
            if len(self.samples) == _MAX_PLANS:
                oldest = next(key for key in self.samples if key != _DENSE)
                self.samples.pop(oldest)
                self.last_trial.pop(oldest, None)
            trials = self.samples[plan] = _Samples()
        self.samples.move_to_end(plan)
        trials.add(mat, cycle_commits, elapsed_ms)


class OnlineDraftCut:
    """Explore one preselected pilot and at most one repair projection per step.

    The geometry and estimated candidate budget are known before dispatch.
    Observations compare actions in the same context using their own realized
    target commits and wall-clock periods. The original dense proposal gives a
    normal VC control step. A loss above the MAT hint increases the evidence
    required to adopt an action. It can still win on measured throughput.
    """

    def __init__(self, block_size, row_quantum=32, mat_hint=0.02):
        if block_size < 2 or row_quantum < 1 or not 0 <= mat_hint < 1:
            raise ValueError("invalid online draft-cut settings")
        self.depth = block_size - 1
        self.quantum = row_quantum
        self.mat_hint = mat_hint
        self._above_hint_incumbents = 0
        self._contexts = OrderedDict()
        self._selected = Counter()
        self._observed = Counter()

    def _geometry(self, batch_size, candidate_limits, estimated_k, context, paired, peer_batch_size):
        if not paired or batch_size < 1 or estimated_k is None or estimated_k < 1:
            return None
        if len(candidate_limits) != batch_size or any(
            not 0 <= n <= self.depth for n in candidate_limits
        ):
            raise ValueError("invalid draft candidate limits")
        legal = sum(candidate_limits)
        k = min(int(estimated_k), legal)
        min_pilot = self._ceil(sum(n > 0 for n in candidate_limits))
        lower = max(min_pilot, self._ceil(k))
        upper = min(legal, batch_size * self.depth - 1) // self.quantum * self.quantum
        if lower > upper:
            return None
        # Group similar depths while keeping the exact shape for admissibility.
        depth_bucket = (k + batch_size // 2) // batch_size
        limit_bucket = (legal + batch_size // 2) // batch_size
        context_bucket = max(0, int(context)).bit_length()
        key = batch_size, peer_batch_size, depth_bucket, limit_bucket, context_bucket
        return key, lower, upper, min_pilot

    def _ceil(self, rows):
        return (rows + self.quantum - 1) // self.quantum * self.quantum

    def _state(self, key):
        state = self._contexts.get(key)
        if state is None:
            if len(self._contexts) == _MAX_CONTEXTS:
                self._contexts.popitem(last=False)
            state = self._contexts[key] = _Context()
        self._contexts.move_to_end(key)
        return state

    def _fits(self, plan, lower, upper, min_pilot):
        pilot, repair = plan
        return (
            pilot >= min_pilot
            and repair >= 0
            and pilot % self.quantum == repair % self.quantum == 0
            and lower <= pilot + repair <= upper
        )

    def _above_hint(self, trial, baseline):
        return trial.mat < baseline.mat * (1.0 - self.mat_hint)

    def _needs_samples(self, trial, baseline):
        if trial is None or trial.count < _MIN_SAMPLES:
            return True
        return (
            trial.count < 2 * _MIN_SAMPLES
            and trial.rate > baseline.rate
            and self._above_hint(trial, baseline)
        )

    def _incumbent(self, state, lower, upper, min_pilot):
        baseline = state.samples[_DENSE]
        best, best_score = _DENSE, (0.0, baseline.mat)
        for plan, trial in state.samples.items():
            if (
                plan == _DENSE
                or self._needs_samples(trial, baseline)
                or not self._fits(plan, lower, upper, min_pilot)
            ):
                continue
            error = sqrt(trial.rate_error**2 + baseline.rate_error**2)
            evidence = 2 if self._above_hint(trial, baseline) else 1
            gain = trial.rate - baseline.rate - evidence * error
            score = gain, trial.mat
            if gain > 0 and score > best_score:
                best, best_score = plan, score
        if best != _DENSE and self._above_hint(state.samples[best], baseline):
            self._above_hint_incumbents += 1
        return best

    def _plans(self, best, lower, upper, min_pilot):
        step = self.quantum
        # Bisect the admissible interval to get a coarse trial without requiring
        # a latency table or descending from dense one tile at a time.
        middle = ((lower + upper) // (2 * step)) * step
        pilot = max(min_pilot, min(lower, middle - step))
        seeds = [(pilot, middle - pilot), (middle, 0), (upper, 0)]
        if upper > min_pilot:
            p = min(max(lower, min_pilot), upper - step)
            seeds.append((p, upper - p))
        if best != _DENSE:
            p, r = best
            seeds = [
                (p - step, r + step),
                (p, r - step),
                (p - step, r),
                (p + step, r - step),
                (p, r + step),
                (p + step, r),
            ] + seeds
        return [
            plan for plan in dict.fromkeys(seeds)
            if plan != best and self._fits(plan, lower, upper, min_pilot)
        ]

    def _choose_plan(self, state, lower, upper, min_pilot):
        state.picks += 1
        baseline = state.samples[_DENSE]
        if baseline.count < _MIN_SAMPLES or state.picks % _CONTROL_INTERVAL == 0:
            return _DENSE
        best = self._incumbent(state, lower, upper, min_pilot)
        observed_sparse = any(plan != _DENSE for plan in state.samples)
        explore = state.picks % _CONTROL_INTERVAL == 1
        # Obtain the first trial's information promptly. Subsequent exploration
        # is interleaved with the incumbent and the dense control.
        if not observed_sparse or (
            best == _DENSE
            and all(
                self._needs_samples(trial, baseline)
                for plan, trial in state.samples.items()
                if plan != _DENSE
            )
        ):
            explore = True
        if not explore:
            return best
        plans = self._plans(best, lower, upper, min_pilot)
        if not plans:
            return best
        for plan in plans:
            trial = state.samples.get(plan)
            if self._needs_samples(trial, baseline):
                state.last_trial[plan] = state.picks
                return plan
        oldest = min(plans, key=lambda plan: state.last_trial.get(plan, 0))
        state.last_trial[oldest] = state.picks
        return oldest

    def choose(
        self, batch_size, candidate_limits, estimated_k, *, context, paired,
        peer_batch_size=None,
    ):
        """Return candidate row counts, or (0, 0) for the ordinary dense head."""
        geometry = self._geometry(
            batch_size, candidate_limits, estimated_k, context, paired, peer_batch_size
        )
        if geometry is None:
            plan = _DENSE
        else:
            key, lower, upper, min_pilot = geometry
            plan = self._choose_plan(self._state(key), lower, upper, min_pilot)
        self._selected[plan] += 1
        return plan

    def observe(
        self,
        batch_size,
        candidate_limits,
        estimated_k,
        *,
        context,
        paired,
        plan,
        commits,
        elapsed_ms,
        peer_batch_size=None,
        cycle_commits=None,
    ):
        """Record verifier commits and a comparable cycle period for one choice."""
        geometry = self._geometry(
            batch_size, candidate_limits, estimated_k, context, paired, peer_batch_size
        )
        if geometry is None or not isfinite(elapsed_ms) or elapsed_ms <= 0:
            return
        key, lower, upper, min_pilot = geometry
        if not 0 < commits <= batch_size * (self.depth + 1):
            return
        if plan != _DENSE and not self._fits(plan, lower, upper, min_pilot):
            return
        # Compare full alternating cycles. MAT remains the advancement of
        # the lane whose draft-cut shape is changing.
        cycle_commits = commits if cycle_commits is None else cycle_commits
        if not isfinite(cycle_commits) or cycle_commits < commits:
            return
        self._state(key).record(plan, commits / batch_size, cycle_commits, elapsed_ms)
        self._observed[plan] += 1

    def metrics(self):
        def counts(actions):
            common = actions.most_common(_MAX_PLANS)
            return {f"{p}:{r}": count for (p, r), count in common}

        return dict(
            contexts=len(self._contexts),
            mat_hint=self.mat_hint,
            above_mat_hint_incumbents=self._above_hint_incumbents,
            rounds_selected=sum(self._selected.values()),
            rounds_observed=sum(self._observed.values()),
            sparse_selected=sum(self._selected.values()) - self._selected[_DENSE],
            sparse_observed=sum(self._observed.values()) - self._observed[_DENSE],
            selected_actions=counts(self._selected),
            observed_actions=counts(self._observed),
        )
