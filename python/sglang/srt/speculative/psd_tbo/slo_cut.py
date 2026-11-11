"""Deadline-aware prefix allocation within a bounded throughput tradeoff."""

from bisect import bisect_left
from heapq import heapify, heappop, heappush

import msgspec

MAX_RATE_LOSS = 0.03
MAX_DONOR_LOSS = 0.10
FEEDBACK_RECEIVERS = 2
FEEDBACK_LEASE_VISITS = 4
RESCUE_MAX_EXTRA = 2
RESCUE_MISS_LIMIT = 3
RESCUE_COOLDOWN_VISITS = 8
RESCUE_PASS_MARGIN = 0.03
RESCUE_RUNWAY = 0.25
ADASERVE_CORRECTION_FACTOR = 1.1  # pinned artifact RequestManager default


class RescuePlan(msgspec.Struct):
    """Position budget held on one request until its baseline keep clears the SLO."""
    extra: int = 0
    visits: int = 0
    spent_positions: int = 0
    miss_ct: int = 0
    cooldown: int = 0
    priority: float = 0.
    s_hat: float = 0.9


def observe_emission(request, output_tokens, now, phase_ms=None):
    """Track actual request revisit time, including peer, RPC and prefill waits."""
    if output_tokens <= request.get("last_output_tokens", 0):
        return
    request.setdefault("first_token_time_s", now)
    previous = request.get("last_token_time_s")
    if previous is not None:
        gap = (now - previous) * 1000
        cycle = request.get("decode_cycle_ms", gap)
        request["decode_cycle_error_ms"] = (
            0.8 * request.get("decode_cycle_error_ms", 0.) + 0.2 * abs(gap - cycle))
        request["decode_cycle_ms"] = 0.8 * request.get("decode_cycle_ms", gap) + 0.2 * gap
    request["last_token_time_s"] = now
    request["last_output_tokens"] = output_tokens
    if phase_ms is not None:
        request["decode_phase_ms"] = phase_ms


def request_state(request, output_tokens, now, *, greedy=True, feedback=False,
                  rescue=False):
    """Mean-TPOT deadline excludes TTFT and the first output token."""
    slo = request.get("tpot_slo_ms")
    first = request.get("first_token_time_s")
    if slo is None or first is None:
        return None
    state = dict(slo_ms=slo, elapsed_ms=max(0., (now - first) * 1000),
                 decoded_tokens=max(0, output_tokens - 1))
    if greedy:
        state.update(remaining_tokens=request["limit"] - output_tokens,
                     cycle_ms=request.get("decode_cycle_ms"),
                     phase_ms=request.get("decode_phase_ms"),
                     age_ms=max(0., (now - request["last_token_time_s"]) * 1000))
    if feedback:
        state.update(
            cycle_error_ms=request.get("decode_cycle_error_ms", 0.),
            feedback_lease=request.get("feedback_lease", 0),
            recovery_scale=min(1., (2. + request.get("feedback_gain", 0.))
                               / (2. + request.get("feedback_expected", 0.))),
        )
    if rescue:
        state["rescue"] = request.get("rescue")
    return state


def visit_cycle(state, verify_ms, phase_ms, lanes):
    """Measured revisit time, including peer, RPC and prefill waits."""
    cycle = lanes * phase_ms
    if state["cycle_ms"] is not None:
        cycle = state["cycle_ms"] + phase_ms - state["phase_ms"]
    return max(phase_ms, cycle, state["age_ms"] + verify_ms)


def requirements(gains, states, verify_ms, phase_ms, lanes, *, reserve_cycles=0.):
    """Pace remaining output against its final deadline using full revisit time.

    If the next cycle advances g tokens and that pace continues, completion takes
    V + (remaining/g - 1)*cycle. Solve for g. Expired requests still decode but
    cannot gain SLO credit. Only attainable prefixes become rescue targets.
    """
    targets, cycles = [], []
    for row, state in zip(gains, states):
        cycle = lanes * phase_ms
        target = None
        if state is not None:
            cycle = visit_cycle(state, verify_ms, phase_ms, lanes)
            total = state["decoded_tokens"] + state["remaining_tokens"]
            time_left = total * state["slo_ms"] - state["elapsed_ms"] - verify_ms
            if reserve_cycles:
                visits = min(reserve_cycles,
                             max(0., state["remaining_tokens"] / row[-1] - 1))
                time_left -= visits * max(cycle, 2 * state.get("cycle_error_ms", 0.))
            if time_left >= 0 and state["remaining_tokens"] > 0:
                needed = state["remaining_tokens"] * cycle / (time_left + cycle)
                prefix = max(1, bisect_left(row, needed))
                if prefix < len(row):
                    target = prefix
        targets.append(target)
        cycles.append(cycle)
    return targets, cycles


def allocate_feedback(gains, states, base, verify_ms, phase_ms, lanes, max_tokens=0):
    """Recover complete SLO prefixes in the throughput-selected execution bucket.

    At most two receivers; at most one position from each donor. Existing leases
    have priority, but every visit rechecks attainability, deadline protection,
    and the 97% modeled capacity floor. Recent observed extra progress discounts
    unproductive rescues; it never fabricates additional acceptance probability.
    """
    adjusted = [list(row) for row in gains]
    for row, state, k in zip(adjusted, states, base):
        if state is not None:
            scale = state["recovery_scale"]
            for j in range(k + 1, len(row)):
                row[j] = row[k] + scale * (row[j] - row[k])
    targets, _ = requirements(adjusted, states, verify_ms, phase_ms, lanes,
                              reserve_cycles=1.)
    raw_targets, _ = requirements(gains, states, verify_ms, phase_ms, lanes)
    keep = list(base)
    original_gain = sum(row[k] for row, k in zip(gains, base))
    minimum_gain = (1 - MAX_RATE_LOSS) * original_gain
    gain = original_gain
    passed = score(adjusted, states, base, targets)
    locks, receivers = [], []
    for i, (row, state, k, target) in enumerate(zip(gains, states, base, targets)):
        floor = k
        if state is not None:
            if target is not None and k >= target:
                floor = max(1, k - 1, target)
            elif raw_targets[i] is None:
                floor = max(1, k - 1,
                            bisect_left(row, (1 - MAX_DONOR_LOSS) * row[k]))
            elif target is not None and target <= (max_tokens or len(row) - 1):
                receivers.append(i)
        locks.append(floor)

    tails = sorted((row[k] - row[k - 1], i)
                   for i, (row, k, floor) in enumerate(zip(gains, base, locks))
                   if k > floor)
    proposals = []
    for i in receivers:
        needed = targets[i] - base[i]
        available = [tail for tail in tails if tail[1] != i]
        if len(available) >= needed:
            cost = sum(p for p, _ in available[:needed])
            extra = adjusted[i][targets[i]] - gains[i][base[i]]
            weight = states[i]["decoded_tokens"] + states[i]["remaining_tokens"] + 1
            proposals.append((not states[i]["feedback_lease"], (cost - extra) / weight,
                              needed, i))

    selected = [False] * len(base)
    for _, _, needed, i in sorted(proposals):
        if sum(selected) >= FEEDBACK_RECEIVERS:
            break
        donors = [(p, j) for p, j in tails
                  if j != i and keep[j] > locks[j] and not selected[j]]
        if len(donors) < needed:
            continue
        donors = donors[:needed]
        revised_gain = (gain - sum(p for p, _ in donors)
                        + adjusted[i][targets[i]] - gains[i][base[i]])
        weight = states[i]["decoded_tokens"] + states[i]["remaining_tokens"] + 1
        if (revised_gain + 1e-10 < minimum_gain
                or (passed + weight) * revised_gain <= passed * gain):
            continue
        for _, donor in donors:
            keep[donor] -= 1
        keep[i] = targets[i]
        selected[i] = True
        gain, passed = revised_gain, passed + weight

    return keep, dict(
        base_keep=list(base), selected=selected,
        expected_extra=[max(0., row[k] - row[b])
                        for row, k, b in zip(gains, keep, base)],
        candidates=len(receivers),
    )


def observe_feedback(request, advance, keep, base, expected_extra, selected, boundary):
    """Pair actual work with its same-chain throughput-CUT counterfactual."""
    request["feedback_gain"] = 0.8 * request.get("feedback_gain", 0.)
    request["feedback_expected"] = 0.8 * request.get("feedback_expected", 0.)
    extra = max(0, advance - base) if keep > base else 0
    if keep > base:
        request["feedback_gain"] += extra
        request["feedback_expected"] += expected_extra
    lease = request.get("feedback_lease", 0) or FEEDBACK_LEASE_VISITS
    request["feedback_lease"] = lease - 1 if selected else 0
    lost = int(advance == keep) * boundary if keep < base else 0
    return extra, lost


def final_mean(row, keep, state, cycle):
    """Mean TPOT if this pace holds for all remaining output."""
    pace = row[min(max(keep, 1), len(row) - 1)]
    total = state["decoded_tokens"] + state["remaining_tokens"]
    if pace <= 0 or total <= 0:
        return float("inf")
    return (state["elapsed_ms"]
            + state["remaining_tokens"] / pace * cycle) / total


def pass_floor(row, state, cycle):
    """Lowest keep that clears the deadline; 1 means no prefix can pass."""
    if state is None:
        return 1
    limit = (1 - RESCUE_PASS_MARGIN) * state["slo_ms"]
    for k in range(1, len(row)):
        if final_mean(row, k, state, cycle) <= limit:
            return k
    return 1


def _rescue_priority(row, state, keep, extra):
    """Passing tokens bought per position spent on the rescue."""
    pace = row[min(keep + extra, len(row) - 1)]
    price = extra * state["remaining_tokens"] / max(pace, 1e-9)
    return (state["decoded_tokens"] + state["remaining_tokens"]) / max(price, 1e-9)


def _hold_plans(gains, states, base, targets, raw_targets, cycles, reserve,
                max_extra, max_tokens):
    """Keep live plans funded, release the ones that stopped needing help."""
    plans, released, abandoned, released_ids = {}, 0, 0, set()
    for i, (row, state, k, target, raw, cycle) in enumerate(zip(
            gains, states, base, targets, raw_targets, cycles)):
        plan = state["rescue"] if state is not None else None
        if plan is None:
            continue
        if plan.extra <= 0:                       # cooldown, not an active plan
            plan.cooldown -= 1
            if plan.cooldown > 0:
                plans[i] = plan
            else:
                released += 1
            continue
        if final_mean(row, k, state, cycle) <= (
                (1 - RESCUE_PASS_MARGIN) * state["slo_ms"]):
            released += 1                    # baseline keep alone now passes
            plan.extra, plan.cooldown = 0, RESCUE_COOLDOWN_VISITS
            plans[i] = plan
            released_ids.add(i)
            continue
        if target is None or target <= k:
            released += 1
            if target is None:
                abandoned += 1
            released_ids.add(i)
            continue
        total = state["decoded_tokens"] + state["remaining_tokens"]
        if (target - k > max_extra or raw is None
                or state["remaining_tokens"] < RESCUE_RUNWAY * total
                or plan.miss_ct >= RESCUE_MISS_LIMIT
                or (max_tokens and target > max_tokens)):
            abandoned += 1
            plan.extra, plan.cooldown = 0, RESCUE_COOLDOWN_VISITS
            plans[i] = plan
            continue
        plan.extra = target - k
        plan.priority = _rescue_priority(row, state, k, plan.extra)
        plans[i] = plan
    active = [i for i, plan in plans.items() if plan.extra > 0]
    while active and sum(plans[i].extra for i in active) > reserve:
        drop = min(active, key=lambda i: (plans[i].priority, i))
        active.remove(drop)
        del plans[drop]
        released += 1
        released_ids.add(drop)
    return plans, dict(released=released, abandoned=abandoned,
                       released_ids=released_ids)


def _admit_plans(gains, states, base, targets, raw_targets, plans,
                 reserve, max_rescue, max_extra, max_tokens, skip):
    """Admit the rescues that buy the most passing tokens per held position."""
    used = sum(plan.extra for plan in plans.values())
    active = sum(plan.extra > 0 for plan in plans.values())
    candidates = []
    for i, (row, state, k, target, raw) in enumerate(
            zip(gains, states, base, targets, raw_targets)):
        if state is None or i in plans or i in skip or target is None or raw is None:
            continue
        extra = target - k
        remaining = state["remaining_tokens"]
        total = state["decoded_tokens"] + remaining
        if (extra < 1 or extra > max_extra or raw <= k
                or remaining < RESCUE_RUNWAY * total
                or (max_tokens and target > max_tokens)):
            continue
        pace = row[min(target, len(row) - 1)]
        price = extra * remaining / max(pace, 1e-9)
        candidates.append((total / max(price, 1e-9), i, extra, target))
    admitted = 0
    for priority, i, extra, target in sorted(
            candidates, key=lambda item: (-item[0], item[1])):
        if active >= max_rescue or used + extra > reserve:
            continue
        row = gains[i]
        plans[i] = RescuePlan(
            extra=extra, priority=priority,
            s_hat=max(0.05, row[target] - row[base[i]]))
        used += extra
        active += 1
        admitted += 1
    return admitted, len(candidates)


def _trim_tail(keep, gains, states, cycles, need, protected):
    """Fund the reserve from tail positions no request needs to keep passing."""
    if need <= 0:
        return 0, 0.
    floors = [pass_floor(row, state, cycle)
              for row, state, cycle in zip(gains, states, cycles)]
    heap = [(gains[i][k] - gains[i][k - 1], floors[i] > 1, i)
            for i, k in enumerate(keep)
            if i not in protected and states[i] is not None and k > floors[i]]
    heapify(heap)
    dropped, loss = 0, 0.
    while dropped < need and heap:
        marginal, _, i = heappop(heap)
        keep[i] -= 1
        dropped += 1
        loss += marginal
        k = keep[i]
        if k > floors[i]:
            heappush(heap, (gains[i][k] - gains[i][k - 1], floors[i] > 1, i))
    return dropped, loss


def allocate_goodput(gains, states, base, verify_ms, phase_ms, lanes, max_tokens=0,
                     *, reserve_ratio=0.02, max_rescue=8,
                     max_extra=RESCUE_MAX_EXTRA):
    """Trade a slice of the throughput tail for requests near the deadline.

    Positions are conserved every step. An admitted request keeps its extra
    positions on every visit until its baseline keep alone clears the deadline,
    becomes hopeless, or misses the modeled gain three times.
    """
    targets, cycles = requirements(gains, states, verify_ms, phase_ms, lanes,
                                   reserve_cycles=1.)
    raw_targets, _ = requirements(gains, states, verify_ms, phase_ms, lanes)
    reserve = max(0, int(reserve_ratio * sum(base)))
    plans, updates = _hold_plans(gains, states, base, targets, raw_targets,
                                 cycles, reserve, max_extra, max_tokens)
    admitted, candidates = _admit_plans(
        gains, states, base, targets, raw_targets, plans, reserve,
        max_rescue, max_extra, max_tokens, updates["released_ids"])
    while True:
        protected = [i for i, plan in plans.items() if plan.extra > 0]
        need = sum(plans[i].extra for i in protected)
        keep = list(base)
        trimmed, loss = _trim_tail(keep, gains, states, cycles, need,
                                   set(protected))
        if trimmed >= need or not protected:
            break
        # Not enough safe tail to fund this many plans: drop the weakest.
        drop = min(protected, key=lambda i: (plans[i].priority, i))
        del plans[drop]
        updates["released"] += 1
    for i in protected:
        keep[i] = min(len(gains[i]) - 1, base[i] + plans[i].extra)
        plans[i].visits += 1
        plans[i].spent_positions += plans[i].extra
    return keep, dict(
        base_keep=list(base),
        selected=[i in protected for i in range(len(base))],
        expected_extra=[gains[i][keep[i]] - gains[i][base[i]]
                        if i in protected else 0. for i in range(len(base))],
        plans=[plans.get(i) for i in range(len(base))],
        positions=need,
        donor_loss=loss,
        candidates=candidates,
        admitted=admitted,
        released=updates["released"],
        abandoned=updates["abandoned"],
        unspent=max(0, reserve - need),
    )


def observe_goodput(request, advance, keep, base, expected_extra, selected):
    """Score one planned visit against the same-chain no-rescue counterfactual."""
    plan = request.get("rescue")
    if plan is None or not selected:
        return 0.
    extra = max(0., advance - base) if keep > base else 0.
    plan.s_hat = 0.8 * plan.s_hat + 0.2 * extra
    plan.miss_ct = (0 if plan.s_hat >= 0.5 * expected_extra
                    else plan.miss_ct + 1)
    return extra


def allocate_greedy(gains, states, keep, targets, minimum_gain, max_tokens=0):
    """Buy attainable SLO prefixes cheaply, preserving modeled service capacity.

    Start from throughput CUT. Protect its predicted passes and at least 90% of
    every donor's expected progress. A transfer must complete a recipient's
    target and retain the global throughput floor; partial failed rescues never
    consume positions. max_tokens caps only extra SLO allocation.
    """
    keep = list(keep)
    gain = sum(row[k] for row, k in zip(gains, keep))
    passed = score(gains, states, keep, targets)
    locks, receivers = [], []
    for i, (row, k, target) in enumerate(zip(gains, keep, targets)):
        floor = max(1, bisect_left(row, (1 - MAX_DONOR_LOSS) * row[k]))
        if target is not None and k >= target:
            floor = max(floor, target)
        locks.append(floor)
        if target is not None and k < target <= (max_tokens or len(row) - 1):
            receivers.append(i)
    if not receivers:
        return keep, gain

    # Tail probabilities rise as a donor is shortened, so sorted removable tails
    # provide the cheapest prefix-legal donation order for the initial ranking.
    tails = sorted((row[d + 1] - row[d], -d, i)
                   for i, (row, k, floor) in enumerate(zip(gains, keep, locks))
                   for d in range(floor, k))
    proposals = []
    for i in receivers:
        needed = targets[i] - keep[i]
        donated, cost = 0, 0.
        for probability, _, donor in tails:
            if donor != i:
                donated += 1
                cost += probability
                if donated == needed:
                    break
        if donated == needed:
            loss = cost - (gains[i][targets[i]] - gains[i][keep[i]])
            state = states[i]
            weight = state["decoded_tokens"] + state["remaining_tokens"] + 1
            proposals.append((loss / weight, needed, i))

    for _, _, i in sorted(proposals):
        target = targets[i]
        needed = target - keep[i]
        trial = list(keep)
        heap = [(row[k] - row[k - 1], j) for j, (row, k, floor)
                in enumerate(zip(gains, trial, locks)) if j != i and k > floor]
        heapify(heap)
        loss = 0.
        for _ in range(needed):
            if not heap:
                break
            probability, donor = heappop(heap)
            loss += probability
            trial[donor] -= 1
            k = trial[donor]
            if k > locks[donor]:
                heappush(heap, (gains[donor][k] - gains[donor][k - 1], donor))
        else:
            revised_gain = gain - loss + gains[i][target] - gains[i][keep[i]]
            state = states[i]
            weight = state["decoded_tokens"] + state["remaining_tokens"] + 1
            if (revised_gain + 1e-10 >= minimum_gain
                    and (passed + weight) * revised_gain > passed * gain):
                trial[i] = target
                keep, gain = trial, revised_gain
                passed += weight
                locks[i] = target
    return keep, gain


def score(gains, states, keep, targets):
    """Predicted passing output tokens; fixed-length benchmarks weight equally."""
    return sum(state["decoded_tokens"] + state["remaining_tokens"] + 1
               for state, k, target in zip(states, keep, targets)
               if state is not None and target is not None and k >= target)


def allocate_adaserve(ranked, gains, states, budget, verify_ms, max_tokens=0):
    """AdaServe Algorithm 2, specialized to prefix-closed chain proposals.

    Follow the pinned artifact's prune_token_tree/add_tokens_toward_slo:
    apply its 1.1 latency correction, cap A before sorting, reserve one root per
    request, limit *additional* SLO
    nodes to floor(1.2 B/n), and stop SLO growth below path probability .04.
    The remaining budget uses global path-probability order, stopping below
    .02 at a 32-position remaining-budget boundary, as in the artifact.

    Drafting has finished: elapsed_ms already includes draft/peer waits. Add
    only the remaining verification latency. Both keep and max_tokens include
    the anchor; a positive max_tokens is an additional SLO-phase cap. It never
    clips nodes selected by the throughput phase. B and n refer to this verify
    batch (one lane for TBO), not the client concurrency or a peer's budget.
    The artifact's cap uses its combined prefill/verify engine capacity; this
    decode-only adaptation uses the available verification budget B instead.
    """
    if len(states) != len(gains) or budget < len(gains):
        raise ValueError("AdaServe requires matching states and one root per request")
    if not gains:
        return []
    keep = [1] * len(gains)
    remaining = budget - len(keep)
    extra_cap = 6 * budget // (5 * len(gains))
    probabilities = {(i, depth): -negative for negative, depth, i in ranked}
    required = {
        i: min(len(gains[i]) - 1,
               max(1., ADASERVE_CORRECTION_FACTOR
                   * (s["elapsed_ms"] + verify_ms) / s["slo_ms"]
                   - s["decoded_tokens"]))
        for i, s in enumerate(states) if s is not None
    }
    # The artifact sorts capped (A, request_index) pairs in descending order.
    for i in sorted(required, key=lambda i: (required[i], i), reverse=True):
        cap = min(len(gains[i]) - 1, 1 + extra_cap)
        if max_tokens:
            cap = min(cap, max_tokens)
        while remaining and keep[i] < cap and gains[i][keep[i]] < required[i]:
            if probabilities[i, keep[i]] < .04:
                break
            keep[i] += 1
            remaining -= 1

    # Ranking is prefix-closed; skip nodes already chosen in the SLO phase.
    for negative, depth, i in ranked:
        if not remaining:
            break
        if depth == keep[i]:
            if -negative < .02 and remaining % 32 == 0:
                break
            keep[i] += 1
            remaining -= 1
    return keep
