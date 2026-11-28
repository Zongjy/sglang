"""Names shared by benchmark plans, saved comparisons and plot legends."""

SWITCHES = ("draft-cut", "async_overlap")
VERIFY_CUT_POLICIES = ("verify-cut", "verify-cut-adaserve", "verify-cut-greedy",
                       "verify-cut-feedback", "verify-cut-goodput")


def canonical_part(part):
    for old in ("draft_probe", "draft-probe", "draft_cut", "verify_cut", "cut"):
        if part == old or part.startswith(old + "-"):
            replacement = "verify-cut" if old in ("verify_cut", "cut") else "draft-cut"
            return replacement + part[len(old):]
    return part


def switch_mode(label, switch):
    parts = [canonical_part(part) for part in label.split("+")]
    switch = canonical_part(switch)
    if switch in parts or switch + "-on" in parts:
        return "on"
    if switch + "-off" in parts:
        return "off"
    return None


def canonical_label(label):
    """Accept older saved labels and explicit off/on spellings."""
    aliases = {s + "-on": s for s in SWITCHES}
    off = {s + "-off" for s in SWITCHES}
    parts = [aliases.get(p, p) for p in map(canonical_part, label.split("+")) if p not in off]
    if "async_overlap" in parts and "draft-cut" in parts:
        parts.remove("async_overlap")
        parts.append("async_overlap")
    return "+".join(parts)


def legacy_label(label):
    """Find historical files when a saved label has already been normalized."""
    return "+".join(
        "cut" + p[len("verify-cut"):] if p == "verify-cut" or p.startswith("verify-cut-")
        else "draft_probe" if p == "draft-cut" else p
        for p in canonical_label(label).split("+")
    )


def legend_label(label):
    parts = canonical_label(label).split("+")
    vc = next((p for p in parts if p == "verify-cut" or p.startswith("verify-cut-")), None)
    if "draft-cut" in parts and vc:
        parts.remove("draft-cut")
        parts.insert(parts.index(vc), "draft-cut")
    short = {"draft-cut": "dc", "async_overlap": "async"}
    if vc:
        short[vc] = "vc" + vc[len("verify-cut"):]
    return "+".join(short.get(part, part) for part in parts)


def canonical_fields(row):
    """Normalize historical result fields for reports without changing wall-time data."""
    result = dict(row)
    fields = {
        "draft_probe": "draft_cut",
        "draft_probe_probe_steps": "draft_cut_active_steps",
        "cut_objective": "verify_cut_objective",
        "cut_policy": "verify_cut_policy",
        "dcut": "verify_cut",
        "speedup_vs_cut": "speedup_vs_verify_cut",
        "speedup_vs_async_overlap_off": "speedup_vs_async_off",
        "speedup_vs_draft_probe_off": "speedup_vs_draft_cut_off",
        "speedup_vs_draft_probe_eager": "speedup_vs_draft_cut_eager",
        "dcut_keep_ratio": "verify_cut_keep_ratio",
        "mean_dcut_keep_ratio": "mean_verify_cut_keep_ratio",
        "weighted_dcut_keep_ratio": "weighted_verify_cut_keep_ratio",
    }
    for key in row:
        target = fields.get(key, key.replace("draft_probe_", "draft_cut_", 1)
                            if key.startswith("draft_probe_") else key)
        if target != key:
            result.setdefault(target, result.pop(key))
    counts = result.get("draft_cut_counts")
    if isinstance(counts, dict) and "probe_steps" in counts:
        counts = dict(counts)
        counts.setdefault("active_steps", counts.pop("probe_steps"))
        result["draft_cut_counts"] = counts
    return result
