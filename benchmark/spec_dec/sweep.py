"""What the benchmark measures: dataset preparation, the method table, point layout.

A point is one (dataset, method, concurrency) measurement. Points are stored at
<root>/<dataset>/<method>/c<c>_qps<q>_n<n>/, where q and n are two of the client
load-point fields (max_concurrency, request_rate_rps, num_requests): q is the
offered request rate, max(1, c // 4), and n the request count, 4 * c.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import msgspec

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]

DATASETS = dict(
    swebench="swebench.jsonl",
    livecodebench="livecodebench.jsonl",
    arena="arena.jsonl",
    sharegpt="sharegpt.jsonl",
    cnn="CNNDM.jsonl",
    math500="math500.jsonl",
    humaneval="humaneval.jsonl",
    alpaca="alpaca.jsonl",
)

# Fixed-length decode, as in SBO-spectre (arXiv:2605.08151 E.1): every request emits
# exactly max_tokens tokens, so all methods run the same number of decode steps.
IGNORE_EOS = True

FAMILIES = (
    "ar",
    "standalone",
    "eagle3",
    "dflash",
    "dflash-cut",
    "dspark",
    "dspark-cut",
    "dflash-tbo",
    "dspark-tbo",
    "dflash-tbo-cut",
    "dflash-tbo-cut-online",
    "dflash-cut-online",
    "dflash-cut-adaserve",
    "dflash-cut-greedy",
    "dflash-cut-feedback",
    "dflash-cut-goodput",
    "dflash-cut-online-adaserve",
    "dflash-cut-online-greedy",
    "dflash-cut-online-goodput",
    "dflash-tbo-cut-adaserve",
    "dflash-tbo-cut-greedy",
    "dflash-tbo-cut-feedback",
    "dflash-tbo-cut-goodput",
    "dflash-tbo-cut-online-adaserve",
    "dflash-tbo-cut-online-greedy",
    "dflash-tbo-cut-online-goodput",
    "dspark-tbo-cut-adaserve",
    "dspark-tbo-cut-greedy",
    "dspark-tbo-cut-feedback",
    "dspark-tbo-cut-goodput",
    "dspark-tbo-cut",
    "dflash-tree",
    "dspark-tree",
    "dflash-tree-cut",
    "dspark-tree-cut",
    "dflash-tree-tbo",
    "dspark-tree-tbo",
    "dflash-tree-tbo-cut",
    "dspark-tree-tbo-cut",
    "sbo_suffix",
    "sbo_spectre-standalone",
    "sbo_spectre-eagle3",
)
# Explicit serial names leave native DFlash independent of the draft host.
FAMILIES += tuple(name.replace("dflash", "dflash-serial", 1) for name in FAMILIES
                  if name == "dflash" or name.startswith("dflash-cut"))

_PLAIN_STEMS = {
    "ar": "AR",
    "standalone": "Standalone",
    "eagle3": "EAGLE3",
    "dflash": "dflash",
    "dflash-cut": "dflash+cut",
    "dspark": "dspark",
    "dspark-cut": "dspark+cut",
}


class Method(msgspec.Struct, frozen=True, kw_only=True):
    """One measured configuration: a unique label plus the flags that distinguish it.

    `engine` picks the launch template; `execution_mode` picks the PSD pipeline
    (None for the sglang engine); `args` and `env` are the remaining fragments.
    """

    name: str
    engine: Literal["sglang", "psd"]
    execution_mode: str | None = None
    draft_algorithm: str = "dflash"
    draft_model: str | None = None
    draft_tokens: int | None = None
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()


class MethodOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Global knobs the method table reads; everything else is decided per family."""

    standalone_draft_tokens: int = 4
    remote_draft: bool = False
    eagle3_draft_tokens: int = 4
    standalone_model: str = "Qwen/Qwen3-0.6B"
    eagle3_model: str = "AngelSlim/Qwen3-8B_eagle3"
    # DeepSpec block7 checkpoints use draft positions 1..7 plus an anchor.
    dflash_draft_tokens: int = 8
    dflash_model: str = "deepseek-ai/dflash_qwen3_8b_block7"
    psd_dflash_backend: str | None = None
    dflash_sps_table: Path | None = None
    dflash_online_calibration: bool = False
    tbo_cut_objective: str | None = None
    target_kv_offload_fraction: float = 0.
    slo_max_tokens: int = 0
    slo_reserve_ratio: float = 0.02
    slo_rescue_max: int = 8
    slo_rescue_extra: int = 2
    cut_metrics: bool = False
    dspark_draft_tokens: int = 8
    dspark_model: str = "deepseek-ai/dspark_qwen3_8b_block7"
    dspark_sps_table: Path | None = None
    dspark_confidence_sts: Path | None = None
    tree_budgets: tuple[int, ...] = (8, 16, 32)
    tree_branch_cap: int = 4
    tree_policy: str = "best-first"
    tree_cut_policy: str = "uniform-prefix"
    tree_calibration_a: float = 1.0
    tree_calibration_b: float = 0.0
    tree_build_cuda_graph: bool = False
    dflash_tree_cost_table: Path | None = None
    dspark_tree_cost_table: Path | None = None
    target_model: str = "Qwen/Qwen3-8B"
    target_tp: int = 2


def _prompts(path, conversation_only=False):
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if conversation_only and row.get("category") != "conversation":
                continue
            turns = row.get("turns") or []
            if isinstance(row.get("rendered_prompt"), str) and row["rendered_prompt"].strip():
                rows.append(row)
            elif row.get("messages") or (turns and isinstance(turns[0], str) and turns[0].strip()):
                rows.append(row)
    if not rows:
        raise ValueError(f"no usable prompts in {path}")
    return rows


def prepare(name, source, destination, count, *, dry_run=False, warmup_count=0):
    """Reserve the final source rows for warmup before cycling measured prompts."""
    rows = _prompts(source, conversation_only=name == "sharegpt")
    measured_count = count - warmup_count
    if measured_count < 1 or not 0 <= warmup_count < len(rows):
        raise ValueError(f"{name}: need measured prompts and {warmup_count} separate warmup prompts")
    pool = rows[:-warmup_count] if warmup_count else rows
    if name == "sharegpt":
        if len(pool) < measured_count:
            raise ValueError(f"ShareGPT needs {count} prompts, found {len(rows)}")
    print(
        f"{name}: {measured_count} measured requests from {len(pool)} prompts; "
        f"{warmup_count} held-out warmup prompts",
        flush=True,
    )
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        prepared = []
        for i in range(count):
            index = i % len(pool) if i < measured_count else len(pool) + i - measured_count
            row = {**rows[index], "category": "conversation",
                   "source_dataset": rows[index].get("source_dataset", name),
                   "source_index": rows[index].get("source_index", index),
                   "is_warmup": i >= measured_count}
            prepared.append(json.dumps(row, ensure_ascii=False) + "\n")
        content = "".join(prepared)
        if destination.exists() and destination.read_text() != content:
            raise ValueError(f"Dataset changed at {destination}; use a new output root")
        destination.write_text(content)
    return destination


def _draft_tokens(family, options):
    if family == "ar":
        return 0
    if family in ("standalone", "sbo_spectre-standalone"):
        return options.standalone_draft_tokens
    if family in ("eagle3", "sbo_spectre-eagle3"):
        return options.eagle3_draft_tokens
    if family.startswith("dflash") or family == "sbo_suffix":
        return options.dflash_draft_tokens
    if family.startswith("dspark"):
        return options.dspark_draft_tokens
    raise ValueError(f"unknown method family: {family}")


def _sps_table(table, family, flag):
    if table is None:
        raise ValueError(
            f"{family} requires {flag} profiled for this target and draft checkpoint"
        )
    if not table.is_file():
        raise ValueError(f"{family} SPS table does not exist or is not a file: {table}")
    return str(table.resolve())


def _sglang_args(family, options):
    """Both DeepSpec drafters share DSPARK; their compact planners differ."""
    if family == "ar":
        return ()
    tokens = _draft_tokens(family, options)
    if family in ("standalone", "eagle3"):
        draft_model = (
            options.standalone_model if family == "standalone" else options.eagle3_model
        )
        return (
            "--speculative-algorithm",
            family.upper(),
            "--speculative-draft-model-path",
            draft_model,
            "--speculative-num-steps",
            str(tokens - 1),
            "--speculative-num-draft-tokens",
            str(tokens),
            "--speculative-eagle-topk",
            "1",
        )
    algorithm = "dflash" if family in ("dflash", "dflash-cut") else "dspark"
    if tokens < 2:
        raise ValueError(
            f"--{algorithm}-draft-tokens must be >= 2 (draft positions + anchor)"
        )
    draft_model = (
        options.dflash_model if algorithm == "dflash" else options.dspark_model
    )
    args = (
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        draft_model,
        "--speculative-dspark-block-size",
        str(tokens - 1),
        "--speculative-num-draft-tokens",
        str(tokens),
    )
    if options.cut_metrics and family in ("dflash-cut", "dspark-cut"):
        args += ("--speculative-cut-metrics",)
    if family == "dflash-cut":
        args += (
            "--speculative-dflash-dcut-mode",
            "auto",
            "--speculative-dflash-dcut-sps-table-path",
            _sps_table(options.dflash_sps_table, family, "--dflash-sps-table"),
        )
        if options.dflash_online_calibration:
            args += ("--speculative-dflash-dcut-online-calibration",)
    elif family == "dspark-cut":
        args += (
            "--speculative-dspark-sps-table-path",
            _sps_table(options.dspark_sps_table, family, "--dspark-sps-table"),
        )
        if options.dspark_confidence_sts is not None:
            sts = options.dspark_confidence_sts
            if not sts.is_file():
                raise ValueError(
                    f"DSpark confidence STS table does not exist or is not a file: {sts}"
                )
            args += ("--speculative-dspark-confidence-sts-path", str(sts.resolve()))
    return args


def _tree_methods(family, options):
    """Expand root-inclusive tree budgets into distinct, resumable points."""
    model_kind = family.split("-", 1)[0]
    remote = "-tbo" in family
    cut = family.endswith("-cut")
    tokens = _draft_tokens(family, options)
    model = options.dflash_model if model_kind == "dflash" else options.dspark_model
    if not options.tree_budgets or len(set(options.tree_budgets)) != len(
        options.tree_budgets
    ):
        raise ValueError("tree budgets must be nonempty and unique")
    if any(budget < 2 for budget in options.tree_budgets):
        raise ValueError("tree budgets include the root and must be >= 2")
    if any(budget < tokens for budget in options.tree_budgets):
        raise ValueError(
            "native proposal tree budgets must cover draft depth + anchor; "
            "use the profiler's fixed verify cap to measure smaller verification windows"
        )
    if options.tree_branch_cap < 1 or options.tree_policy not in (
        "best-first",
        "chain-preserving",
    ):
        raise ValueError("invalid tree branch cap or policy")
    if options.tree_cut_policy not in ("uniform-prefix", "global"):
        raise ValueError("invalid tree cut policy")
    if options.tree_cut_policy == "global" and not (remote and cut):
        raise ValueError(
            "global tree cut policy is only supported by PSD tree-cut methods"
        )
    table_path = None
    if cut and not remote:
        table = (
            options.dflash_tree_cost_table
            if model_kind == "dflash"
            else options.dspark_tree_cost_table
        )
        table_path = _tree_cost_table(table, family, options, model, tokens)
    for budget in options.tree_budgets:
        label = f"{model_kind}+tree{budget}+{options.tree_policy}+k{options.tree_branch_cap}+verifygraph"
        if options.tree_build_cuda_graph:
            label += "+buildgraph"
        if options.tree_calibration_a != 1.0 or options.tree_calibration_b != 0.0:
            label += (
                f"+cal{options.tree_calibration_a:g}_{options.tree_calibration_b:g}"
            )
        label += ("+tbo" if remote else "") + ("+cut" if cut else "")
        if options.tree_cut_policy == "global":
            label += "+global"
        prefix = "--tree-" if remote else "--speculative-tree-"
        tree_args = (
            prefix + "budget",
            str(budget),
            prefix + "branch-cap",
            str(options.tree_branch_cap),
            prefix + "policy",
            options.tree_policy,
            prefix + "calibration-a",
            str(options.tree_calibration_a),
            prefix + "calibration-b",
            str(options.tree_calibration_b),
        )
        if options.tree_build_cuda_graph:
            tree_args += (prefix + "build-cuda-graph",)
        if remote:
            args = tree_args + (
                "--dcut",
                "auto" if cut else "off",
                "--tree-cut-policy",
                options.tree_cut_policy,
            )
        else:
            args = (
                _sglang_args(model_kind, options)
                + tree_args
                + (
                    "--speculative-tree-cut-mode",
                    "auto" if cut else "off",
                    "--attention-backend",
                    "flashinfer",
                )
            )
            if table_path:
                args += ("--speculative-tree-cost-table-path", table_path)
        yield Method(
            name=label,
            engine="psd" if remote else "sglang",
            execution_mode="psd_tbo" if remote else None,
            draft_algorithm="dspark",
            draft_model=model,
            draft_tokens=tokens,
            # Tree verification owns its physical cap and ancestor mask; this
            # chain-only layout setting also satisfies the DFlash planner guard.
            args=args,
            env=() if remote else (("SGLANG_RAGGED_VERIFY_MODE", "static"),),
        )


def _tree_cost_table(table, family, options, draft_model, tokens):
    """Tree profiles are a separate schema; chain SPS tables are never reused."""
    if table is None or not table.is_file():
        raise ValueError(
            f"{family} requires a tree cost table; use --{family.split('-')[0]}-tree-cost-table"
        )
    from sglang.srt.speculative.block_tree_cost import load_tree_cost_table

    expected = {
        "model": options.target_model,
        "draft_model": draft_model,
        "gamma": tokens - 1,
        "target_tp": options.target_tp,
        "executor": "native",
        "policy": options.tree_policy,
        "branch_cap": options.tree_branch_cap,
        "calibration_a": options.tree_calibration_a,
        "calibration_b": options.tree_calibration_b,
        "backend": "flashinfer",
        "root_inclusive": True,
        "tree_build_cuda_graph": options.tree_build_cuda_graph,
        "target_verify": "custom_mask_cuda_graph_v1",
    }
    for budget in options.tree_budgets:
        load_tree_cost_table(
            table, expected_metadata={**expected, "tree_budget": budget}
        )
    return str(table.resolve())


CUT_POLICIES = ("cut", "cut-adaserve", "cut-greedy", "cut-feedback", "cut-goodput")
SLO_CUT_POLICIES = ("cut-adaserve", "cut-greedy", "cut-feedback", "cut-goodput")


def cut_family(name):
    for policy in CUT_POLICIES[1:]:
        suffix = "-" + policy.removeprefix("cut-")
        if name.endswith(suffix):
            return name.removesuffix(suffix), policy
    return name, "cut"


def _method(family, options):
    family, policy = cut_family(family)
    explicit_online = family in ("dflash-cut-online", "dflash-serial-cut-online", "dflash-tbo-cut-online")
    if explicit_online:
        family = family.removesuffix("-online")
    serial = family.startswith("dflash-serial") or (
        options.remote_draft and family in ("dflash", "dflash-cut"))
    if family in ("dflash-tbo", "dspark-tbo", "dflash-tbo-cut", "dspark-tbo-cut") or serial:
        model_kind = family.split("-", 1)[0]
        tokens = _draft_tokens(family, options)
        if tokens < 2:
            raise ValueError(
                f"--{model_kind}-draft-tokens must be >= 2 (draft positions + anchor)"
            )
        online = policy == "cut-feedback" or (explicit_online or options.dflash_online_calibration) and family in (
            "dflash-tbo-cut", "dflash-cut", "dflash-serial-cut"
        )
        period = family in (
            "dflash-tbo-cut", "dspark-tbo-cut"
        )
        return Method(
            name=(family.removesuffix("-cut").replace("-", "+")
                  + ("+" + policy) if family.endswith("-cut")
                  else family.replace("-", "+")) + ("-online" if online and policy != "cut-feedback" else ""),
            engine="psd",
            execution_mode="psd_serial" if serial else "psd_tbo",
            # Preserve the unified DeepSpec default; original z-lab DFlash
            # checkpoints can explicitly request their anchor-input executor.
            draft_algorithm=(options.psd_dflash_backend or "dspark")
                if model_kind == "dflash" else "dspark",
            draft_model=(
                options.dflash_model if model_kind == "dflash" else options.dspark_model
            ),
            draft_tokens=tokens,
            args=("--dcut", "auto" if family.endswith("-cut") else "off")
                 + (("--target-kv-offload-fraction", str(options.target_kv_offload_fraction))
                    if options.target_kv_offload_fraction and not serial else ())
                 + (("--online-calibration",) if online else ())
                 + (("--tbo-cut-objective", "period") if period else ())
                 + (("--cut-policy", policy, "--slo-max-tokens", str(options.slo_max_tokens)) if policy != "cut" else ())
                 + (("--slo-reserve-ratio", str(options.slo_reserve_ratio),
                     "--slo-rescue-max", str(options.slo_rescue_max),
                     "--slo-rescue-extra", str(options.slo_rescue_extra))
                    if policy == "cut-goodput" else ()),
        )
    if policy != "cut":
        raise ValueError("SLO CUT requires a serial or TBO method")
    if explicit_online:
        options = msgspec.structs.replace(options, dflash_online_calibration=True)
    if family == "sbo_suffix":
        # SBO-suffix owns its auto cut and per-step cap; the worker rejects other modes.
        return Method(
            name="DFlash+SBO-suffix+Cut-auto",
            engine="psd",
            execution_mode="sbo_suffix",
            draft_algorithm="dflash",
            draft_model=options.dflash_model,
            draft_tokens=_draft_tokens(family, options),
            args=("--dcut", "auto"),
        )
    if family in ("sbo_spectre-standalone", "sbo_spectre-eagle3"):
        algorithm = family.removeprefix("sbo_spectre-")
        return Method(
            name=(
                "Standalone+SBO-spectre"
                if algorithm == "standalone"
                else "EAGLE3+SBO-spectre"
            ),
            engine="psd",
            execution_mode="sbo_spectre",
            draft_algorithm=algorithm,
            draft_model=(
                options.standalone_model
                if algorithm == "standalone"
                else options.eagle3_model
            ),
            draft_tokens=_draft_tokens(family, options),
            args=("--dcut", "off"),
        )
    if family in _PLAIN_STEMS:
        if family in ("dflash", "dflash-cut"):
            algorithm, draft_model = "dflash", options.dflash_model
        elif family in ("dspark", "dspark-cut"):
            algorithm, draft_model = "dspark", options.dspark_model
        else:
            algorithm, draft_model = family, None
        return Method(
            name=_PLAIN_STEMS[family]
            + (
                "-online"
                if family == "dflash-cut" and options.dflash_online_calibration
                else ""
            ),
            engine="sglang",
            draft_algorithm=algorithm,
            draft_model=draft_model,
            draft_tokens=_draft_tokens(family, options),
            args=_sglang_args(family, options),
            env=(
                (
                    "SGLANG_RAGGED_VERIFY_MODE",
                    "compact" if family.endswith("-cut") else "static",
                ),
            ),
        )
    raise ValueError(f"unknown method family: {family}")


def select_cut_policy(names, policy):
    """Expand only selected chain CUT methods; keep AR/non-CUT methods once."""
    if policy is None:
        return tuple(names)
    selected = []
    for name in names:
        base, _ = cut_family(name)
        if base.removesuffix("-online") in ("dflash-cut", "dflash-serial-cut", "dflash-tbo-cut", "dspark-tbo-cut"):
            variants = tuple(base if variant == "cut" else
                             (base.removesuffix("-online") if variant == "cut-feedback" else base)
                             + "-" + variant.removeprefix("cut-")
                             for variant in (CUT_POLICIES if policy == "all" else (policy,)))
        elif "cut" in name.split("-") and policy != "cut":
            raise ValueError("SLO policies support DFlash chain CUT and DSpark TBO CUT")
        else:
            variants = (name,)
        for variant in variants:
            if variant not in selected:
                selected.append(variant)
    return tuple(selected)


def methods(names, options):
    """Build one Method per family, rejecting obsolete names and duplicate labels."""
    base_names = {cut_family(name)[0].removesuffix("-online") for name in names}
    if options.dflash_online_calibration and not base_names.intersection(
        {"dflash-cut", "dflash-serial-cut", "dflash-tbo-cut"}
    ):
        raise ValueError("--dflash-online-calibration requires a DFlash chain CUT method")
    if options.tbo_cut_objective not in (None, "period"):
        raise ValueError("TBO CUT now uses the period objective; overlap is retired")
    if options.tbo_cut_objective == "period" and not base_names.intersection(
        {"dflash-tbo-cut", "dspark-tbo-cut"}
    ):
        raise ValueError("--tbo-cut-objective period requires a remote chain TBO CUT method")
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown method family: {', '.join(unknown)}")
    table = []
    for family in names:
        if "-tree" in family:
            table.extend(_tree_methods(family, options))
        else:
            table.append(_method(family, options))
    labels = [method.name for method in table]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate method labels: {sorted(labels)}")
    return table


def points(methods, datasets, concurrencies):
    for dataset in datasets:
        for method in methods:
            for concurrency in concurrencies:
                yield dataset, method, concurrency


@dataclass(frozen=True)
class LoadPoint:
    max_concurrency: int
    request_rate_rps: float
    num_requests: int


def _shape(concurrency):
    """max_concurrency, request_rate_rps, num_requests for one concurrency level.

    SBO-spectre (arXiv:2605.08151 E.1) offers a quarter of the batch size as the
    request rate and issues 4x as many samples; the concurrency ladder is this
    repo's.
    """
    return concurrency, max(1, concurrency // 4), 4 * concurrency


def request_count(concurrency):
    """How many requests one point issues; sizes the dataset the client reads."""
    return _shape(concurrency)[2]


def load_point(concurrency, point=None):
    """The client's --load-points field; `tag` is its filename spelling."""
    point = point or LoadPoint(*_shape(concurrency))
    return f"{point.max_concurrency}:{point.request_rate_rps:g}:{point.num_requests}"


def tag(concurrency, point=None):
    point = point or LoadPoint(*_shape(concurrency))
    return f"c{point.max_concurrency}_qps{point.request_rate_rps:g}_n{point.num_requests}"


def point_dir(root, dataset, method, concurrency, point=None):
    return root / dataset / method.name / tag(concurrency, point)


def summary_path(directory, method):
    return directory / f"{method.name}_summary.json"


def done(directory, method):
    """Resume only successful measurements, never a failed or partial point."""
    path = summary_path(directory, method)
    if not path.is_file() or (directory / "FAILED").exists():
        return False
    try:
        rows = json.loads(path.read_text())
        return bool(rows) and all(
            row.get("num_requests", 0) > 0
            and row.get("completed") == row["num_requests"] for row in rows
        )
    except (ValueError, TypeError, AttributeError):
        return False


def default_root(target_model, now=None):
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    return BENCH / "results" / f"{target_model.replace('/', '_')}_{stamp}"
