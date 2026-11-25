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

from method_labels import canonical_label, canonical_part

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]

# Shared workload for every model configuration.
DEFAULT_DATASETS = ("gsm8k", "math500", "humaneval", "mbpp", "mtbench")
DEFAULT_DATASET_DIR = BENCH / "dataset" / "prepared_dcut"
DATASET_PREPARE_SEED = 20261111

DATASETS = dict(
    gsm8k="gsm8k.jsonl",
    mbpp="mbpp.jsonl",
    mtbench="mtbench.jsonl",
    swebench="swebench.jsonl",
    livecodebench="livecodebench.jsonl",
    arena="arena.jsonl",
    sharegpt="sharegpt.jsonl",
    cnn="CNNDM.jsonl",
    math500="math500.jsonl",
    humaneval="humaneval.jsonl",
    alpaca="alpaca.jsonl",
)

FAMILIES = (
    "ar",
    "standalone",
    "eagle3",
    "dflash",
    "dflash-verify-cut",
    "dspark",
    "dspark-verify-cut",
    "dflash-tbo",
    "dspark-tbo",
    "dflash-tbo-verify-cut",
    "dflash-tbo-verify-cut-online",
    "dflash-verify-cut-online",
    "dflash-tbo-verify-cut-adaserve",
    "dflash-tbo-verify-cut-greedy",
    "dflash-tbo-verify-cut-feedback",
    "dflash-tbo-verify-cut-goodput",
    "dflash-tbo-verify-cut-online-adaserve",
    "dflash-tbo-verify-cut-online-greedy",
    "dflash-tbo-verify-cut-online-goodput",
    "dspark-tbo-verify-cut-adaserve",
    "dspark-tbo-verify-cut-greedy",
    "dspark-tbo-verify-cut-feedback",
    "dspark-tbo-verify-cut-goodput",
    "dspark-tbo-verify-cut",
    "dflash-tree",
    "dspark-tree",
    "dflash-tree-verify-cut",
    "dspark-tree-verify-cut",
    "dflash-tree-tbo",
    "dspark-tree-tbo",
    "dflash-tree-tbo-verify-cut",
    "dspark-tree-tbo-verify-cut",
    "pre_draft",
    "pre_draft+verify-cut",
    "sbo_spectre-standalone",
    "sbo_spectre-eagle3",
)

_PLAIN_STEMS = {
    "ar": "AR",
    "standalone": "Standalone",
    "eagle3": "EAGLE3",
    "dflash": "dflash",
    "dflash-verify-cut": "dflash+verify-cut",
    "dspark": "dspark",
    "dspark-verify-cut": "dspark+verify-cut",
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
    eagle3_draft_tokens: int = 4
    standalone_model: str = "Qwen/Qwen3-0.6B"
    eagle3_model: str = "AngelSlim/Qwen3-8B_eagle3"
    # DeepSpec block7 checkpoints use draft positions 1..7 plus an anchor.
    dflash_draft_tokens: int = 8
    dflash_model: str = "deepseek-ai/dflash_qwen3_8b_block7"
    psd_dflash_backend: str | None = None
    dflash_sps_table: Path | None = None
    dflash_online_calibration: bool = False
    draft_cut: tuple[str, ...] | None = None
    draft_cut_plan: str | None = None
    draft_cut_mat_hint: float | None = None
    draft_cut_execution: tuple[str, ...] | None = None
    async_overlap: tuple[str, ...] | None = None
    tbo_verify_cut_objective: str | None = None
    target_kv_offload_fraction: float = 0.
    slo_max_tokens: int = 0
    slo_reserve_ratio: float = 0.02
    slo_rescue_max: int = 8
    slo_rescue_extra: int = 2
    verify_cut_metrics: bool = False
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
    if family.startswith("dflash") or family in ("pre_draft", "pre_draft+verify-cut"):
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
    algorithm = "dflash" if family in ("dflash", "dflash-verify-cut") else "dspark"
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
    if options.verify_cut_metrics and family in ("dflash-verify-cut", "dspark-verify-cut"):
        args += ("--speculative-verify-cut-metrics",)
    if family == "dflash-verify-cut":
        args += (
            "--speculative-dflash-verify-cut-mode",
            "auto",
            "--speculative-dflash-verify-cut-sps-table-path",
            _sps_table(options.dflash_sps_table, family, "--dflash-sps-table"),
        )
        if options.dflash_online_calibration:
            args += ("--speculative-dflash-verify-cut-online-calibration",)
    elif family == "dspark-verify-cut":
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
    cut = family.endswith("-verify-cut")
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
        label += ("+tbo" if remote else "") + ("+verify-cut" if cut else "")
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
                "--verify-cut",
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
    explicit_online = family in ("dflash-verify-cut-online", "dflash-tbo-verify-cut-online")
    if explicit_online:
        family = family.removesuffix("-online")
    if family in ("dflash-tbo", "dspark-tbo", "dflash-tbo-verify-cut", "dspark-tbo-verify-cut"):
        model_kind = family.split("-", 1)[0]
        tokens = _draft_tokens(family, options)
        if tokens < 2:
            raise ValueError(
                f"--{model_kind}-draft-tokens must be >= 2 (draft positions + anchor)"
            )
        online = policy == "cut-feedback" or (explicit_online or options.dflash_online_calibration) and family == "dflash-tbo-verify-cut"
        period = family in (
            "dflash-tbo-verify-cut", "dspark-tbo-verify-cut"
        )
        return Method(
            name=(family.removesuffix("-verify-cut").replace("-", "+")
                  + ("+" + canonical_part(policy)) if family.endswith("-verify-cut")
                  else family.replace("-", "+")) + ("-online" if online and policy != "cut-feedback" else ""),
            engine="psd",
            execution_mode="psd_tbo",
            # Preserve the unified DeepSpec default; original z-lab DFlash
            # checkpoints can explicitly request their anchor-input executor.
            draft_algorithm=(options.psd_dflash_backend or "dspark")
                if model_kind == "dflash" else "dspark",
            draft_model=(
                options.dflash_model if model_kind == "dflash" else options.dspark_model
            ),
            draft_tokens=tokens,
            args=("--verify-cut", "auto" if family.endswith("-verify-cut") else "off")
                 + (("--target-kv-offload-fraction", str(options.target_kv_offload_fraction))
                    if options.target_kv_offload_fraction else ())
                 + (("--online-calibration",) if online else ())
                 + (("--tbo-verify-cut-objective", "period") if period else ())
                 + (("--verify-cut-policy", policy, "--slo-max-tokens", str(options.slo_max_tokens)) if policy != "cut" else ())
                 + (("--slo-reserve-ratio", str(options.slo_reserve_ratio),
                     "--slo-rescue-max", str(options.slo_rescue_max),
                     "--slo-rescue-extra", str(options.slo_rescue_extra))
                    if policy == "cut-goodput" else ()),
        )
    if policy != "cut":
        raise ValueError("SLO verify cut requires a TBO method")
    if explicit_online:
        options = msgspec.structs.replace(options, dflash_online_calibration=True)
    if family in ("pre_draft", "pre_draft+verify-cut"):
        return Method(
            name=family,
            engine="psd",
            execution_mode="pre_draft",
            draft_algorithm="dflash",
            draft_model=options.dflash_model,
            draft_tokens=_draft_tokens(family, options),
            args=("--verify-cut", "auto" if family.endswith("+verify-cut") else "off"),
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
            args=("--verify-cut", "off"),
        )
    if family in _PLAIN_STEMS:
        if family in ("dflash", "dflash-verify-cut"):
            algorithm, draft_model = "dflash", options.dflash_model
        elif family in ("dspark", "dspark-verify-cut"):
            algorithm, draft_model = "dspark", options.dspark_model
        else:
            algorithm, draft_model = family, None
        return Method(
            name=_PLAIN_STEMS[family]
            + (
                "-online"
                if family == "dflash-verify-cut" and options.dflash_online_calibration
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
                    "compact" if family.endswith("-verify-cut") else "static",
                ),
            ),
        )
    raise ValueError(f"unknown method family: {family}")


def select_verify_cut_policy(names, policy):
    """Expand only selected chain verify cut methods; keep one point per other method."""
    if policy is None:
        return tuple(names)
    if policy.startswith("verify-cut"):
        policy = "cut" + policy[len("verify-cut"):]
    selected = []
    for name in names:
        base, _ = cut_family(name)
        if base.removesuffix("-online") in ("dflash-tbo-verify-cut", "dspark-tbo-verify-cut"):
            variants = tuple(base if variant == "cut" else
                             (base.removesuffix("-online") if variant == "cut-feedback" else base)
                             + "-" + variant.removeprefix("cut-")
                             for variant in (CUT_POLICIES if policy == "all" else (policy,)))
        elif "verify-cut" in name and policy != "cut":
            raise ValueError("SLO policies require DFlash or DSpark TBO verify cut")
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
        {"dflash-verify-cut", "dflash-tbo-verify-cut"}
    ):
        raise ValueError("--dflash-online-calibration requires a DFlash chain verify cut method")
    if options.async_overlap and (
        "dflash-tbo-verify-cut" not in base_names or options.psd_dflash_backend != "dflash"
    ):
        raise ValueError("--async_overlap requires dflash-tbo-verify-cut with --psd-dflash-backend dflash")
    if options.tbo_verify_cut_objective not in (None, "period"):
        raise ValueError("TBO verify cut now uses the period objective; overlap is retired")
    if options.tbo_verify_cut_objective == "period" and not base_names.intersection(
        {"dflash-tbo-verify-cut", "dspark-tbo-verify-cut"}
    ):
        raise ValueError("--tbo-verify-cut-objective period requires a remote chain TBO verify cut method")
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown method family: {', '.join(unknown)}")
    if options.draft_cut_plan is not None and (
        not options.draft_cut or "dflash-verify-cut" not in names
    ):
        raise ValueError("--draft-cut-plan applies to native DFlash verify cut with --draft-cut")
    if options.draft_cut_mat_hint is not None:
        if "dflash-tbo-verify-cut" not in names or "on" not in (options.draft_cut or ()):
            raise ValueError("--draft-cut-mat-hint requires DFlash TBO verify cut with draft cut on")
        if not 0 <= options.draft_cut_mat_hint < 1:
            raise ValueError("--draft-cut-mat-hint must be in [0, 1)")
    if options.draft_cut and (not set(options.draft_cut) <= {"off", "on"}
            or not set(names).intersection({"dflash-verify-cut", "dflash-tbo-verify-cut"})
            or options.dflash_online_calibration or options.verify_cut_metrics):
        raise ValueError("draft-cut requires raw DFlash verify cut without calibration/quality histograms")
    if options.draft_cut_execution is not None and (
        not options.draft_cut_execution
        or not set(options.draft_cut_execution) <= {"eager", "graph"}
        or "dflash-verify-cut" not in names
        or "on" not in (options.draft_cut or ())
        or options.draft_cut_plan not in (None, "adaptive")
    ):
        raise ValueError("--draft-cut-execution requires native adaptive DFlash verify cut with draft cut on")
    table = []
    for family in names:
        if "-tree" in family:
            table.extend(_tree_methods(family, options))
            continue
        method = _method(family, options)
        variants = [method]
        if options.draft_cut and family == "dflash-tbo-verify-cut":
            if method.draft_algorithm != "dflash" or method.draft_tokens != 16:
                raise ValueError("online TBO draft cut requires a DFlash B16 remote drafter")
            variants = []
            for mode in options.draft_cut:
                args = method.args + ("--draft-cut", mode)
                if mode == "on" and options.draft_cut_mat_hint is not None:
                    args += ("--draft-cut-mat-hint", str(options.draft_cut_mat_hint))
                variants.append(msgspec.structs.replace(
                    method, name=f"{method.name}+draft-cut-{mode}", args=args,
                ))
        if options.draft_cut and family == "dflash-verify-cut":
            spec = options.draft_cut_plan or "adaptive"
            if spec == "calibrated":
                # MATH500 history split, B64, B16, 2 ms draft-side overhead.
                model = options.dflash_model.lower()
                if method.draft_tokens != 16 or not any(s in model for s in ("qwen3-4b", "qwen3-8b")):
                    raise ValueError("calibrated plans require Qwen3-4B/8B DFlash B16")
                spec = "7:10"
            if spec != "adaptive":
                from sglang.srt.speculative.dflash_draft_probe import probe_plan

                probe_plan(spec, method.draft_tokens - 1)
            variants = [msgspec.structs.replace(
                method, name=f"{method.name}+draft-cut-{mode}",
                args=method.args + ("--speculative-dflash-draft-cut", mode,
                                    "--speculative-dflash-draft-cut-plan", spec),
            ) for mode in options.draft_cut]
        if options.draft_cut_execution and family == "dflash-verify-cut":
            expanded = []
            for item in variants:
                if item.name.endswith("+draft-cut-on"):
                    for execution in options.draft_cut_execution:
                        expanded.append(msgspec.structs.replace(
                            item, name=f"{item.name}+{execution}",
                            env=(*item.env, ("SGLANG_DFLASH_DRAFT_CUT_GRAPH",
                                            "1" if execution == "graph" else "0")),
                        ))
                else:
                    expanded.append(item)
            variants = expanded
        if options.async_overlap and cut_family(family)[0].removesuffix("-online") == "dflash-tbo-verify-cut":
            variants = [item if mode == "default" else msgspec.structs.replace(
                            item, name=f"{item.name}+async_overlap-{mode}",
                            args=item.args + ("--async_overlap", mode))
                        for item in variants for mode in options.async_overlap]
        table.extend(msgspec.structs.replace(item, name=canonical_label(item.name)) for item in variants)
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
