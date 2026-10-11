"""What the benchmark measures: dataset preparation, the method table, point layout.

A point is one (dataset, method, concurrency) measurement. Points are stored at
<root>/<dataset>/<method>/c<c>_qps<q>_n<n>/, where q and n are two of the client
load-point fields (max_concurrency, request_rate_rps, num_requests): q is the
offered request rate, max(1, c // 4), and n the request count, 4 * c.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import msgspec

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]

DATASETS = dict(
    sharegpt="sharegpt.jsonl",
    math500="math500.jsonl",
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
    "dflash-tbo-cut",
    "dspark-tbo-cut",
    "sbo_spectre-standalone",
    "sbo_spectre-eagle3",
)

_PLAIN_STEMS = {
    "ar": "AR",
    "standalone": "Standalone",
    "eagle3": "EAGLE3",
    "dflash": "dflash",
    "dflash-cut": "dflash-cut",
    "dspark": "dspark",
    "dspark-cut": "dspark-cut",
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
    dflash_sps_table: Path | None = None
    dspark_draft_tokens: int = 8
    dspark_model: str = "deepseek-ai/dspark_qwen3_8b_block7"
    dspark_sps_table: Path | None = None
    dspark_confidence_sts: Path | None = None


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
            if turns and isinstance(turns[0], str) and turns[0].strip():
                rows.append(turns[0])
    if not rows:
        raise ValueError(f"no usable prompts in {path}")
    return rows


def prepare(name, source, destination, count, *, dry_run=False):
    """ShareGPT is long enough to use as-is; the other domains are cycled."""
    rows = _prompts(source, conversation_only=name == "sharegpt")
    if name == "sharegpt":
        if len(rows) < count:
            raise ValueError(f"ShareGPT needs {count} prompts, found {len(rows)}")
        return source
    print(
        f"{name}: {len(rows)} source prompts; first {count} requests cycle in source order",
        flush=True,
    )
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w") as handle:
            for i in range(count):
                # Adapt only the client-facing schema; keep the original prompt text.
                handle.write(
                    json.dumps(
                        dict(
                            category="conversation",
                            source_dataset=name,
                            source_index=i % len(rows),
                            turns=[rows[i % len(rows)]],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    return destination


def _draft_tokens(family, options):
    if family == "ar":
        return 0
    if family in ("standalone", "sbo_spectre-standalone"):
        return options.standalone_draft_tokens
    if family in ("eagle3", "sbo_spectre-eagle3"):
        return options.eagle3_draft_tokens
    if family in ("dflash", "dflash-cut", "dflash-tbo-cut"):
        return options.dflash_draft_tokens
    if family in ("dspark", "dspark-cut", "dspark-tbo-cut"):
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
    if family == "dflash-cut":
        args += (
            "--speculative-dflash-dcut-mode",
            "auto",
            "--speculative-dflash-dcut-sps-table-path",
            _sps_table(options.dflash_sps_table, family, "--dflash-sps-table"),
        )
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


def _method(family, options):
    if family in ("dflash-tbo-cut", "dspark-tbo-cut"):
        model_kind = family.removesuffix("-tbo-cut")
        tokens = _draft_tokens(family, options)
        if tokens < 2:
            raise ValueError(
                f"--{model_kind}-draft-tokens must be >= 2 (draft positions + anchor)"
            )
        return Method(
            name=family.replace("-", "+"),
            engine="psd",
            execution_mode="psd_tbo",
            # The checkpoint selects rank0 logits or the trained confidence head.
            draft_algorithm="dspark",
            draft_model=(
                options.dflash_model if model_kind == "dflash" else options.dspark_model
            ),
            draft_tokens=tokens,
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
            name=_PLAIN_STEMS[family],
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


def methods(names, options):
    """Build one Method per family, rejecting obsolete names and duplicate labels."""
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown method family: {', '.join(unknown)}")
    table = [_method(family, options) for family in names]
    labels = [method.name for method in table]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate method labels: {sorted(labels)}")
    return table


def points(methods, datasets, concurrencies):
    for dataset in datasets:
        for method in methods:
            for concurrency in concurrencies:
                yield dataset, method, concurrency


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


def load_point(concurrency):
    """The client's --load-points field; `tag` is its filename spelling."""
    return ":".join(str(value) for value in _shape(concurrency))


def tag(concurrency):
    c, qps, n = _shape(concurrency)
    return f"c{c}_qps{qps}_n{n}"


def point_dir(root, dataset, method, concurrency):
    return root / dataset / method.name / tag(concurrency)


def summary_path(directory, method):
    return directory / f"{method.name}_summary.json"


def done(directory, method):
    """A point is finished when its client summary or a FAILED marker is present."""
    return summary_path(directory, method).is_file() or (directory / "FAILED").is_file()


def default_root(target_model, now=None):
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    return BENCH / "results" / f"{target_model.replace('/', '_')}_{stamp}"
