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
    "dflash-cut_fixed",
    "dflash-cut_auto",
    "psd_tbo",
    "psd_tbo-cut_fixed",
    "psd_tbo-cut_auto",
    "sbo_suffix",
    "sbo_spectre",
    "sbo_spectre-cut_auto",
    "sbo_spectre-standalone",
    "sbo_spectre-eagle3",
)

_PLAIN_STEMS = {
    "ar": "AR",
    "standalone": "Standalone",
    "eagle3": "EAGLE3",
    "dflash": "DFlash",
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

    ratios: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25)
    draft_request_ratios: tuple[float, ...] = (1.0,)
    standalone_draft_tokens: int = 4
    eagle3_draft_tokens: int = 4
    standalone_model: str = "Qwen/Qwen3-0.6B"
    eagle3_model: str = "AngelSlim/Qwen3-8B_eagle3"
    dflash_draft_tokens: int = 16
    dflash_model: str = "z-lab/Qwen3-8B-DFlash-b16"
    cost_table: Path | None = None
    confidence_head: Path | None = None


def ratio_text(ratio):
    """The label spelling used by existing result directories: 1, 0.75, 0.5."""
    return f"{ratio:g}"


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
    return options.dflash_draft_tokens


def _sglang_args(family, ratio, draft_request_ratio, options):
    """The speculative-decoding flags for one sglang server."""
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
    args = (
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-model-path",
        options.dflash_model,
        "--speculative-dflash-block-size",
        str(tokens),
    )
    if family == "dflash-cut_fixed":
        args += (
            "--speculative-dflash-dcut-mode",
            "fixed",
            "--speculative-dflash-dcut-ratio",
            ratio_text(ratio),
        )
    elif family == "dflash-cut_auto":
        args += (
            "--speculative-dflash-dcut-mode",
            "auto",
            "--speculative-dflash-dcut-sps-table-path",
            str(options.cost_table),
        )
    if family in ("dflash-cut_fixed", "dflash-cut_auto") and options.confidence_head:
        args += ("--speculative-dflash-dcut-confidence-head", str(options.confidence_head))
    return args + (
        "--speculative-dflash-draft-request-ratio",
        ratio_text(draft_request_ratio),
    )


def _dcut_args(mode, ratio):
    """The PSD worker's D-Cut flags. Ratio is ignored unless the mode is fixed."""
    if mode == "fixed":
        return ("--dcut", "fixed", "--dcut-ratio", ratio_text(ratio))
    return ("--dcut", mode, "--dcut-ratio", "1")


def _ragged_verify_mode(family, draft_request_ratio):
    """D-Cut needs per-request verify lengths; DFlash only when drafting selectively."""
    if family in ("dflash-cut_fixed", "dflash-cut_auto"):
        return "compact"
    if family == "dflash" and draft_request_ratio != 1:
        return "compact"
    return "static"


def _variants(family, options):
    """The (mode, ratio, draft_request_ratio) triples one family expands over."""
    if family == "dflash":
        return [("off", None, r) for r in options.draft_request_ratios]
    if family == "dflash-cut_fixed":
        return [
            ("fixed", r, d)
            for r in options.ratios
            for d in options.draft_request_ratios
        ]
    if family == "dflash-cut_auto":
        return [("auto", None, d) for d in options.draft_request_ratios]
    if family == "psd_tbo-cut_fixed":
        return [("fixed", r, 1.0) for r in options.ratios]
    # SBO-suffix is defined by the auto cut; its worker rejects the other modes.
    if family in ("psd_tbo-cut_auto", "sbo_suffix", "sbo_spectre-cut_auto"):
        return [("auto", None, 1.0)]
    return [("off", None, 1.0)]


def _method_name(family, ratio, draft_request_ratio):
    """The directory name, summary label and plot legend, all in one spelling."""
    if family == "dflash-cut_fixed":
        name = f"DFlash+Cut-fixed-r{ratio_text(ratio)}"
    elif family == "dflash-cut_auto":
        name = "DFlash+Cut-auto"
    elif family == "psd_tbo":
        name = "DFlash+TBO-minedraft"
    elif family == "psd_tbo-cut_fixed":
        name = f"DFlash+TBO-minedraft+Cut-fixed-r{ratio_text(ratio)}"
    elif family == "psd_tbo-cut_auto":
        name = "DFlash+TBO-minedraft+Cut-auto"
    elif family == "sbo_suffix":
        name = "DFlash+SBO-suffix+Cut-auto"
    elif family == "sbo_spectre":
        name = "DFlash+SBO-spectre"
    elif family == "sbo_spectre-cut_auto":
        name = "DFlash+SBO-spectre+Cut-auto"
    else:
        name = _PLAIN_STEMS[family]
    if draft_request_ratio != 1:
        name += f"+Draft-requests-r{ratio_text(draft_request_ratio)}"
    return name


def _method(family, mode, ratio, draft_request_ratio, options):
    if family in ("sbo_spectre-standalone", "sbo_spectre-eagle3"):
        algorithm = family.removeprefix("sbo_spectre-")
        return Method(
            name="Standalone+SBO-spectre" if algorithm == "standalone" else "EAGLE3+SBO-spectre",
            engine="psd", execution_mode="sbo_spectre", draft_algorithm=algorithm,
            draft_model=options.standalone_model if algorithm == "standalone" else options.eagle3_model,
            draft_tokens=_draft_tokens(family, options), args=_dcut_args("off", None),
        )
    name = _method_name(family, ratio, draft_request_ratio)
    if family in ("sbo_spectre", "sbo_spectre-cut_auto"):
        return Method(
            name=name, engine="psd", execution_mode="sbo_spectre", args=_dcut_args(mode, None)
        )
    if family == "sbo_suffix":
        return Method(
            name=name,
            engine="psd",
            execution_mode="sbo_suffix",
            args=_dcut_args("auto", None),
        )
    if family.startswith("psd_tbo"):
        return Method(
            name=name,
            engine="psd",
            execution_mode="psd_tbo",
            args=_dcut_args(mode, ratio),
        )
    return Method(
        name=name,
        engine="sglang",
        args=_sglang_args(family, ratio, draft_request_ratio, options),
        env=(
            (
                "SGLANG_RAGGED_VERIFY_MODE",
                _ragged_verify_mode(family, draft_request_ratio),
            ),
        ),
    )


_FAMILY_ALIASES = {
    "dflash-cut": "dflash-cut_auto",
    "tbo-minedraft": "psd_tbo",
    "tbo-minedraft-cut": "psd_tbo-cut_auto",
    "sbo_spectre-cut": "sbo_spectre-cut_auto",
}


def methods(names, options):
    """Expand family tokens into the Method table, rejecting duplicate labels."""
    names = [_FAMILY_ALIASES.get(name, name) for name in names]
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown method family: {', '.join(unknown)}")
    table = [
        _method(family, mode, ratio, draft_request_ratio, options)
        for family in names
        for mode, ratio, draft_request_ratio in _variants(family, options)
    ]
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
