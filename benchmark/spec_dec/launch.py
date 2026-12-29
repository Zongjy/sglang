"""How one point's engines are started, watched and stopped.

`commands()` is the pure part: the exact processes a point needs, which is also
what `--dry-run` prints and what `command.sh` records. `start()` runs that plan
and yields the HTTP base URL. Single-host and two-host runs differ only in
`_endpoint`; every other step is shared.
"""

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import msgspec
import sweep
from method_labels import canonical_label, legacy_label

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]

# Relative to a checkout root, so the remote draft host finds its own copy.
WATCHDOG = "benchmark/spec_dec/psd_tbo_process.py"

# The draft host runs its own checkout with its own interpreter; these are the
# paths it is installed at.
REMOTE_REPO = "/home/liyi/sglang-remote-psd"
REMOTE_PYTHON = "/home/liyi/sglang/.venv/bin/python"
REMOTE_HOST = "12.12.12.17"
REMOTE_IFACE = "ibp65s0f0"

# The two sweeps this replaces used different fractions, because a tp=2 target and
# a tp=1 target beside a drafter are not the same footprint. Override per run.
MEM_FRACTION = {"sglang": 0.7, "psd": 0.85}


class LaunchSettings(msgspec.Struct, frozen=True, kw_only=True):
    """Everything a launch needs that is not decided per method."""

    target_model: str
    draft_model: str
    draft_tokens: int
    max_tokens: int
    prompt_max_tokens: int
    gpus: str
    draft_gpus: str | None = None
    ignore_eos: bool = False
    fixed_batch: bool | None = None
    steady_concurrency: bool | None = None
    prompt_capacity: int = 0
    python_bin: str = sys.executable
    sglang_bin: str = str(REPO / ".venv/bin/sglang")
    http_port: int = 31000
    transport_port: int = 32580
    local_port: int = 32600
    draft_local_port: int | None = None
    mem_fraction_static: float | None = None
    chunked_prefill_size: int | None = None
    min_free_slots_delay: int | None = None
    cuda_graph_bs_decode: tuple[int, ...] | None = None
    psd_target_mem_fraction_static: float | None = None
    psd_draft_mem_fraction_static: float | None = None
    psd_prefill_token_budget: int | None = None
    psd_pending_packet_mib: int | None = None
    psd_draft_head: str | None = None
    startup_timeout: int = 600
    case_timeout: int = 3600
    request_timeout_s: float = 1800
    cooldown_s: float = 10
    auto_profile_contexts: tuple[int, ...] = (128, 512, 2048)
    auto_profile_samples: int = 3
    auto_overlap_margin: float = 1.0
    psd_cost_profile: Path | None = None
    pre_draft_branches: int | str = "auto"
    sbo_spectre_retry_fail_ratio: str = "auto"
    sbo_spectre_retry_min_count: int = 4
    sbo_spectre_eagle_feature_policy: str = "rollback"
    acceptance_profile: Path | None = None
    quality_only: bool = False
    quality_datasets: str | None = None
    quality_prompts: int = 16
    quality_steps: int = 8
    quality_cut: int = 3
    draft_host: str = "local"
    draft_repo: str | None = None
    draft_python: str | None = None
    target_address: str | None = None
    target_iface: str | None = None
    draft_iface: str | None = None
    target_hca: str | None = None
    draft_hca: str | None = None
    draft_target_model: str | None = None
    draft_dflash_model: str | None = None
    nccl_net: str | None = None
    disable_target_cuda_graph: bool = False
    disable_draft_cuda_graph: bool = False
    hf_hub_offline: str = "1"
    temperature: float = 0.0
    top_p: float = 1.0
    warmup_requests: int = 4
    warmup_max_tokens: int = 32
    warmup_concurrency: int = 1
    gdn_replayssm: bool | None = None


class Command(msgspec.Struct, frozen=True, kw_only=True):
    role: str
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    cwd: str | None = None
    remote: bool = False


class Engines(msgspec.Struct, frozen=True, kw_only=True):
    """A point's engines while they are up: where to send work, and whether they live."""

    url: str
    plan: tuple[Command, ...]
    processes: tuple[subprocess.Popen, ...]

    def check(self):
        for command, process in zip(self.plan, self.processes):
            if process.poll() is not None:
                raise RuntimeError(f"{command.role} exited during the benchmark")


def remote_draft(settings):
    return settings.draft_host not in ("local", "localhost", "127.0.0.1")


def base_url(settings):
    return f"http://127.0.0.1:{settings.http_port}"


def _devices(text):
    return [device.strip() for device in text.split(",")]


def target_tp(settings):
    return len(_devices(settings.gpus))


def draft_devices(settings):
    return _devices(settings.draft_gpus or ("0" if remote_draft(settings) else "1"))


def gpu_count(method, settings):
    """GPUs this point occupies; throughput is normalized by all of them."""
    total = target_tp(settings)
    return total if method.engine == "sglang" else total + len(draft_devices(settings))


def uses_chain_dflash(method):
    return (method.engine == "psd" and method.execution_mode == "psd_tbo"
            and method.draft_algorithm == "dflash" and "--tree-budget" not in method.args)


def psd_draft_head(method, settings):
    return method.psd_draft_head or settings.psd_draft_head or (
        "fused" if uses_chain_dflash(method) else None
    )


def uses_psd_cost_profile(method, pre_draft_branches="auto"):
    if method.execution_mode == "pre_draft" and pre_draft_branches == "auto":
        return True
    return (method.engine == "psd"
            and method.execution_mode in ("psd_tbo", "pre_draft")
            and "--tree-budget" not in method.args
            and "--verify-cut" in method.args
            and method.args[method.args.index("--verify-cut") + 1] == "auto")


def cost_profile_method(method):
    """Bind the VC profile independently of auxiliary scheduling and draft cutting."""
    args = list(method.args)
    parts = canonical_label(method.name).split("+")
    parts = [part for part in parts if part not in ("async_overlap", "draft-cut")]
    for flag in ("--async_overlap", "--draft-cut"):
        if flag in args:
            index = args.index(flag)
            del args[index:index+2]
    return msgspec.structs.replace(method, name="+".join(parts), args=tuple(args), psd_draft_head=None)


def cost_profile_path(method, settings, concurrency):
    if not uses_psd_cost_profile(method, settings.pre_draft_branches) or settings.psd_cost_profile is None:
        return None
    try:
        template = str(settings.psd_cost_profile)
        label = cost_profile_method(method).name
        head_suffix = "_fused256" if psd_draft_head(method, settings) == "fused" else ""
        sampling_suffix = ""
        if uses_chain_dflash(method) and settings.temperature >= 1e-6:
            sampling_suffix = f"_target_t{settings.temperature}_p{settings.top_p}"
        fields = dict(concurrency=concurrency, draft_head_suffix=head_suffix, sampling_suffix=sampling_suffix)
        path = Path(template.format(method=label, **fields)).expanduser().resolve()
        if path.exists():
            return path
        old_path = Path(template.format(method=legacy_label(label), **fields)).expanduser().resolve()
        return old_path if old_path.is_file() else path
    except (KeyError, ValueError) as error:
        raise ValueError(
            "--psd-cost-profile supports {concurrency}, {method}, {draft_head_suffix}, and {sampling_suffix}"
        ) from error


def _endpoint(role, settings):
    """Where one role runs. Every single-host / two-host difference lands here."""
    remote = remote_draft(settings)
    if role == "target":
        return dict(
            repo=str(REPO),
            python=settings.python_bin,
            address=settings.target_address or ("127.0.0.1" if not remote else REMOTE_HOST),
            local_port=settings.local_port,
            devices=settings.gpus,
            iface=settings.target_iface or os.getenv("NCCL_SOCKET_IFNAME", "lo" if not remote else REMOTE_IFACE),
            hca=settings.target_hca,
        )
    return dict(
        repo=settings.draft_repo or (REMOTE_REPO if remote else str(REPO)),
        python=settings.draft_python or (REMOTE_PYTHON if remote else settings.python_bin),
        address=settings.target_address or ("127.0.0.1" if not remote else REMOTE_HOST),
        local_port=(
            settings.draft_local_port
            if settings.draft_local_port is not None
            else settings.local_port + int(not remote)
        ),
        devices=settings.draft_gpus or ("0" if remote else "1"),
        iface=settings.draft_iface or os.getenv("NCCL_SOCKET_IFNAME", "lo" if not remote else REMOTE_IFACE),
        hca=settings.draft_hca,
    )


def _mem_fraction(engine, settings, role=None):
    if engine == "psd" and role is not None:
        value = getattr(settings, f"psd_{role}_mem_fraction_static")
        if value is not None:
            return value
    if settings.mem_fraction_static is not None:
        return settings.mem_fraction_static
    return MEM_FRACTION[engine]


def _context_capacity(settings, method=None):
    """Prompt budget plus the longest generation, with room for the draft window."""
    probe = 0
    if settings.quality_only:
        probe = 2 * settings.draft_tokens * settings.quality_steps
    prompt_capacity = settings.prompt_max_tokens or settings.prompt_capacity
    if prompt_capacity < 1:
        raise ValueError("Prepare datasets to determine the full prompt capacity")
    window = method.draft_tokens if method and method.draft_tokens else settings.draft_tokens
    reserve = window + 256
    return prompt_capacity + max(settings.warmup_max_tokens, settings.max_tokens, probe) + reserve


def _native_admission_limit(settings, concurrency):
    # Keep a slot for in-flight chunked prefill while capturing decode for C.
    return concurrency + 1 if settings.fixed_batch else concurrency


def _is_gemma4_model(path):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        return json.loads(cfg_path.read_text()).get("model_type") in ("gemma4", "gemma4_text")
    except (OSError, ValueError):
        return False


def _is_muse_glimmer_model(path):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        return json.loads(cfg_path.read_text()).get("model_type") in ("muse_glimmer", "muse_glimmer_text")
    except (OSError, ValueError):
        return False


def _is_gpt_oss_model(path):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        return json.loads(cfg_path.read_text()).get("model_type") == "gpt_oss"
    except (OSError, ValueError):
        return False


def _has_large_context(path, threshold=65536):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
        mpe = cfg.get("max_position_embeddings") or cfg.get("text_config", {}).get("max_position_embeddings") or 0
        return int(mpe) >= threshold
    except (OSError, ValueError, TypeError):
        return False


def _has_vision_config(path):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        return "qwen3.5" in str(path).lower()
    try:
        return "vision_config" in json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False


def _server_command(method, settings, concurrency):
    inherited = os.environ.get("PYTHONPATH")
    is_gemma4 = _is_gemma4_model(settings.target_model)
    is_muse_glimmer = _is_muse_glimmer_model(settings.target_model)
    is_gpt_oss = _is_gpt_oss_model(settings.target_model)
    entrypoint = [settings.sglang_bin, "serve"]
    if (settings.gdn_replayssm or is_gemma4 or is_muse_glimmer or is_gpt_oss) and settings.sglang_bin == str(REPO / ".venv/bin/sglang"):
        # A shared virtualenv's CLI script may point at another source tree.
        entrypoint = [settings.python_bin, "-m", "sglang.launch_server"]
    argv = [
        *entrypoint,
        "--model-path",
        settings.target_model,
        "--tensor-parallel-size",
        str(target_tp(settings)),
        "--mem-fraction-static",
        str(_mem_fraction("sglang", settings)),
        "--max-running-requests",
        str(_native_admission_limit(settings, concurrency)),
        "--disable-prefill-cuda-graph",
        "--cuda-graph-max-bs-decode",
        str(concurrency),
        "--disable-radix-cache",
        "--skip-server-warmup",
        "--random-seed",
        "1",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(settings.http_port),
        *method.args,
    ]
    if settings.fixed_batch:
        argv += ["--min-free-slots-delay", "1"]
    elif settings.min_free_slots_delay is not None:
        argv += ["--min-free-slots-delay", str(settings.min_free_slots_delay)]
    if settings.cuda_graph_bs_decode:
        max_bs = max(
            (int(method.args[i + 1]) for i in range(len(method.args) - 1)
             if method.args[i] == "--cuda-graph-max-bs-decode"),
            default=concurrency,
        )
        tiers = sorted({b for b in settings.cuda_graph_bs_decode if 1 <= b <= max_bs})
        if max_bs not in tiers:
            tiers.append(max_bs)
        argv += ["--cuda-graph-bs-decode", *(str(b) for b in tiers)]
    if settings.chunked_prefill_size is not None:
        argv += ["--chunked-prefill-size", str(settings.chunked_prefill_size)]
    if (settings.gdn_replayssm or is_gemma4 or is_muse_glimmer or is_gpt_oss or _has_large_context(settings.target_model)) and "--context-length" not in method.args:
        # Cap Triton cuda_graph_kv_indices (max_num_tokens * max_context_len * 8 B)
        # to the workload context bound instead of 128K-256K default (saves ~4-8 GiB).
        native_ctx = max(
            4096,
            (settings.prompt_max_tokens or 2048)
            + max(settings.warmup_max_tokens, settings.max_tokens)
            + 512,
        )
        argv += ["--context-length", str(native_ctx)]
    if settings.gdn_replayssm:
        argv += [
            "--attention-backend", "flashinfer",
            "--linear-attn-prefill-backend", "triton",
            "--linear-attn-decode-backend", "triton",
            "--mamba-ssm-dtype", "float32",
            "--disable-custom-all-reduce",
        ]
        if _has_vision_config(settings.target_model):
            argv.append("--language-only")
        if "--speculative-algorithm" in method.args:
            argv += [
                "--enable-linear-replayssm-spec",
                "--linear-replayssm-cache-len", "16",
                "--linear-attn-verify-backend", "triton",
                "--speculative-draft-attention-backend", "triton",
            ]
        else:
            argv.append("--enable-linear-replayssm")
    elif is_gemma4:
        argv += [
            "--attention-backend", "triton",
            "--disable-custom-all-reduce",
        ]
        if "--speculative-algorithm" in method.args:
            argv += ["--speculative-draft-attention-backend", "triton"]
    elif is_muse_glimmer:
        argv += [
            "--attention-backend", "triton",
            "--language-model-only",
            "--disable-custom-all-reduce",
            "--max-total-tokens", "655360",
        ]
        if "--speculative-algorithm" in method.args:
            argv += ["--speculative-draft-attention-backend", "triton"]
    elif is_gpt_oss:
        argv += [
            "--attention-backend", "triton",
            "--disable-custom-all-reduce",
        ]
        if "--speculative-algorithm" in method.args:
            argv += ["--speculative-draft-attention-backend", "triton"]
    env = (
        ("CUDA_VISIBLE_DEVICES", settings.gpus),
        *method.env,
        *((("NCCL_IB_DISABLE", "1"),) if (settings.gdn_replayssm or is_gemma4 or is_muse_glimmer or is_gpt_oss) else ()),
        *((("SGLANG_SWA_EVICTION_INTERVAL", "4"),) if (is_gemma4 or is_muse_glimmer or is_gpt_oss) else ()),
        ("PYTHONPATH", f"{REPO}/python" + (f":{inherited}" if inherited else "")),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        ("HF_HUB_OFFLINE", settings.hf_hub_offline),
        # sglang's own shutdown path; without it a killed server can leave the
        # GPUs allocated for the next point.
        ("SGLANG_FORCE_SHUTDOWN", "1"),
        *((("SGLANG_FLASHINFER_WORKSPACE_SIZE", os.environ.get("SGLANG_FLASHINFER_WORKSPACE_SIZE", str(1024 * 1024 * 1024))),) if (settings.gdn_replayssm or concurrency >= 128) else ()),
        ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        *((k, os.environ[k]) for k in ("CUDA_HOME", "MAX_JOBS", "FLASHINFER_WORKSPACE_BASE", "TRITON_CACHE_DIR") if k in os.environ),
    )
    return Command(role="server", argv=tuple(argv), env=env, cwd=str(REPO))


def _worker_env(endpoint, settings, role="target"):
    env = dict(
        CUDA_VISIBLE_DEVICES=endpoint["devices"],
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONPATH=endpoint["repo"] + "/python",
        PYTHONUNBUFFERED="1",
        NCCL_SOCKET_IFNAME=endpoint["iface"],
        NCCL_DEBUG=os.getenv("NCCL_DEBUG", "WARN"),
        HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", settings.hf_hub_offline),
    )
    for k in ("SGLANG_ENABLE_JIT_DEEPGEMM", "SGLANG_JIT_DEEPGEMM_PRECOMPILE"):
        if k in os.environ:
            env[k] = os.environ[k]
    if remote_draft(settings):
        net = settings.nccl_net or os.getenv("NCCL_NET", "IB")
        env["NCCL_NET"] = net
        if net.lower() == "socket":
            env["NCCL_IB_DISABLE"] = "1"
            if endpoint["iface"]:
                env["GLOO_SOCKET_IFNAME"] = endpoint["iface"].lstrip("=")
        else:
            env["NCCL_IB_HCA"] = endpoint["hca"] or os.getenv("NCCL_IB_HCA", "mlx5_0")
    elif settings.gdn_replayssm:
        env["NCCL_IB_DISABLE"] = "1"
    if role == "target" or not remote_draft(settings):
        for key in ("CUDA_HOME", "MAX_JOBS", "FLASHINFER_WORKSPACE_BASE", "TRITON_CACHE_DIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    if "SGLANG_PSD_PROFILE_RPC" in os.environ:
        env["SGLANG_PSD_PROFILE_RPC"] = os.environ["SGLANG_PSD_PROFILE_RPC"]
    return env


def _quality_args(settings, directory):
    return [
        "--quality-datasets",
        str(settings.quality_datasets),
        "--quality-prompts",
        str(settings.quality_prompts),
        "--quality-steps",
        str(settings.quality_steps),
        "--quality-cut",
        str(settings.quality_cut),
        "--quality-prompt-max-tokens",
        str(settings.prompt_max_tokens or settings.prompt_capacity),
        "--quality-output",
        str(directory / "quality_profile.json"),
    ]


def _worker_argv(role, endpoint, method, settings, concurrency, directory):
    # Allocation/calibration runs on the target. Keep the draft protocol
    # independent of target-only policy names and rescue controls.
    target_values = {"--verify-cut-policy", "--slo-max-tokens", "--slo-reserve-ratio",
                     "--slo-rescue-max", "--slo-rescue-extra", "--tbo-verify-cut-objective",
                     "--target-kv-offload-fraction"}
    worker_args = []
    args = iter(method.args)
    for arg in args:
        if role == "draft" and arg in target_values:
            next(args)
        elif role != "draft" or arg != "--online-calibration":
            worker_args.append(arg)
    head = psd_draft_head(method, settings)
    argv = [
        endpoint["python"],
        "-m",
        "sglang.srt.speculative.psd_tbo",
        "--role",
        role,
        "--execution-mode",
        method.execution_mode,
        "--model",
        (settings.draft_target_model if role == "draft" and settings.draft_target_model else settings.target_model),
        "--draft-model",
        (
            settings.draft_dflash_model
            if role == "draft" and settings.draft_dflash_model and method.draft_algorithm == "dflash"
            else (method.draft_model or settings.draft_model)
        ),
        "--draft-algorithm",
        method.draft_algorithm,
        "--host",
        endpoint["address"],
        "--port",
        str(settings.transport_port),
        "--local-port",
        str(endpoint["local_port"]),
        "--http-port",
        str(settings.http_port),
        "--target-tp",
        str(target_tp(settings)),
        "--max-running-requests",
        str(concurrency),
        "--block-size",
        str(method.draft_tokens or settings.draft_tokens),
        "--max-tokens",
        str(max(settings.max_tokens, settings.warmup_max_tokens if settings.warmup_requests else 0)),
        "--context-capacity",
        str(_context_capacity(settings, method)),
        "--mem-fraction-static",
        str(_mem_fraction("psd", settings, role)),
        "--timeout",
        str(settings.startup_timeout),
        *worker_args,
        *(("--draft-head", head) if head is not None else ()),
        "--auto-profile-contexts",
        ",".join(map(str, settings.auto_profile_contexts)),
        "--auto-profile-samples",
        str(settings.auto_profile_samples),
        "--auto-overlap-margin",
        str(settings.auto_overlap_margin),
    ]
    if role == "target" and uses_chain_dflash(method) and settings.temperature >= 1e-6:
        argv += ["--profile-temperature", str(settings.temperature), "--profile-top-p", str(settings.top_p)]
    if settings.psd_prefill_token_budget is not None:
        argv += ["--prefill-token-budget", str(settings.psd_prefill_token_budget)]
    if settings.psd_pending_packet_mib is not None:
        argv += ["--pending-packet-mib", str(settings.psd_pending_packet_mib)]
    if settings.min_free_slots_delay is not None:
        argv += ["--min-free-slots-delay", str(settings.min_free_slots_delay)]
    profile = cost_profile_path(method, settings, concurrency)
    if role == "target" and profile is not None:
        argv += ["--cost-profile", str(profile)]
    if method.execution_mode == "pre_draft":
        argv += ["--pre-draft-branches", str(settings.pre_draft_branches)]
        if role == "target" and settings.acceptance_profile:
            argv += ["--acceptance-profile", str(settings.acceptance_profile)]
        if role == "target" and settings.quality_only:
            argv += _quality_args(settings, directory)
    if method.execution_mode == "sbo_spectre":
        argv += [
            "--sbo-spectre-retry-fail-ratio", settings.sbo_spectre_retry_fail_ratio,
            "--sbo-spectre-retry-min-count", str(settings.sbo_spectre_retry_min_count),
            "--sbo-spectre-eagle-feature-policy", settings.sbo_spectre_eagle_feature_policy,
        ]
    # Both workers use these flags to resolve auxiliary scheduling eligibility.
    if settings.disable_target_cuda_graph:
        argv.append("--disable-target-cuda-graph")
    if settings.disable_draft_cuda_graph:
        argv.append("--disable-draft-cuda-graph")
    return argv


def worker_command(role, method, settings, concurrency, *, directory):
    """One PSD engine process on its own, without the stdin-EOF wrapper."""
    endpoint = _endpoint(role, settings)
    return Command(
        role=role,
        argv=tuple(_worker_argv(role, endpoint, method, settings, concurrency, directory)),
        env=tuple(_worker_env(endpoint, settings, role=role).items()),
        cwd=endpoint["repo"],
    )


def _worker_command(role, method, settings, concurrency, directory):
    """The wrapper that reaps this engine's group, here or over ssh."""
    inner = worker_command(role, method, settings, concurrency, directory=directory)
    endpoint = _endpoint(role, settings)
    spec = dict(
        command=list(inner.argv),
        env=dict(inner.env),
        cwd=inner.cwd,
        timeout=settings.case_timeout,
    )
    # The wrapper must be the copy in the checkout it runs in, not this one.
    watchdog = f"{endpoint['repo']}/{WATCHDOG}"
    wrapper = [inner.argv[0], watchdog, json.dumps(spec)]
    remote = role == "draft" and remote_draft(settings)
    if not remote:
        return Command(role=role, argv=tuple(wrapper), env=inner.env)
    return Command(
        role=role,
        argv=(
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            settings.draft_host,
            shlex.join(wrapper),
        ),
        env=inner.env,
        remote=True,
    )


def commands(method, settings, concurrency, *, directory):
    """The processes one point needs, draft first so the target can reach it."""
    validate(method.engine, settings)
    if method.engine == "sglang":
        return [_server_command(method, settings, concurrency)]
    return [
        _worker_command(role, method, settings, concurrency, directory)
        for role in ("draft", "target")
    ]


def validate(engine, settings):
    """Reject a layout that would only fail later, once per point, as an OOM or a hang."""
    ports = [settings.http_port, settings.transport_port, settings.local_port]
    ports.append(_endpoint("draft", settings)["local_port"])
    bad = [port for port in ports if not 1024 <= port <= 65535]
    if bad:
        raise ValueError(f"port(s) out of range: {bad}")
    if engine == "sglang" or remote_draft(settings):
        return
    shared = set(_devices(settings.gpus)) & set(draft_devices(settings))
    if shared:
        raise ValueError(
            f"draft device(s) {','.join(sorted(shared))} overlap --gpus {settings.gpus}; "
            "the psd engines want disjoint devices, e.g. --gpus 0 --draft-gpus 1"
        )


def format_command(command):
    """A shell line that reproduces this process; recorded in command.sh."""
    env = command.env if not command.remote else ()
    return shlex.join([*(f"{k}={v}" for k, v in env), *command.argv])


def native_verify_metrics_enabled(method):
    if method.engine != "sglang":
        return False
    args = method.args
    flag = "--speculative-dflash-draft-cut"
    return ("--speculative-verify-cut-metrics" in args
            or (flag in args and args[args.index(flag) + 1] == "on"))


def client_command(method, settings, *, dataset, concurrency, directory, ignore_eos=None,
                   num_requests=None, point=None, seed=1):
    if ignore_eos is None:
        ignore_eos = settings.ignore_eos
    load_point = (
        sweep.load_point(concurrency, point)
        if point is not None or num_requests is None
        else f"{concurrency}:{max(1, concurrency // 2)}:{num_requests}"
    )
    argv = (
        settings.python_bin,
        str(BENCH / "benchmark_client.py"),
        "--url",
        base_url(settings),
        "--label",
        method.name,
        "--dataset",
        str(dataset),
        "--ignore-eos" if ignore_eos else "--no-ignore-eos",
        *(("--fixed-batch",) if settings.fixed_batch else ()),
        *(("--steady-concurrency",) if settings.steady_concurrency else ()),
        "--tokenizer",
        settings.target_model,
        "--load-points",
        load_point,
        "--max-tokens",
        str(settings.max_tokens),
        "--prompt-max-tokens",
        str(settings.prompt_max_tokens),
        "--temperature",
        str(settings.temperature),
        "--top-p",
        str(settings.top_p),
        "--warmup-requests",
        str(settings.warmup_requests),
        "--warmup-max-tokens",
        str(settings.warmup_max_tokens),
        "--warmup-concurrency",
        str(settings.warmup_concurrency or concurrency),
        *(("--reset-verify-cut-metrics",) if native_verify_metrics_enabled(method) else ()),
        *(("--reset-psd-metrics",) if method.execution_mode in ("psd_tbo", "pre_draft") else ()),
        *(("--send-slo",) if "--verify-cut-policy" in method.args
          and method.args[method.args.index("--verify-cut-policy") + 1] in sweep.SLO_CUT_POLICIES else ()),
        "--seed",
        str(seed),
        "--request-timeout-s",
        str(settings.request_timeout_s),
        "--cooldown-s",
        str(settings.cooldown_s),
        "--output-dir",
        str(directory),
    )
    env = (
        ("HF_HUB_OFFLINE", settings.hf_hub_offline),
        ("TRANSFORMERS_OFFLINE", settings.hf_hub_offline),
    )
    return Command(role="client", argv=argv, env=env, cwd=str(REPO))


def run_client(command, engines, *, timeout, directory):
    """Drive the load generator to completion, failing fast if an engine dies."""
    deadline = time.monotonic() + timeout
    with (directory / "client.log").open("w") as log:
        process = subprocess.Popen(
            list(command.argv),
            cwd=command.cwd,
            env={**os.environ, **dict(command.env)},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                engines.check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("benchmark point exceeded case-timeout")
                time.sleep(0.2)
            if process.returncode:
                raise RuntimeError("benchmark client failed; inspect client.log")
        finally:
            _stop_client(process)


def _stop_client(process):
    if process.poll() is not None:
        return
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _signal_group(process, signal.SIGKILL)
        process.wait()


def _reserve_ports(settings):
    """Refuse occupied ports before either model starts."""
    address = settings.target_address or "127.0.0.1"
    hosts = [
        ("127.0.0.1", settings.http_port),
        (address, settings.transport_port),
        (address, settings.transport_port + 1),
        ("0.0.0.0", settings.local_port),
    ]
    if not remote_draft(settings):
        hosts.append(("0.0.0.0", _endpoint("draft", settings)["local_port"]))
    for host, port in hosts:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))


def _answers(url):
    try:
        with urlopen(url, timeout=2) as response:
            return json.load(response)
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _identify(method, settings, concurrency, info):
    """Fail unless the server answering is the one we just launched."""
    if method.engine == "psd":
        if (
            info.get("execution_mode") != method.execution_mode
            or info.get("max_running_requests") != concurrency
        ):
            raise RuntimeError("another server is answering on the benchmark port")
        return
    detailed = _answers(f"{base_url(settings)}/get_server_info") or {}
    expected = _native_admission_limit(settings, concurrency)
    if detailed.get("max_running_requests") != expected:
        raise RuntimeError(
            f"server identity mismatch: expected max_running_requests={expected}, "
            f"got {detailed.get('max_running_requests')}"
        )


def _wait_ready(plan, processes, method, settings, concurrency, directory):
    deadline = time.monotonic() + settings.startup_timeout
    logs = ", ".join(str(directory / f"{command.role}.log") for command in plan)
    while True:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError(f"engine exited before serving; inspect {logs}")
        info = _answers(f"{base_url(settings)}/model_info")
        if info is not None:
            _identify(method, settings, concurrency, info)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"startup timed out after {settings.startup_timeout}s")
        time.sleep(0.5)


def _spawn(command, directory):
    log = (directory / f"{command.role}.log").open("w")
    process = subprocess.Popen(
        list(command.argv),
        cwd=command.cwd,
        env={**os.environ, **dict(command.env)},
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log


def _signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def _stop(engine, processes, logs):
    if engine == "sglang":
        _stop_server(processes)
    else:
        _stop_workers(processes)
    for log in logs:
        log.close()


def _stop_server(processes):
    """sglang shuts down cleanly on SIGINT; insist only if it will not."""
    for process in processes:
        if process.poll() is not None:
            continue
        _signal_group(process, signal.SIGINT)
        try:
            process.wait(timeout=30)
            continue
        except subprocess.TimeoutExpired:
            pass
        _signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)
            process.wait()


def _stop_workers(processes):
    """Closing stdin tells each wrapper to reap its own group, here or over ssh."""
    for process in processes:
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
    for process in processes:
        try:
            process.wait(timeout=20)
            continue
        except subprocess.TimeoutExpired:
            pass
        _signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)
            process.wait()


@contextmanager
def start(method, settings, *, concurrency, directory):
    """Yield the base URL with the engines up; guarantee they are gone after."""
    plan = commands(method, settings, concurrency, directory=directory)
    if method.engine == "psd":
        _reserve_ports(settings)
    else:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", settings.http_port))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "command.sh").open("w") as handle:
        for command in plan:
            handle.write(format_command(command) + "\n")
    processes, logs = [], []
    try:
        for command in plan:
            process, log = _spawn(command, directory)
            processes.append(process)
            logs.append(log)
        _wait_ready(plan, processes, method, settings, concurrency, directory)
        yield Engines(
            url=base_url(settings),
            plan=tuple(plan),
            processes=tuple(processes),
        )
    finally:
        _stop(method.engine, processes, logs)
