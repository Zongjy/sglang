"""Full-input and EOS-stopped speculative benchmark workload checks."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmark/spec_dec"))
import benchmark_client as client
from method_labels import canonical_label, legend_label
import launch
import report
import run_benchmark as benchmark
import sweep
from dataset.convert_eval_datasets_to_jsonl import source_messages
from sglang.srt.speculative.psd_tbo.scheduler import stop_at_eos
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, ids, **kwargs):
        return "".join(ids)


def test_unlimited_raw_and_prepared_prompts(tmp_path):
    tokenizer = CharacterTokenizer()
    messages = [dict(role="user", content="x" * 5000)]
    text, original, size = client.render_prompt(tokenizer, messages, 0)
    assert text == tokenizer.apply_chat_template(messages)
    assert original == size > 5000
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(dict(category="conversation", rendered_prompt=text,
                                    prompt_tokens=size)) + "\n")
    assert client.load_prompts(path, 1, 0, tokenizer) == [text]
    with pytest.raises(ValueError, match="Prepared prompt"):
        client.load_prompts(path, 1, 2048, tokenizer)


def test_explicit_false_and_launch_payload(tmp_path):
    args = benchmark.parse_args(["--ignore-eos", *benchmark.cli_values({
        "ignore-eos": False, "prompt-max-tokens": 0, "max-tokens": 1024})])
    assert not args.ignore_eos and args.prompt_max_tokens == 0
    settings = launch.LaunchSettings(target_model="target", draft_model="draft",
        draft_tokens=16, max_tokens=1024, prompt_max_tokens=0,
        prompt_capacity=5000, gpus="0", ignore_eos=args.ignore_eos)
    method = sweep.methods(["dflash-tbo"], sweep.MethodOptions())[0]
    command = launch.client_command(method, settings, dataset=tmp_path / "input.jsonl",
                                    concurrency=2, directory=tmp_path)
    assert "--no-ignore-eos" in command.argv and "--ignore-eos" not in command.argv
    assert command.argv[command.argv.index("--prompt-max-tokens") + 1] == "0"
    assert launch._context_capacity(settings, method) >= 5000 + 1024 + 16


@pytest.mark.parametrize("count,reason,valid", [(2,"stop",True), (1024,"length",True),
                                               (1025,"length",False), (2,"abort",False)])
def test_eos_completion_validation(count, reason, valid):
    metrics = client.MetricState()
    metrics.observe(dict(completion_tokens=count, finish_reason=dict(type=reason)), 1.)
    assert (metrics.error(1024, False) is None) == valid


def test_warmup_obeys_eos(monkeypatch, tmp_path):
    payloads = []
    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"meta_info": {
            "completion_tokens": 2, "finish_reason": {"type": "stop"}}})
    original = httpx.AsyncClient
    monkeypatch.setattr(client.httpx, "AsyncClient", lambda **kwargs:
        original(transport=httpx.MockTransport(respond), **kwargs))
    config = SimpleNamespace(warmup_concurrency=1, warmup_max_tokens=1024,
        temperature=0., top_p=1., ignore_eos=False, url="http://test",
        request_timeout_s=10, reset_psd_metrics=False, reset_verify_cut_metrics=False,
        cooldown_s=0)
    asyncio.run(client.warmup(config, sweep.LoadPoint(1, 1., 1), ["hello"], tmp_path))
    assert payloads[0]["sampling_params"]["ignore_eos"] is False
    assert payloads[0]["sampling_params"]["max_new_tokens"] == 1024


def test_report_counts_emitted_tokens_after_eos(tmp_path):
    method = "dflash+tbo+verify-cut"
    row = dict(request_index=0, error=None, completion_tokens=5, tpot_s=None)
    (tmp_path / f"{method}_c2.jsonl").write_text(json.dumps(row) + "\n")
    diagnostics = dict(actual_commits=7, eos_discarded_tokens=3,
        request_verify_rounds=1, verify_batch_histogram={"1": 1}, verify_positions=8,
        target_tp=1, draft_tp=1, lane_count=2)
    (tmp_path / "engine_diagnostics.json").write_text(json.dumps(diagnostics))
    raw = dict(label=method, max_concurrency=2, completed=1, num_requests=1,
        measurement_duration_s=2., output_throughput_tok_s=2.5,
        total_spec_verify_ct=1, mean_spec_cap_length=8., num_gpus=2)
    assert report.validate_case(raw, tmp_path, 1024, ignore_eos=False) == diagnostics
    with pytest.raises(ValueError, match="output length"):
        report.validate_case(raw, tmp_path, 1024, ignore_eos=True)


def test_eos_tail_and_mtbench_first_turn():
    members = {0: dict(stopped=False, ignore_eos=False)}
    batch = dict(ids=[0], output=[[1, 2, 99, 3, 4]])
    assert stop_at_eos(members, batch, [1], {99}) == 2
    assert batch["output"] == [[1, 2, 99]] and members[0]["stopped"]
    assert source_messages("mtbench", {"prompt": ["first", "follow-up"]}) == [
        dict(role="user", content="first")]


@pytest.mark.parametrize("config_name", ["qwen3-4b_fixed_batch_1024_4090_a10.toml", "qwen3-8b_fixed_batch_1024_4090_a10.toml"])
@pytest.mark.parametrize("role", ["target", "draft"])
def test_launcher_worker_argument_contract(config_name, role, tmp_path):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args
    from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler
    import msgspec

    config_path = Path(sweep.BENCH) / config_name
    config, _ = benchmark.config_values(["--config", str(config_path)])
    args = benchmark.parse_args(benchmark.cli_values(config["benchmark"]))
    # Keep the contract test independent of locally downloaded datasets.
    args.prompt_max_tokens = 818
    options = benchmark.method_options(args)
    settings = benchmark.launcher_for(args, options)
    settings = msgspec.structs.replace(settings, psd_cost_profile=None)
    method = sweep.methods(["dflash-tbo-verify-cut"], options)[0]
    command = launch.worker_command(role, method, settings, 32, directory=tmp_path)
    parsed = parse_args(list(command.argv[3:]))
    assert parsed.prefill_token_budget == (args.psd_prefill_token_budget or 8192)
    assert parsed.pending_packet_mib == (args.psd_pending_packet_mib or 1024)
    executor = SimpleNamespace(request_count=32, context_bytes_per_token=128,
        runner=SimpleNamespace(model_config=SimpleNamespace(hf_eos_token_id=[99])))
    scheduler = TwoMicroBatchScheduler(executor, None, parsed, 1, None)
    assert scheduler.prefill_token_budget == parsed.prefill_token_budget
    assert scheduler.pending_packet_bytes == parsed.pending_packet_mib * 1024**2


@pytest.mark.parametrize("flag,value", [("--prefill-token-budget", "0"),
                                       ("--pending-packet-mib", "0"),
                                       ("--pending-packet-mib", "1025")])
def test_worker_rejects_invalid_memory_budgets(flag, value):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args
    with pytest.raises(SystemExit) as error:
        parse_args(["--role", "target", "--host", "127.0.0.1",
                    "--max-running-requests", "32", "--context-capacity", "4096",
                    flag, value])
    assert error.value.code == 2


def test_calibration_prefill_respects_budgets_without_truncating():
    from sglang.srt.speculative.psd_tbo.calibration import prefill_chunk_size
    args = SimpleNamespace(prefill_token_budget=2048, pending_packet_mib=64)
    executor = SimpleNamespace(context_bytes_per_token=128)
    assert prefill_chunk_size(args, executor, 512) == 4
    assert prefill_chunk_size(args, executor, 4096) == 1
    args.pending_packet_mib = 1
    executor.context_bytes_per_token = 1024
    assert prefill_chunk_size(args, executor, 512) == 1
    with pytest.raises(ValueError, match="single profiling prompt"):
        prefill_chunk_size(args, executor, 4096)


def test_async_overlap_sweep_shares_profile_and_launches_both_modes(tmp_path):
    import msgspec
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-4b_fixed_batch_1024_4090_a10.toml")])
    config = dict(config["benchmark"])
    config.pop("psd-draft-head-overrides")
    args = benchmark.parse_args(benchmark.cli_values(config) + [
        "--methods", "dflash-tbo-verify-cut", "--draft-cut", "off",
    ])
    assert set(args.datasets) == {"gsm8k", "math500", "humaneval", "mbpp"}
    args.prompt_max_tokens = 818
    options = benchmark.method_options(args)
    off, on = sweep.methods(args.methods, options)
    assert off.name == "dflash+tbo+verify-cut" and on.name == off.name + "+async_overlap"
    assert launch.cost_profile_method(off) == launch.cost_profile_method(on)
    assert len(list(sweep.points([off, on], args.datasets, args.concurrency))) == 32
    run = benchmark.Run(root=tmp_path, launcher=benchmark.launcher_for(args, options),
                        datasets={}, psd_gpus=args.psd_gpus)
    settings = benchmark.settings_for(run, off)
    assert benchmark.psd_profile_binding(off, settings) == benchmark.psd_profile_binding(on, settings)
    settings = msgspec.structs.replace(settings, psd_cost_profile=tmp_path / "{method}_c{concurrency}.json")
    cost_path = tmp_path / "dflash+tbo+verify-cut_c128.json"
    legacy_path = tmp_path / "dflash+tbo+cut_c128.json"
    assert launch.cost_profile_path(off, settings, 128) == cost_path
    legacy_path.write_text("{}")
    assert launch.cost_profile_path(off, settings, 128) == legacy_path
    cost_path.write_text("{}")
    assert launch.cost_profile_path(off, settings, 128) == cost_path
    for mode, method in (("off", off), ("on", on)):
        for role in ("draft", "target"):
            cmd = launch.worker_command(role, method, settings, 128, directory=tmp_path)
            assert parse_worker(list(cmd.argv[3:])).async_overlap == mode


def test_native_draft_cut_switch_resets_metrics(tmp_path):
    sps = tmp_path / "sps.json"
    sps.write_text("{}")
    args = benchmark.parse_args([
        "--methods", "dflash-verify-cut", "--draft-cut", "off,on",
        "--dflash-draft-tokens", "16", "--prompt-max-tokens", "128",
        "--dflash-sps-table", str(sps),
    ])
    options = benchmark.method_options(args)
    variants = sweep.methods(args.methods, options)
    assert [m.name for m in variants] == ["dflash+verify-cut", "dflash+verify-cut+draft-cut"]
    settings = benchmark.launcher_for(args, options)
    for mode, method in zip(("off", "on"), variants):
        assert method.args[-2:] == ("--speculative-dflash-draft-cut", mode)
        assert "SGLANG_DFLASH_DRAFT_CUT_GRAPH" not in dict(method.env)
        command = launch.client_command(method, settings, dataset=sps,
                                        concurrency=32, directory=tmp_path)
        assert ("--reset-verify-cut-metrics" in command.argv) == (mode == "on")

    import msgspec

    explicit_metrics = msgspec.structs.replace(
        variants[0], args=variants[0].args + ("--speculative-verify-cut-metrics",),
    )
    command = launch.client_command(explicit_metrics, settings, dataset=sps,
                                    concurrency=32, directory=tmp_path)
    assert "--reset-verify-cut-metrics" in command.argv


def test_native_draft_cut_off_report_accepts_absent_probe_metrics(tmp_path):
    label = "dflash+verify-cut"
    raw = dict(label=label, max_concurrency=1, completed=1, num_requests=1,
               num_gpus=1, request_rate_rps=1., arrival_process="poisson",
               measurement_duration_s=1., output_throughput_tok_s=5.)
    point = {**raw, "engine": "sglang", "execution_mode": None}
    (tmp_path / f"{label}_c1.jsonl").write_text(json.dumps({
        "request_index": 0, "error": None, "completion_tokens": 5,
    }) + "\n")
    off = ("--speculative-dflash-draft-cut", "off")
    assert report.validate_case(raw, tmp_path, 16, point, method_args=off) is None
    with pytest.raises(ValueError, match="missing native draft-cut counters"):
        report.validate_case(raw, tmp_path, 16, point,
                             method_args=("--speculative-dflash-draft-cut", "on"))
    with pytest.raises(ValueError, match="missing native draft-cut counters"):
        report.validate_case(raw, tmp_path, 16, point,
                             method_args=off + ("--speculative-verify-cut-metrics",))


@pytest.mark.parametrize("probe,overlap,expected", [
    ("off", "off", "dflash+tbo+vc"),
    ("on", "off", "dflash+tbo+dc+vc"),
    ("off", "on", "dflash+tbo+vc+async"),
    ("on", "on", "dflash+tbo+dc+vc+async"),
])
def test_tbo_cut_ablation_labels(probe, overlap, expected):
    historical = f"dflash+tbo+cut+draft_probe-{probe}+async_overlap-{overlap}"
    reordered = f"dflash+tbo+verify-cut+async_overlap-{overlap}+draft-cut-{probe}"
    clean = canonical_label(historical)
    assert clean == canonical_label(reordered)
    assert "-off" not in clean and "-on" not in clean
    assert legend_label(clean) == legend_label(reordered) == expected


def test_resume_and_report_accept_valid_summary_without_point_json(tmp_path):
    method = sweep.methods(["ar"], sweep.MethodOptions())[0]
    settings = launch.LaunchSettings(target_model="target", draft_model="draft",
        draft_tokens=16, max_tokens=16, prompt_max_tokens=128, gpus="0")
    run = benchmark.Run(root=tmp_path / "r1", launcher=settings, datasets={},
                        num_requests=1, request_rate=1.0)
    case = benchmark.directory_for(run, "gsm8k", method, 1)
    case.mkdir(parents=True)
    request = dict(request_index=0, error=None, completion_tokens=5)
    (case / f"{method.name}_c1.jsonl").write_text(json.dumps(request) + "\n")
    point = benchmark.point_record(run, "gsm8k", method, 1)
    summary = {**point, "completed": 1, "measurement_duration_s": 1.0,
               "output_throughput_tok_s": 5.0}
    summary_path = sweep.summary_path(case, method)
    summary_path.write_text(json.dumps([summary]))
    point.update(repeat=1, path=str(case.relative_to(tmp_path)))
    (tmp_path / "experiment.json").write_text(json.dumps({
        "max_tokens": settings.max_tokens, "expected": [point],
    }))
    assert benchmark.reusable_point(run, "gsm8k", method, 1, case)
    result, = report.report_experiment(tmp_path, make_plots=False)
    assert result["output_throughput_tok_s"] == 5.0
    summary_path.write_text(json.dumps([{**summary, "completed": 0}]))
    assert not benchmark.reusable_point(run, "gsm8k", method, 1, case)


def test_fixed_batch_uses_one_cohort_and_native_admission_headroom(tmp_path, monkeypatch):
    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-8b_fixed_batch_1024_4090_a10.toml")])
    options = dict(config["benchmark"])
    options.pop("num-requests", None)
    argv = benchmark.cli_values(options) + [
        "--prompt-max-tokens", "818", "--no-ignore-eos", "--output-root", str(tmp_path),
    ]
    args = benchmark.parse_args(argv)
    assert args.fixed_batch and args.ignore_eos
    assert args.request_rate == float("inf")
    prepared_counts = []

    def prepare_dataset(args, root, dataset, count, *, dry_run):
        prepared_counts.append(count)
        return tmp_path / dataset

    monkeypatch.setattr(benchmark, "prepare_dataset", prepare_dataset)
    run = benchmark.build_run(args)
    assert prepared_counts == [128 + 32] * 4
    native = sweep.methods(["ar"], sweep.MethodOptions())[0]
    for c in args.concurrency:
        point = benchmark.load_for(run, c)
        assert point.num_requests == c
        assert benchmark.point_record(run, "math500", native, c)["fixed_batch"]
        command, = launch.commands(native, run.launcher, c, directory=tmp_path)
        assert command.argv[command.argv.index("--max-running-requests") + 1] == str(c + 1)
        assert command.argv[command.argv.index("--cuda-graph-max-bs-decode") + 1] == str(c)
        assert command.argv[command.argv.index("--min-free-slots-delay") + 1] == "1"
        monkeypatch.setattr(launch, "_answers", lambda url: {"max_running_requests": c + 1})
        launch._identify(native, run.launcher, c, {})
        client_command = launch.client_command(
            native, run.launcher, dataset=run.datasets["math500"], concurrency=c,
            directory=tmp_path, point=point,
        )
        assert client_command.argv[client_command.argv.index("--load-points") + 1] == f"{c}:inf:{c}"
        assert "--fixed-batch" in client_command.argv and "--ignore-eos" in client_command.argv

    old_args = benchmark.parse_args(argv + ["--no-fixed-batch", "--num-requests", "256"])
    old_run = benchmark.build_run(old_args)
    assert not old_run.launcher.ignore_eos
    assert benchmark.load_for(old_run, 128).num_requests == 256
    assert "fixed_batch" not in benchmark.point_record(old_run, "math500", native, 128)
    old_command, = launch.commands(native, old_run.launcher, 128, directory=tmp_path)
    assert old_command.argv[old_command.argv.index("--max-running-requests") + 1] == "128"
    assert "--min-free-slots-delay" not in old_command.argv
    monkeypatch.setattr(launch, "_answers", lambda url: {"max_running_requests": 128})
    launch._identify(native, old_run.launcher, 128, {})


def test_qwen3_8b_selects_eight_methods_and_resolves_draft_heads(tmp_path, capsys):
    import msgspec
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-8b_fixed_batch_1024_4090_a10.toml")])
    sps = tmp_path / "sps.json"
    sps.write_text("{}")
    argv = benchmark.cli_values(config["benchmark"]) + [
        "--dflash-sps-table", str(sps), "--prompt-max-tokens", "818",
        "--psd-cost-profile", str(tmp_path / "{method}_c{concurrency}{draft_head_suffix}.json"),
    ]
    args = benchmark.parse_args(argv)
    options = benchmark.method_options(args)
    variants = sweep.methods(args.methods, options, selected_labels=args.method_labels)
    assert [m.name for m in variants] == [
        "AR", "dflash", "dflash+verify-cut", "dflash+tbo", "dflash+verify-cut+draft-cut",
        "dflash+tbo+verify-cut", "dflash+tbo+verify-cut+async_overlap",
        "dflash+tbo+verify-cut+draft-cut+async_overlap",
    ]
    assert args.datasets == ("humaneval", "mbpp", "math500", "gsm8k")
    assert len(list(sweep.points(variants, args.datasets, args.concurrency))) == 128
    assert variants[-3].args[-4:] == ("--draft-cut", "off", "--async_overlap", "off")
    assert variants[-2].args[-4:] == ("--draft-cut", "off", "--async_overlap", "on")
    assert variants[-1].args[-4:] == ("--draft-cut", "on", "--async_overlap", "on")
    with pytest.raises(ValueError, match="not available"):
        sweep.methods(args.methods, options, selected_labels=("dflash+tbo+verify-cut+eager",))

    settings = benchmark.launcher_for(args, options)
    remote = [m for m in variants if m.engine == "psd"]
    for method, expected in zip(remote, ("torch", "torch", "torch", "fused")):
        for role in ("target", "draft"):
            command = launch.worker_command(role, method, settings, 128, directory=tmp_path)
            assert parse_worker(list(command.argv[3:])).draft_head == expected

    off, on, combined = remote[-3:]
    torch_path = launch.cost_profile_path(off, settings, 128)
    assert torch_path == launch.cost_profile_path(on, settings, 128)
    assert launch.cost_profile_path(combined, settings, 128) == torch_path.with_stem(
        torch_path.stem + "_fused256"
    )
    assert benchmark.psd_profile_binding(off, settings) == benchmark.psd_profile_binding(on, settings)
    assert benchmark.psd_profile_binding(combined, settings)["settings"]["psd_draft_head"] == "fused"

    assert launch.psd_draft_head(combined, settings) == "fused"
    baseline = msgspec.structs.replace(combined, psd_draft_head=None)
    assert launch.psd_draft_head(baseline, settings) == "torch"
    fused_settings = msgspec.structs.replace(settings, psd_draft_head="fused")
    assert launch.psd_draft_head(baseline, fused_settings) == "fused"

    # Isolated VC costs share a path across async schedules, but never across heads.
    dry = benchmark.parse_args(argv + ["--dry-run"])
    assert benchmark.profile_psd(dry, reuse=True) == 0
    profiles = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Profile ")]
    assert len(profiles) == 8
    assert sum(line.endswith("_fused256.json") for line in profiles) == 4

    labels = ",".join(method.name for method in remote[:-1])
    baseline_args = benchmark.parse_args(argv + ["--method-labels", labels, "--dry-run"])
    methods = sweep.methods(baseline_args.methods, benchmark.method_options(baseline_args),
                            selected_labels=baseline_args.method_labels)
    assert methods == remote[:-1]
    assert len(list(sweep.points(methods, args.datasets, args.concurrency))) == 48
    assert benchmark.profile_psd(baseline_args, reuse=True) == 0
    profiles = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Profile ")]
    assert len(profiles) == 4
    assert all(not line.endswith("_fused256.json") for line in profiles)


def test_tp2_implicit_or_explicit_async_off_launches_the_same_worker(tmp_path):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-8b_fixed_batch_1024_4090_a10.toml")])
    config = config["benchmark"].copy()
    assert config.pop("async_overlap") == ["off", "on"]
    config.pop("psd-draft-head-overrides")
    argv = benchmark.cli_values(config) + [
        "--methods", "dflash-tbo,dflash-tbo-verify-cut", "--prompt-max-tokens", "818",
    ]
    args = benchmark.parse_args(argv)
    opts = benchmark.method_options(args)
    implicit = sweep.methods(args.methods, opts)
    paired = benchmark.method_options(benchmark.parse_args(argv + ["--async_overlap", "off,on"]))
    explicit = sweep.methods(args.methods, paired)
    assert implicit == [method for method in explicit if not method.name.endswith("+async_overlap")]

    run = benchmark.Run(root=tmp_path, launcher=benchmark.launcher_for(args, opts),
                        datasets={}, psd_gpus=args.psd_gpus)
    for method in explicit:
        for role in ("target", "draft"):
            settings = benchmark.settings_for(run, method)
            cmd = launch.worker_command(role, method, settings, 128, directory=tmp_path)
            worker = parse_worker(list(cmd.argv[3:]))
            assert worker.target_tp == 2
            if method.name == "dflash+tbo":
                assert worker.async_overlap is None
            else:
                assert worker.async_overlap == ("on" if method.name.endswith("+async_overlap") else "off")
    with pytest.raises(SystemExit):
        benchmark.parse_args(argv + ["--async_overlap", "default"])


@pytest.mark.parametrize("graph_role", ["draft", "target"])
def test_disabling_either_cuda_graph_disables_async_mode_on_both_workers(tmp_path, graph_role):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-8b_fixed_batch_1024_4090_a10.toml")])
    config = config["benchmark"].copy()
    config.pop("async_overlap")
    config.pop("psd-draft-head-overrides")
    argv = benchmark.cli_values(config) + [
        "--methods", "dflash-tbo-verify-cut", "--draft-cut", "off",
        f"--disable-{graph_role}-cuda-graph", "--prompt-max-tokens", "818",
    ]
    args = benchmark.parse_args(argv)
    opts = benchmark.method_options(args)
    method, = sweep.methods(args.methods, opts)
    run = benchmark.Run(root=tmp_path, launcher=benchmark.launcher_for(args, opts),
                        datasets={}, psd_gpus=args.psd_gpus)
    for role in ("target", "draft"):
        cmd = launch.worker_command(role, method, benchmark.settings_for(run, method), 128,
                                    directory=tmp_path)
        assert parse_worker(list(cmd.argv[3:])).async_overlap is None

    requested = benchmark.parse_args(argv + ["--async_overlap", "off,on"])
    with pytest.raises(ValueError, match="both CUDA graphs"):
        sweep.methods(requested.methods, benchmark.method_options(requested))


@pytest.mark.parametrize("baseline", [None, "off"])
def test_report_compares_async_on_only_with_measured_off(baseline):
    def observation(label, mode, rate):
        return [(dict(label=label, async_overlap=mode, output_throughput_tok_s=rate,
                      measurement_duration_s=1, num_gpus=3), None)]
    name = "dflash+tbo+verify-cut+draft-cut"
    enabled = name + "+async_overlap"
    rows = report.aggregate({("gsm8k", name, 32): observation(name, baseline, 100),
                             ("gsm8k", enabled, 32): observation(enabled, "on", 110)})
    on = next(row for row in rows if row["label"] == enabled)
    if baseline == "off":
        assert on["speedup_vs_async_off"] == pytest.approx(1.1)
    else:
        assert "speedup_vs_async_off" not in on
    assert "speedup_vs_default_schedule" not in on


def test_remote_draft_head_binds_profile_and_worker(tmp_path):
    import msgspec
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker
    from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT

    config, _ = benchmark.config_values([
        "--config", str(sweep.BENCH / "qwen3-4b_fixed_batch_1024_4090_a10.toml")
    ])
    args = benchmark.parse_args(benchmark.cli_values(config["benchmark"]) + [
        "--prompt-max-tokens", "818",
    ])
    opts = benchmark.method_options(args)
    torch = benchmark.launcher_for(args, opts)
    variants = sweep.methods(["dflash-tbo-verify-cut"], opts)
    assert [launch.psd_draft_head(variant, torch) for variant in variants] == [
        "torch", "torch", "torch", "fused",
    ]
    method = variants[0]
    settings = msgspec.structs.replace(torch, psd_draft_head="fused")
    for mode, variant, suffix in (("fused", settings, "_fused256"), ("torch", torch, "")):
        assert benchmark.psd_profile_binding(method, variant)["settings"]["psd_draft_head"] == mode
        profile_path = launch.cost_profile_path(method, variant, 128)
        assert profile_path.name == f"dflash+tbo+verify-cut_c128{suffix}.json"
        for role in ("target", "draft"):
            command = launch.worker_command(role, method, variant, 128, directory=tmp_path)
            assert parse_worker(list(command.argv[3:])).draft_head == mode

    sample = [{"batch_size": 1, "context": 128, "length": 1, "milliseconds": 1.0}]
    historical_binding = benchmark.psd_profile_binding(method, torch)
    historical_binding["settings"].pop("psd_draft_head")
    stock = dict(
        format=PROFILE_FORMAT, target_model=settings.target_model,
        draft_model=method.draft_model, draft_algorithm=method.draft_algorithm,
        block_size=method.draft_tokens, target_tp=1, execution_mode=method.execution_mode,
        microbatch=64, context_capacity=launch._context_capacity(settings, method),
        verify=sample, draft=sample, overlap_draft=sample, benchmark_binding=historical_binding,
    )
    benchmark.validate_psd_profile(stock, method, torch, 128)
    with pytest.raises(ValueError, match="draft_head mismatch: saved 'torch', expected 'fused'"):
        benchmark.validate_psd_profile(stock, method, settings, 128)
    fused = {**stock, "draft_head": "fused", "benchmark_binding": benchmark.psd_profile_binding(method, settings)}
    benchmark.validate_psd_profile(fused, method, settings, 128)
    sampled = msgspec.structs.replace(settings, temperature=0.7, top_p=0.9)
    assert launch.cost_profile_path(method, sampled, 128).name == "dflash+tbo+verify-cut_c128_fused256_target_t0.7_p0.9.json"
    draft = launch.worker_command("draft", method, sampled, 128, directory=tmp_path)
    assert "--profile-temperature" not in draft.argv
    command = launch.worker_command("target", method, sampled, 128, directory=tmp_path)
    assert command.argv[command.argv.index("--profile-temperature") + 1] == "0.7"
    assert command.argv[command.argv.index("--profile-top-p") + 1] == "0.9"
    with pytest.raises(ValueError, match="profile_temperature mismatch"):
        benchmark.validate_psd_profile(fused, method, sampled, 128)
    sampled_profile = {
        **fused, "profile_temperature": 0.7, "profile_top_p": 0.9,
        "benchmark_binding": benchmark.psd_profile_binding(method, sampled),
    }
    benchmark.validate_psd_profile(sampled_profile, method, sampled, 128)
    with pytest.raises(ValueError, match="profile_top_p mismatch"):
        benchmark.validate_psd_profile(sampled_profile, method, msgspec.structs.replace(sampled, top_p=0.8), 128)
    with pytest.raises(ValueError, match="draft_head mismatch: saved 'fused', expected 'torch'"):
        benchmark.validate_psd_profile(fused, method, torch, 128)


def test_tbo_draft_cut_switch_and_cost_profile_binding(tmp_path):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    common = ["--dflash-draft-tokens", "16", "--psd-dflash-backend", "dflash",
              "--draft-cut", "off,on"]
    args = benchmark.parse_args(common + ["--methods", "dflash-tbo-verify-cut"])
    off, on = sweep.methods(args.methods, benchmark.method_options(args))
    assert [m.name for m in (off, on)] == [
        "dflash+tbo+verify-cut", "dflash+tbo+verify-cut+draft-cut",
    ]
    assert launch.cost_profile_method(off) == launch.cost_profile_method(on)
    settings = launch.LaunchSettings(target_model="target", draft_model="draft",
        draft_tokens=16, max_tokens=1024, prompt_max_tokens=128, gpus="0")
    for mode, method in (("off", off), ("on", on)):
        assert method.args[-4:] == ("--draft-cut", mode, "--async_overlap", "off")
        for role in ("target", "draft"):
            command = launch.worker_command(role, method, settings, 32, directory=tmp_path)
            assert parse_worker(list(command.argv[3:])).draft_cut == mode

    sps = tmp_path / "sps.json"
    sps.write_text("{}")
    args = benchmark.parse_args(common + ["--methods", "dflash-verify-cut,dflash-tbo-verify-cut",
                                         "--dflash-sps-table", str(sps)])
    assert sweep.methods(args.methods, benchmark.method_options(args))[-2:] == [off, on]
