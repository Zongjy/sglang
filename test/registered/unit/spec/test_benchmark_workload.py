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


@pytest.mark.parametrize("config_name", ["qwen3-4b_all_4090_a10.toml", "qwen3-8b_all_4090_a10.toml"])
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

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-4b_all_4090_a10.toml")])
    args = benchmark.parse_args(benchmark.cli_values(config["benchmark"]) + [
        "--methods", "dflash-tbo-verify-cut", "--draft-cut", "off",
    ])
    assert set(args.datasets) == {"gsm8k", "math500", "humaneval", "mbpp", "sharegpt"}
    args.prompt_max_tokens = 818
    options = benchmark.method_options(args)
    off, on = sweep.methods(args.methods, options)
    assert off.name == "dflash+tbo+verify-cut" and on.name == off.name + "+async_overlap"
    assert launch.cost_profile_method(off) == launch.cost_profile_method(on)
    assert len(list(sweep.points([off, on], args.datasets, args.concurrency))) == 40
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


def test_async_resume_only_adds_requested_modes():
    off = dict(path="r1/old", label="dflash+tbo+verify-cut+draft-cut-off", identity_sha256="original")
    on = dict(path="r1/new", label="dflash+tbo+verify-cut+async_overlap", identity_sha256="new")
    saved = dict(expected=[off], resolved_args=dict(seed=1))
    expanded = dict(expected=[off, on], resolved_args=dict(seed=1, async_overlap=["off", "on"]))
    assert benchmark.extends_async_sweep(saved, expanded)
    for records in ([on], [dict(off, identity_sha256="changed"), on], [off, on, on],
                    [off, dict(on, label="dflash+tbo+verify-cut")]):
        assert not benchmark.extends_async_sweep(saved, dict(expanded, expected=records))
    assert not benchmark.extends_async_sweep(saved, dict(expanded, resolved_args=dict(seed=2)))


def test_tp2_default_schedule_keeps_original_worker_command():
    import msgspec

    config, _ = benchmark.config_values(["--config", str(sweep.BENCH / "qwen3-8b_all_4090_a10.toml")])
    args = benchmark.parse_args(benchmark.cli_values(config["benchmark"]))
    opts = benchmark.method_options(args)
    original = sweep.methods(["dflash-tbo-verify-cut"], msgspec.structs.replace(opts, async_overlap=None))
    variants = sweep.methods(["dflash-tbo-verify-cut"], opts)
    assert [method for method in variants if "--async_overlap" not in method.args] == original
    enabled = [method for method in variants if "--async_overlap" in method.args]
    assert [method.name for method in enabled] == [method.name + "+async_overlap" for method in original]
    assert all(method.args[-2:] == ("--async_overlap", "on") for method in enabled)


@pytest.mark.parametrize("baseline,field", [(None, "speedup_vs_default_schedule"),
                                            ("off", "speedup_vs_async_overlap_off")])
def test_report_compares_actual_async_schedules(baseline, field):
    def observation(label, mode, rate):
        return [(dict(label=label, async_overlap=mode, output_throughput_tok_s=rate,
                      measurement_duration_s=1, num_gpus=3), None)]
    name = "dflash+tbo+verify-cut+draft-cut"
    enabled = name + "+async_overlap"
    rows = report.aggregate({("gsm8k", name, 32): observation(name, baseline, 100),
                             ("gsm8k", enabled, 32): observation(enabled, "on", 110)})
    on = next(row for row in rows if row["label"] == enabled)
    assert on[field] == pytest.approx(1.1)
    assert set(on) & {"speedup_vs_default_schedule", "speedup_vs_async_overlap_off"} == {field}


def test_remote_draft_head_binds_profile_and_worker():
    import msgspec
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    config, _ = benchmark.config_values([
        "--config", str(sweep.BENCH / "qwen3-4b_all_4090_a10.toml")
    ])
    args = benchmark.parse_args(benchmark.cli_values(config["benchmark"]) + [
        "--psd-draft-head", "fused",
    ])
    opts = benchmark.method_options(args)
    settings = benchmark.launcher_for(args, opts)
    method = sweep.methods(["dflash-tbo-verify-cut"], opts)[0]
    unfused = msgspec.structs.replace(settings, psd_draft_head=None)
    assert "psd_draft_head" not in benchmark.json_value(unfused)
    assert benchmark.psd_profile_binding(method, settings)["settings"]["psd_draft_head"] == "fused"
    for role in ("target", "draft"):
        command = launch.worker_command(role, method, settings, 128, directory=Path("/tmp"))
        assert parse_worker(list(command.argv[3:])).draft_head == "fused"


def test_tbo_draft_cut_switch_and_cost_profile_binding(tmp_path):
    from sglang.srt.speculative.psd_tbo.__main__ import parse_args as parse_worker

    common = ["--dflash-draft-tokens", "16", "--psd-dflash-backend", "dflash",
              "--draft-cut", "off,on", "--async_overlap", "off"]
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
