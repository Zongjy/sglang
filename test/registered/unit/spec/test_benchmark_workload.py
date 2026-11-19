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
        request_timeout_s=10, reset_psd_metrics=False, reset_cut_metrics=False,
        cooldown_s=0)
    asyncio.run(client.warmup(config, sweep.LoadPoint(1, 1., 1), ["hello"], tmp_path))
    assert payloads[0]["sampling_params"]["ignore_eos"] is False
    assert payloads[0]["sampling_params"]["max_new_tokens"] == 1024


def test_report_counts_emitted_tokens_after_eos(tmp_path):
    method = "dflash+tbo+cut"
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


@pytest.mark.parametrize("config_name", ["qwen3-4b_2gpu.toml", "qwen3-8b_3gpu.toml"])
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
    method = sweep.methods(["dflash-tbo-cut"], options)[0]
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
