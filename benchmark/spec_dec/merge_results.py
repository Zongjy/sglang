#!/usr/bin/env python3
"""Copy completed sweep points into a traceable, self-contained result directory."""

import argparse
import csv
import hashlib
import json
import shlex
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def commands(path):
    result = []
    for line in path.read_text().splitlines():
        words = shlex.split(line)
        wrapper = next((word for word in words if word.startswith('{"command":')), None)
        result.append(json.loads(wrapper)["command"] if wrapper else words)
    return result


def option(words, name, default=None):
    return words[words.index(name) + 1] if name in words else default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    rows, points, seen, source_records = [], [], set(), []
    workload_signatures = {}
    for root_arg in args.roots:
        root = root_arg.resolve()
        source_csv = list(csv.DictReader((root / "summary.csv").open()))
        expected = {(row["dataset"], row["label"], int(row["max_concurrency"])): row for row in source_csv}
        source_points = []
        for summary in sorted(root.glob("*/*/*/*_summary.json")):
            dataset, label, directory, _ = summary.relative_to(root).parts
            source_dir = summary.parent
            if (source_dir / "FAILED").exists():
                raise ValueError(f"FAILED marker remains: {source_dir}")
            row = json.loads(summary.read_text())
            if isinstance(row, list):
                if len(row) != 1:
                    raise ValueError(f"Expected exactly one load point: {summary}")
                row = row[0]
            concurrency = int(row["max_concurrency"])
            key = (dataset, label, concurrency)
            if key in seen:
                raise ValueError(f"Duplicate experiment point: {key}")
            seen.add(key)
            if row["completed"] != row["num_requests"]:
                raise ValueError(f"Incomplete point: {key}")
            if row["num_requests"] != 4 * concurrency or row["request_rate_rps"] != concurrency / 2:
                raise ValueError(f"Unexpected load shape: {key}")
            if key not in expected:
                raise ValueError(f"Point absent from source summary.csv: {key}")
            for name, value in row.items():
                if str(value) != expected[key].get(name):
                    # JSON uses None while CSV represents it as an empty cell.
                    if not (value is None and expected[key].get(name) == ""):
                        raise ValueError(f"Source JSON/CSV disagree: {key}, {name}")
            launch = commands(source_dir / "command.sh")
            client = next(words for words in launch if "--load-points" in words)
            client_settings = {name: option(client, name) for name in (
                "--tokenizer", "--load-points", "--max-tokens", "--prompt-max-tokens", "--temperature", "--seed")}
            if client_settings != {"--tokenizer": "Qwen/Qwen3-8B", "--load-points": f"{concurrency}:{concurrency // 2}:{4 * concurrency}",
                                   "--max-tokens": "1024", "--prompt-max-tokens": "2048", "--temperature": "0", "--seed": "1"}:
                raise ValueError(f"Unexpected client configuration: {key}, {client_settings}")
            raw = next(source_dir.glob("*_c*.jsonl"))
            requests = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
            if len(requests) != row["num_requests"]:
                raise ValueError(f"Wrong raw request count: {key}")
            requests.sort(key=lambda request: request["request_index"])
            if [request["request_index"] for request in requests] != list(range(row["num_requests"])):
                raise ValueError(f"Missing or duplicate raw requests: {key}")
            if any(request.get("error") or request["completion_tokens"] != 1024 for request in requests):
                raise ValueError(f"Failed or shortened output: {key}")
            signature = [(request["prompt_tokens"], request["scheduled_offset_s"]) for request in requests]
            workload_key = (dataset, concurrency)
            if workload_key in workload_signatures and workload_signatures[workload_key] != signature:
                raise ValueError(f"Prompt lengths or scheduled arrivals disagree across methods: {key}")
            workload_signatures[workload_key] = signature
            engine = next(words for words in launch if "--load-points" not in words)
            target_tp = int(option(engine, "--target-tp", option(engine, "--tp-size", option(engine, "--tensor-parallel-size", 1))))
            participant_count = target_tp + 1 if "--execution-mode" in engine else target_tp
            if int(row.get("num_gpus", participant_count)) != participant_count or participant_count != 2:
                raise ValueError(f"Unexpected GPU topology: {key}, {participant_count}")
            row.update(dataset=dataset, label=label, num_gpus=participant_count,
                       source_run=root.name, source_point=str(source_dir),
                       target_tp=target_tp, remote_draft_gpus=1 if "--execution-mode" in engine else 0,
                       draft_block_size=option(engine, "--block-size", option(engine, "--speculative-num-draft-tokens", "")))
            rows.append(row)
            points.append((source_dir, Path(dataset) / label / directory))
            source_points.append({"dataset": dataset, "label": label, "concurrency": concurrency,
                                  "source_point": str(source_dir), "summary_sha256": sha256(summary),
                                  "command_sha256": sha256(source_dir / "command.sh"),
                                  "raw_requests_sha256": sha256(raw), "client_settings": client_settings,
                                  "explicit_ignore_eos": "--ignore-eos" in client,
                                  "target_tp": target_tp, "num_gpus": participant_count})
        if len(source_points) != len(expected):
            raise ValueError(f"Source summary has missing or extra points: {root}")
        source_records.append({"root": str(root), "name": root.name,
                               "summary_sha256": sha256(root / "summary.csv"), "points": source_points})
    labels = sorted({row["label"] for row in rows})
    expected_keys = {(dataset, label, concurrency) for dataset in ("math500", "sharegpt")
                     for label in labels for concurrency in (4, 8, 16, 32, 64, 128)}
    if seen != expected_keys:
        raise ValueError(f"Incomplete label/concurrency coverage: missing={expected_keys - seen}")
    output.mkdir(parents=True)
    for source_dir, relative in points:
        shutil.copytree(source_dir, output / relative)
    for root_arg in args.roots:
        root = root_arg.resolve()
        provenance = output / "provenance" / root.name
        provenance.mkdir(parents=True)
        for source in root.iterdir():
            if source.is_file():
                shutil.copy2(source, provenance / source.name)
            elif source.name == "datasets" or source.name.startswith("rerun_c128"):
                shutil.copytree(source, provenance / source.name)
    rows.sort(key=lambda row: (row["dataset"], row["label"], row["max_concurrency"]))
    write_csv(output / "summary.csv", rows)
    coverage = Counter((row["dataset"], row["label"]) for row in rows)
    write_csv(output / "coverage.csv", [{"dataset": dataset, "label": label, "points": count,
                                         "concurrency": "4,8,16,32,64,128"}
                                        for (dataset, label), count in sorted(coverage.items())])
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "sources": source_records,
                "points": len(rows), "labels": labels, "datasets": ["math500", "sharegpt"],
                "concurrency": [4, 8, 16, 32, 64, 128], "all_requests_completed": True,
                "all_points_use_two_gpus": True, "total_requests": sum(row["num_requests"] for row in rows),
                "all_request_outputs_1024_tokens": True, "prompt_lengths_and_arrival_schedules_match": True,
                "notes": ["Serial baselines use target TP=2; PSD/SBO-spectre use target TP=1 plus a remote drafter GPU.",
                          "The two Standalone+SBO-spectre C=128 points were rerun after independent native KV profiling was restored.",
                          "Other points retain their historical measurements; this is a merged dataset, not a rerun of every method.",
                          "Mean accept length includes the target bonus token; different draft lengths are not equal acceptance probabilities.",
                          "Strict token-for-token AR numerical equivalence has not been fully established for the remote PSD implementation."]}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    readme = "合并了 GPU07-R 当前保留的两个正式实验目录，共 10 个 label、120 个点。\n\n"
    readme += "每个 label 在 math500/sharegpt 上包含 C=4,8,16,32,64,128；QPS=C/2、请求数=4C、max_tokens=1024、prompt_max_tokens=2048、temperature=0、seed=1。\n\n"
    readme += "summary.csv 是总表；math500/ 和 sharegpt/ 保存逐请求 JSONL、summary、启动命令和日志；provenance/ 保存源目录总表、数据集与补跑前失败日志；manifest.json 记录来源、SHA256 和配置；coverage.csv 检查覆盖范围。\n\n"
    readme += "所有点共使用 2 张 GPU。串行 baseline 的 target 使用 TP=2，PSD/SBO-spectre 使用 target TP=1 + 独立 drafter GPU；该拓扑差异保留在总表中。此次只补跑 Standalone+SBO-spectre 两个 C=128，其余点保持原测量。\n\n"
    readme += "accept length 为每次验证平均推进 token 数（含 target bonus），不是接受概率。不同 draft length 的数值不能直接解释为预测准确率。远程 PSD 的严格 AR 数值等价性仍未完全验证。\n\n"
    readme += "重新画图：\n\n```bash\n.venv/bin/python benchmark/spec_dec/plot_performance.py " + str(output / "summary.csv") + " --legend-outside --accept-length\n```\n"
    (output / "README.md").write_text(readme)
    print(json.dumps({"output": str(output), "points": len(rows), "labels": labels,
                      "requests": manifest["total_requests"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
