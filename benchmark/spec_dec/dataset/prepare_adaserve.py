"""Prepare Alpaca and the public AdaServe trace without changing existing data.

HumanEval and CNNDM are already bundled in this benchmark. Alpaca conversion
reuses the existing dataset formatter; downloads need no GPU or HF dependency.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from convert_eval_datasets_to_jsonl import format_alpaca


ARTIFACT_COMMIT = "dbae1c30319f70c73b0f512ba2e5710003382786"
TRACE_URL = (f"https://raw.githubusercontent.com/zikun-li/AdaServe-Artifact-Evaluation/{ARTIFACT_COMMIT}"
             "/exps/fig8%2C9/emission_rps4.0_ol256.json")
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.dataset_dir
    root.mkdir(parents=True, exist_ok=True)
    for name in ("humaneval.jsonl", "CNNDM.jsonl"):
        if not (root / name).is_file() or not (root / name).stat().st_size:
            raise SystemExit(f"Missing existing benchmark dataset: {root / name}")
    sources = {}
    alpaca = root / "alpaca.jsonl"
    if not alpaca.exists():
        print(f"Downloading Alpaca from {ALPACA_URL}", flush=True)
        data = urlopen(ALPACA_URL, timeout=30).read()
        rows = json.loads(data)
        text = "".join(json.dumps(dict(turns=format_alpaca(row)), ensure_ascii=False) + "\n" for row in rows)
        atomic_write(alpaca, text)
        sources[alpaca.name] = dict(url=ALPACA_URL, raw_sha256=hashlib.sha256(data).hexdigest(), rows=len(rows))
    trace = root / "adaserve_trace.json"
    if not trace.exists():
        print(f"Downloading pinned AdaServe trace from {TRACE_URL}", flush=True)
        data = urlopen(TRACE_URL, timeout=30).read()
        rows = json.loads(data)
        assert rows and all("emission_time_ms" in row and "slo_ratio" in row for row in rows)
        atomic_write(trace, data.decode())
        sources[trace.name] = dict(url=TRACE_URL, artifact_commit=ARTIFACT_COMMIT, rows=len(rows))
    manifest = root / "adaserve_sources.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    for path in (root / "humaneval.jsonl", root / "CNNDM.jsonl", alpaca, trace):
        if not path.stat().st_size:
            raise SystemExit(f"Empty dataset: {path}; remove the incomplete download and rerun")
        info = previous.get(path.name, dict(preexisting=path.name not in sources))
        info.update(sources.get(path.name, {}), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        previous[path.name] = info
        print(f"Ready: {path}", flush=True)
    atomic_write(manifest, json.dumps(previous, indent=2) + "\n")


if __name__ == "__main__":
    main()
