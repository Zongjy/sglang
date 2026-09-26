#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$ROOT_DIR/../.." && pwd)
exec "${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}" "$ROOT_DIR/run_benchmark_psd_tbo.py" "$@"
