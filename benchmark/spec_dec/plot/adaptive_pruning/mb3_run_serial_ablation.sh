#!/usr/bin/env bash
# MB-3 Reproducible Single-Variable Serial Ablation Suite (Qwen3-8B, 2x4090, fused head)
#
# Runs 7 strictly controlled groups on the committed HEAD:
#   01_dcut          : Full LM-Head baseline (exact D-Cut)
#   02_onestage_t1   : One-Stage history (last step t=1, no Stage 2)
#   03_onestage_t4   : One-Stage history (recent t=4 avg len, no Stage 2)
#   04_v1_intuitive  : Intuitive 2-stage (t=4 avg len, mean impute, unpriced R = sum(Q-P)+)
#   05_v2_nopack     : V2-Online (t=4 avg len, mean impute, priced plateau (R,K), no free-slot packing)
#   06_v2_full       : V2-Online FULL default (t=4 avg len + free-slot packing + dense guard + priced (R,K))
#   07_v2_boundary   : Sensitivity: V2-Online FULL with boundary imputation instead of mean
#
# Usage:
#   bash mb3_run_serial_ablation.sh              # default n=768, C=64,128,256
#   NUM_REQS=512 CONC=128,256 bash mb3_run_serial_ablation.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEC_DEC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_DIR="$(cd "$SPEC_DEC_DIR/../.." && pwd)"
PY="${PY:-$REPO_DIR/.venv/bin/python}"
CFG="${CFG:-$SPEC_DEC_DIR/results/qwen3-8b_ablation_serial/ablation.toml}"
OUT_ROOT="${OUT_ROOT:-$SPEC_DEC_DIR/results/paper_mb3_serial}"
DATASETS="${DATASETS:-gsm8k,sharegpt}"
CONC="${CONC:-64,128,256}"
NUM_REQS="${NUM_REQS:-768}"

mkdir -p "$OUT_ROOT"
{
  echo "timestamp=$(date -Iseconds)"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "git_dirty=$(git -C "$REPO_DIR" status --porcelain | wc -l)"
  echo "datasets=$DATASETS"
  echo "concurrency=$CONC"
  echo "num_requests=$NUM_REQS"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
} > "$OUT_ROOT/META.txt"

cd "$SPEC_DEC_DIR"

run_group() {
  local name="$1"
  shift
  echo "============================================================"
  echo "[$(date "+%H:%M:%S")] Running MB-3 group: $name ($*)"
  echo "============================================================"
  env "$@" "$PY" run_benchmark.py run \
    --config "$CFG" \
    --datasets "$DATASETS" \
    --concurrency "$CONC" \
    --num-requests "$NUM_REQS" \
    --no-plot \
    --resume \
    --output-root "$OUT_ROOT/$name"
}

run_group "01_dcut"         SGLANG_DRAFT_CUT_ABLATION=dense
run_group "02_onestage_t1"  SGLANG_DRAFT_CUT_ABLATION=onestage     SGLANG_DRAFT_CUT_HIST_T=1 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=0 SGLANG_DRAFT_CUT_DENSE_GUARD=0
run_group "03_onestage_t4"  SGLANG_DRAFT_CUT_ABLATION=onestage     SGLANG_DRAFT_CUT_HIST_T=4 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=0 SGLANG_DRAFT_CUT_DENSE_GUARD=0
run_group "04_v1_intuitive" SGLANG_DRAFT_CUT_ABLATION=v1_intuitive SGLANG_DRAFT_CUT_HIST_T=4 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=0 SGLANG_DRAFT_CUT_DENSE_GUARD=0 SGLANG_DRAFT_CUT_IMPUTE=mean
run_group "05_v2_nopack"    SGLANG_DRAFT_CUT_ABLATION=v2_online    SGLANG_DRAFT_CUT_HIST_T=4 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=0 SGLANG_DRAFT_CUT_DENSE_GUARD=1 SGLANG_DRAFT_CUT_IMPUTE=mean
run_group "06_v2_full"      SGLANG_DRAFT_CUT_ABLATION=v2_online    SGLANG_DRAFT_CUT_HIST_T=4 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=1 SGLANG_DRAFT_CUT_DENSE_GUARD=1 SGLANG_DRAFT_CUT_IMPUTE=mean
run_group "07_v2_boundary"  SGLANG_DRAFT_CUT_ABLATION=v2_online    SGLANG_DRAFT_CUT_HIST_T=4 SGLANG_DRAFT_CUT_P_MODE=len SGLANG_DRAFT_CUT_PACK_FREE=1 SGLANG_DRAFT_CUT_DENSE_GUARD=1 SGLANG_DRAFT_CUT_IMPUTE=boundary

echo "Exporting master CSV..."
"$PY" "$SCRIPT_DIR/export_ablation_csv.py" \
  --serial-root "$OUT_ROOT" \
  --out-dir "$SCRIPT_DIR/data_paper_mb3"

echo "ALL MB-3 GROUPS COMPLETED AND EXPORTED!"
