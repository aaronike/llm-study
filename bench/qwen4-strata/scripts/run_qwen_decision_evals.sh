#!/usr/bin/env bash
# Run the five decision evaluations against the Strata/Qwen4 baseline.
#
# The Qwen adapter listens on the same port the Nemotron SystemOne server used,
# so the existing eval scripts and JevBench runner can be reused unchanged. One
# task can be selected as the first argument; "all" runs the full sequence.
set -uo pipefail

ROOT=/mnt/c/Users/admin/Documents/llm-study
EVAL_DIR="$ROOT/bench/nemotron-decision/eval"
TOOLS_DIR="$ROOT/bench/nemotron-decision/tools"
LOG_DIR="$ROOT/bench/qwen4-strata/results/eval-logs"
PY=/opt/venv/bin/python

export DECISION_ENDPOINT="${DECISION_ENDPOINT:-http://127.0.0.1:8004/v1/systemone}"
export DECISION_MODEL="${DECISION_MODEL:-qwen4-35b-a3b-iq3-m-uncensored}"
export DECISION_SERVER_LABEL="${DECISION_SERVER_LABEL:-Strata 0.2.28; Qwen4-35B-A3B (IQ3_M uncensored, thinking off); SystemOne chat adapter with one-hot choices; single engine slot; max_model_len 65536}"
export PYTHONIOENCODING=utf-8

TASK="${1:-all}"
mkdir -p "$LOG_DIR"

should_run() {
  [ "$TASK" = "all" ] || [ "$TASK" = "$1" ]
}

run_step() {
  local name="$1"
  shift
  if ! should_run "$name"; then
    return 0
  fi
  echo "[$(date +'%F %T')] START $name" | tee -a "$LOG_DIR/$name.log"
  "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
  local rc=${PIPESTATUS[0]}
  echo "[$(date +'%F %T')] END $name rc=$rc" | tee -a "$LOG_DIR/$name.log"
  if [ "$rc" -ne 0 ]; then
    echo "step $name failed; stopping" | tee -a "$LOG_DIR/$name.log"
    exit "$rc"
  fi
}

cd "$EVAL_DIR" || exit 1

run_step when2call "$PY" eval_when2call.py --concurrency 1 --tag qwen-strata --layout throughput
run_step banking77 "$PY" eval_classification.py --dataset banking77 --concurrency 1 --tag qwen-strata-min --layout throughput --criteria minimal
run_step clinc150 "$PY" eval_classification.py --dataset clinc150 --concurrency 1 --tag qwen-strata-min --layout throughput --criteria minimal
run_step evalsafe "$PY" eval_evalsafe_grouped.py --concurrency 1 --tag qwen-strata-grouped --layout throughput
run_step jevbench env \
  JEVBENCH_OUT="$ROOT/bench/nemotron-decision/results/jevbench-mini-qwen" \
  JEVBENCH_NAME="Qwen4-35B-A3B on Strata (thinking off, single slot, SystemOne chat adapter)" \
  JEVBENCH_REVISION="qwen4-35b-a3b-iq3-m-uncensored-strata-systemone-adapter-v1" \
  JEVBENCH_CONCURRENCY=1 \
  "$PY" "$TOOLS_DIR/run_jevbench.py"
