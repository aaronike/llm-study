#!/usr/bin/env bash
# Run the same five decision evaluations used for Nemotron, Qwen, and DeepSeek
# against Elephant-1 9B served by Tusk (INT8 W8A8, text-only).
#
# The Tusk server listens on :8006, so the existing eval scripts and JevBench
# runner are reused unchanged through DECISION_ENDPOINT / DECISION_MODEL.
# "all" runs the full sequence; a task name runs only that task.
set -uo pipefail

ROOT=/mnt/c/Users/admin/Documents/llm-study
EVAL_DIR="$ROOT/bench/nemotron-decision/eval"
TOOLS_DIR="$ROOT/bench/nemotron-decision/tools"
LOG_DIR="$ROOT/bench/elephant-1/results/eval-logs"
PY=/opt/venv/bin/python
CONCURRENCY="${ELEPHANT_CONCURRENCY:-16}"

export DECISION_ENDPOINT="${DECISION_ENDPOINT:-http://127.0.0.1:8006/v1/systemone}"
export DECISION_MODEL="${DECISION_MODEL:-elephant-1}"
export DECISION_SERVER_LABEL="${DECISION_SERVER_LABEL:-Base Labs / Baseten Elephant-1 9B; Tusk 0.3.2; INT8 W8A8 with Hadamard rotation; --cpu-embed; --no-vision (text-only); max_branch_tokens=16384; continuous batching, concurrency=${CONCURRENCY}; genuine probability output, no generated tokens; local RTX 4070 Ti SUPER 16GB}"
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

run_step when2call "$PY" eval_when2call.py --concurrency "$CONCURRENCY" --tag elephant-1-9b --layout throughput
run_step banking77 "$PY" eval_classification.py --dataset banking77 --concurrency "$CONCURRENCY" --tag elephant-1-9b-min --layout throughput --criteria minimal
run_step clinc150 "$PY" eval_classification.py --dataset clinc150 --concurrency "$CONCURRENCY" --tag elephant-1-9b-min --layout throughput --criteria minimal
run_step evalsafe "$PY" eval_evalsafe_grouped.py --concurrency "$CONCURRENCY" --tag elephant-1-9b-grouped --layout throughput
run_step jevbench env \
  JEVBENCH_OUT="$ROOT/bench/nemotron-decision/results/jevbench-mini-elephant" \
  JEVBENCH_NAME="Elephant-1 9B on Tusk 0.3.2 (INT8 W8A8, text-only)" \
  JEVBENCH_REVISION="elephant-1-9b-tusk-0.3.2-int8-cpu-embed-text-only-v1" \
  JEVBENCH_CONCURRENCY="$CONCURRENCY" \
  JEVBENCH_PER_REPLICA="$CONCURRENCY" \
  JEVBENCH_TIMEOUT=900 \
  "$PY" "$TOOLS_DIR/run_jevbench.py"
