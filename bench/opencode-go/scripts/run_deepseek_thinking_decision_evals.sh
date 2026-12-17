#!/usr/bin/env bash
# Run the five decision evaluations against OpenCode Go DeepSeek V4.1 Flash
# with thinking enabled (default reasoning effort = high).
#
# Tags and output directories are distinct from the thinking-off run so the
# existing results and page data are never overwritten.
set -uo pipefail

ROOT=/mnt/c/Users/admin/Documents/llm-study
EVAL_DIR="$ROOT/bench/nemotron-decision/eval"
TOOLS_DIR="$ROOT/bench/nemotron-decision/tools"
LOG_DIR="$ROOT/bench/opencode-go/results/thinking/eval-logs"
PY=/opt/venv/bin/python
CONCURRENCY="${DEEPSEEK_CONCURRENCY:-16}"

export DECISION_ENDPOINT="http://127.0.0.1:8005/v1/systemone"
export DECISION_MODEL="deepseek-v4.1-flash"
export DECISION_SERVER_LABEL="OpenCode Go; DeepSeek V4.1 Flash 1214 (deepseek-v4.1-flash); thinking enabled (reasoning_effort default high); SystemOne chat adapter with one-hot choices; concurrency=${CONCURRENCY}; temperature 0; max_tokens=4096"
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

run_step when2call "$PY" eval_when2call.py --concurrency "$CONCURRENCY" --tag deepseek-v4.1-flash-thinking --layout throughput
run_step banking77 "$PY" eval_classification.py --dataset banking77 --concurrency "$CONCURRENCY" --tag deepseek-v4.1-flash-thinking-min --layout throughput --criteria minimal
run_step clinc150 "$PY" eval_classification.py --dataset clinc150 --concurrency "$CONCURRENCY" --tag deepseek-v4.1-flash-thinking-min --layout throughput --criteria minimal
run_step evalsafe "$PY" eval_evalsafe_grouped.py --concurrency "$CONCURRENCY" --tag deepseek-v4.1-flash-thinking-grouped --layout throughput
run_step jevbench env \
  JEVBENCH_OUT="$ROOT/bench/nemotron-decision/results/jevbench-mini-deepseek-thinking" \
  JEVBENCH_NAME="DeepSeek V4.1 Flash 1214 on OpenCode Go (thinking enabled, default high, SystemOne chat adapter)" \
  JEVBENCH_REVISION="deepseek-v4.1-flash-thinking-opencode-go-systemone-adapter-v1" \
  JEVBENCH_CONCURRENCY="$CONCURRENCY" \
  JEVBENCH_PER_REPLICA="$CONCURRENCY" \
  "$PY" "$TOOLS_DIR/run_jevbench.py"
