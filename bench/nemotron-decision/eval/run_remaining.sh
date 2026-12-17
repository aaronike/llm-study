#!/usr/bin/env bash
cd /mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision/eval || exit 1
LOG=/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision/results/remaining_evals.log
mkdir -p /mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision/results
{
  echo "=== evals start $(date -Is) ==="
  echo "--- EvalSafe grouped $(date -Is) ---"
  /opt/venv/bin/python eval_evalsafe_grouped.py --concurrency 8 --layout throughput --tag fp8-throughput-12k-grouped
  echo "EvalSafe exit=$?"
  echo "--- When2Call $(date -Is) ---"
  /opt/venv/bin/python eval_when2call.py --concurrency 16 --layout throughput --tag fp8-throughput-12k
  echo "When2Call exit=$?"
  echo "--- BANKING77 $(date -Is) ---"
  /opt/venv/bin/python eval_classification.py --dataset banking77 --concurrency 16 --layout throughput --criteria minimal --tag fp8-throughput-12k-min
  echo "BANKING77 exit=$?"
  echo "--- CLINC150 $(date -Is) ---"
  /opt/venv/bin/python eval_classification.py --dataset clinc150 --concurrency 16 --layout throughput --criteria minimal --tag fp8-throughput-12k-min
  echo "CLINC150 exit=$?"
  echo "=== evals done $(date -Is) ==="
} 2>&1 | tee "$LOG"
