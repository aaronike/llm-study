#!/usr/bin/env bash
# 按注册表启动一个 vLLM 模型实例
#   usage: start-model.sh <registry-name>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REG="$ROOT/server/model_registry.json"
NAME="${1:-}"
if [ -z "$NAME" ]; then
  echo "usage: start-model.sh <name>"
  /opt/venv/bin/python - "$REG" <<'PY'
import json, sys
for m in json.load(open(sys.argv[1]))["models"]:
    print("  %-26s port=%s  %s" % (m["name"], m["port"], m["path"]))
PY
  exit 1
fi

eval "$(/opt/venv/bin/python - "$REG" "$NAME" <<'PY'
import json, shlex, sys
reg = json.load(open(sys.argv[1]))
m = next((x for x in reg["models"] if x["name"] == sys.argv[2]), None)
if not m:
    sys.exit("model not found in registry: " + sys.argv[2])
L = m.get("launch") or {}
print("PORT=%s" % shlex.quote(str(m["port"])))
print("MPATH=%s" % shlex.quote(m["path"]))
print("CTX=%s" % shlex.quote(str(L.get("ctx", 4096))))
print("UTIL=%s" % shlex.quote(str(L.get("gpu_util", 0.5))))
print("KVM=%s" % shlex.quote(str(L.get("kv_cache_memory") or "")))
print("QUANT=%s" % shlex.quote(str(L.get("quantization") or "")))
print("TRUST=%s" % shlex.quote("1" if L.get("trust_remote_code") else "0"))
print("EXTRA=%s" % shlex.quote(" ".join(L.get("extra_args") or [])))
print("VLLM_BIN=%s" % shlex.quote(str(L.get("vllm_bin") or "/opt/venv/bin/vllm")))
PY
)"

mkdir -p "$ROOT/data/logs"
if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null; then
  echo "[$NAME] already up on :$PORT"; exit 0
fi

args=(--served-model-name "$NAME" --host 0.0.0.0 --port "$PORT"
      --max-model-len "$CTX" --gpu-memory-utilization "$UTIL" --disable-log-requests)
[ -n "$KVM" ] && args+=(--kv-cache-memory "$KVM")
[ -n "$QUANT" ] && args+=(--quantization "$QUANT")
[ "$TRUST" = "1" ] && args+=(--trust-remote-code)
# shellcheck disable=SC2086
[ -n "$EXTRA" ] && args+=($EXTRA)

setsid nohup "$VLLM_BIN" serve "$MPATH" "${args[@]}" \
  > "$ROOT/data/logs/model-$NAME.log" 2>&1 < /dev/null &
echo "[$NAME] launching pid $! on :$PORT (log: data/logs/model-$NAME.log)"

for i in $(seq 1 40); do
  sleep 5
  if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null; then
    echo "[$NAME] ready after $((i*5))s"; exit 0
  fi
  if grep -aq "Engine core initialization failed" "$ROOT/data/logs/model-$NAME.log" 2>/dev/null; then
    echo "[$NAME] FAILED: $(grep -aE 'ValueError|RuntimeError' "$ROOT/data/logs/model-$NAME.log" | head -1)"
    exit 1
  fi
done
echo "[$NAME] timeout"; exit 1
