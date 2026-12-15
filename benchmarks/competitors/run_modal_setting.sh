#!/bin/bash
# Usage: run_modal_setting.sh <o11y|qwen> <medium|high> <endpoint-url> <cache-dir>
# Waits until a vLLM endpoint from modal_vllm_server.py serves, then runs eval_llm.py against it.
# Needs BENCH_API_KEY (the VLLM_API_KEY stored in the Modal secret photon-bench-vllm).
set -eu
m=$1; s=$2; url=$3; cache=$4
case $m in
  o11y) model=grafanalabs/o11y-1-flash-fp8; label=o11y-1-flash-fp8-modal ;;
  qwen) model=Qwen/Qwen3.8-27B-FP8; label=qwen3.8-27b-fp8-modal ;;
  *) echo "unknown model $m"; exit 2 ;;
esac
: "${BENCH_API_KEY:?set BENCH_API_KEY}"
code=000
for _ in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 60 -H "Authorization: Bearer $BENCH_API_KEY" "$url/v1/models" || true)
  [ "$code" = "200" ] && break
  sleep 15
done
[ "$code" = "200" ] || { echo "endpoint never ready: $code"; exit 1; }
exec python "$(dirname "$0")/eval_llm.py" --cache-dir "$cache" --label "$label" --model "$model" \
  --thinking "$s" --endpoint "$url" --workers 16
