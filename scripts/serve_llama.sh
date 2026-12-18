#!/usr/bin/env bash
set -euo pipefail

# Launch llama-server for Ornith-1.5-9B (with optional 3.8 MB QSA-only pi GGUF LoRA) on an 8 GB GPU.
# Usage:
#   ./scripts/serve_llama.sh single <base.gguf> [lora.gguf]
#   ./scripts/serve_llama.sh batch  <base.gguf> [lora.gguf]

MODE="${1:-batch}"
BASE_GGUF="${2:?Usage: $0 {single|batch} <base.gguf> [lora.gguf]}"
LORA_GGUF="${3:-}"

LORA_ARGS=()
if [ -n "$LORA_GGUF" ]; then
  LORA_ARGS=(--lora-scaled "${LORA_GGUF}:1.0")
fi

case "$MODE" in
  single)
    exec llama-server \
      -m "$BASE_GGUF" "${LORA_ARGS[@]}" \
      --alias ornith-9b --host 127.0.0.1 --port 8000 \
      -ngl 99 -c 65536 -fa on -ctk q8_0 -ctv q8_0 \
      --jinja --reasoning-format deepseek --metrics \
      -np 1 --temp 0.6 --top-p 0.95 --reasoning-budget 2048
    ;;
  batch)
    exec llama-server \
      -m "$BASE_GGUF" "${LORA_ARGS[@]}" \
      --alias ornith-9b --host 127.0.0.1 --port 8000 \
      -ngl 99 -c 65536 -fa on -ctk q8_0 -ctv q8_0 \
      --jinja --reasoning-format deepseek --metrics \
      -np 4 -kvu --kv-unified-per-slot 24576 -cb -ctxcp 0 -b 2048 -ub 512 \
      --temp 0.6 --top-p 0.95 --reasoning-budget 1536
    ;;
  *)
    echo "Unknown mode: $MODE (expected: single | batch)" >&2
    exit 1
    ;;
esac
