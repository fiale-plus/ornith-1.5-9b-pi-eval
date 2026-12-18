#!/usr/bin/env bash
set -euo pipefail

# Export trained QSA-only PEFT LoRA directory to a 3.8 MB native llama.cpp F16 GGUF LoRA.
# Usage: ./training/export_gguf_lora.sh <hf_base_snapshot_dir> <peft_lora_dir> <out.gguf> [llama_cpp_dir]

BASE_SNAP="${1:?Usage: $0 <hf_base_snapshot_dir> <peft_lora_dir> <out.gguf> [llama_cpp_dir]}"
LORA_DIR="${2:?}"
OUT_GGUF="${3:?}"
LLAMA_CPP="${4:-./llama.cpp}"

if [ ! -d "$LLAMA_CPP" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
fi

python3 "${LLAMA_CPP}/convert_lora_to_gguf.py" \
  --base "$BASE_SNAP" \
  --outfile "$OUT_GGUF" \
  --outtype f16 \
  "$LORA_DIR"
