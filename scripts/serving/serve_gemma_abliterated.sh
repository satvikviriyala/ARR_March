#!/usr/bin/env bash
# ============================================================
# vLLM Server: Gemma 3 27B IT – Abliterated GGUF Q4_K_M
# Hardware: NVIDIA RTX A5000 (24 GB VRAM)
#
# Usage:
#   VLLM_MODEL=/abs/path/to/gemma-3-27b-it-abliterated.q4_k_m.gguf \
#     bash scripts/serve_gemma_abliterated.sh
#
# The tokenizer is always loaded from HF (google/gemma-3-27b-it)
# because GGUF files do not bundle the tokenizer.
# ============================================================

set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Must be an ABSOLUTE path to the .gguf file (vLLM errors on relative paths)
MODEL="${VLLM_MODEL:-/home/xim/Desktop/IAI/ARR_March/gemma-3-27b-it-abliterated.q4_k_m.gguf}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

MAX_MODEL_LEN=4096

echo "======================================================"
echo " vLLM Server – Gemma 3 27B IT (Abliterated, GGUF)"
echo "======================================================"
echo " Model        : $MODEL"
echo " Tokenizer    : google/gemma-3-27b-it"
echo " Format       : gguf"
echo " Context len  : $MAX_MODEL_LEN tokens"
echo " GPU mem util : 94%"
echo " Max seqs     : 128"
echo " Port         : $PORT"
echo "======================================================"

python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --tokenizer "google/gemma-3-27b-it" \
  --dtype auto \
  --load-format gguf \
  --max-model-len $MAX_MODEL_LEN \
  --gpu-memory-utilization 0.94 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --swap-space 8 \
  --enable-prefix-caching \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "gemma-3-27b-it"
