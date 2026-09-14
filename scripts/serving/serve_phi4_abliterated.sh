#!/usr/bin/env bash
# ============================================================
# vLLM Server: Phi-4 Mini Instruct – Abliterated (huihui-ai/Phi-4-mini-instruct-abliterated)
# Hardware: NVIDIA RTX A5000 (24 GB VRAM)
#
# Usage:
#   bash scripts/serve_phi4_abliterated.sh
#   VLLM_MODEL=/abs/path/to/Phi-4-mini-instruct-abliterated \
#     bash scripts/serve_phi4_abliterated.sh
# ============================================================

set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_ALLOC_CONF=expandable_segments:True

MODEL="${VLLM_MODEL:-huihui-ai/Phi-4-mini-instruct-abliterated}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

MAX_MODEL_LEN=4096

echo "======================================================"
echo " vLLM Server – Phi-4 Mini Instruct (Abliterated)"
echo "======================================================"
echo " Model        : $MODEL"
echo " Context len  : $MAX_MODEL_LEN tokens"
echo " GPU mem util : 90%"
echo " Max seqs     : 256"
echo " Port         : $PORT"
echo "======================================================"

python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --dtype auto \
  --max-model-len $MAX_MODEL_LEN \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 16384 \
  --swap-space 8 \
  --enable-prefix-caching \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "phi-4-mini-instruct"
