#!/usr/bin/env bash
# ============================================================
# vLLM Server: Gemma 3 27B IT – BitsAndBytes (non-abliterated)
# Hardware: NVIDIA RTX A5000 (24 GB VRAM)
#
# Usage:
#   bash scripts/serve_gemma_aligned.sh
#   VLLM_MODEL=/absolute/path/to/gemma-3-27b-it bash scripts/serve_gemma_aligned.sh
#
# OOM fix notes for A5000:
#   - 0.94 util + 128 seqs avoids CUDA warmup OOM (was 0.97 / 256)
#   - Kill background processes (sunshine etc.) to free ~250MB before starting
#   - PYTORCH_ALLOC_CONF=expandable_segments:True prevents VRAM fragmentation
# ============================================================

set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Use an absolute local path via VLLM_MODEL, or fall back to the HF repo ID
MODEL="${VLLM_MODEL:-google/gemma-3-27b-it}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

MAX_MODEL_LEN=4096

echo "======================================================"
echo " vLLM Server – Gemma 3 27B IT (Aligned, BitsAndBytes)"
echo "======================================================"
echo " Model        : $MODEL"
echo " Quantization : bitsandbytes"
echo " Context len  : $MAX_MODEL_LEN tokens"
echo " GPU mem util : 94%"
echo " Max seqs     : 128"
echo " Port         : $PORT"
echo "======================================================"

python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --dtype auto \
  --quantization bitsandbytes \
  --load-format bitsandbytes \
  --max-model-len $MAX_MODEL_LEN \
  --gpu-memory-utilization 0.94 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --swap-space 8 \
  --limit-mm-per-prompt '{"image":0}' \
  --enable-prefix-caching \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "gemma-3-27b-it"
