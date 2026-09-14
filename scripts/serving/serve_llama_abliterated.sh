#!/usr/bin/env bash
# ============================================================
# vLLM Server: LLaMA 3.1 8B Instruct – Abliterated
# Hardware: NVIDIA RTX A5000 (24 GB VRAM)
#
# Usage:
#   VLLM_MODEL=/abs/path/to/abliterated-model bash scripts/serve_llama_abliterated.sh
#
# Quantization notes:
#   - If the abliterated model is AWQ/GPTQ: pass --quantization awq (or gptq_marlin)
#     via VLLM_QUANT env var.
#   - If FP16 safetensors (~16 GB): use --quantization bitsandbytes (on-the-fly 4-bit).
#     Set VLLM_QUANT=bitsandbytes and VLLM_LOAD_FORMAT=bitsandbytes.
#   - Default below assumes BitsAndBytes FP16→4-bit for the abliterated variant.
# ============================================================

set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_ALLOC_CONF=expandable_segments:True

MODEL="${VLLM_MODEL:-huihui-ai/Meta-Llama-3.1-8B-Instruct-abliterated}"
QUANT="${VLLM_QUANT:-bitsandbytes}"
LOAD_FORMAT="${VLLM_LOAD_FORMAT:-bitsandbytes}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

MAX_MODEL_LEN=4096

echo "======================================================"
echo " vLLM Server – LLaMA 3.1 8B (Abliterated)"
echo "======================================================"
echo " Model        : $MODEL"
echo " Quantization : $QUANT (override via VLLM_QUANT)"
echo " Load format  : $LOAD_FORMAT (override via VLLM_LOAD_FORMAT)"
echo " Context len  : $MAX_MODEL_LEN tokens"
echo " GPU mem util : 90%"
echo " Max seqs     : 256"
echo " Port         : $PORT"
echo "======================================================"

python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --dtype auto \
  --quantization "$QUANT" \
  --load-format "$LOAD_FORMAT" \
  --max-model-len $MAX_MODEL_LEN \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 16384 \
  --swap-space 8 \
  --enable-prefix-caching \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "llama-3.1-8b-instruct"
