#!/bin/bash
# ============================================================
# vLLM Server — Gemma 3 12B GPTQ
# GPU: RTX A4000 (16GB)
# ============================================================

MODEL="/home/scads/Documents/ARR_March/models/gemma-3-12b-it-abliterated-gptqmodel-4b-128g"
HOST="0.0.0.0"
PORT="8001"

MAX_MODEL_LEN=2048
MAX_NUM_SEQS=16
MAX_BATCHED_TOKENS=16384
GPU_MEM_UTIL=0.90

LOG_DIR="$HOME/vllm_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/vllm_$(date +%Y%m%d_%H%M%S).log"

echo "========================================"
echo "Starting vLLM Server (Gemma-3-12B GPTQ)"
echo "GPU   : RTX A4000"
echo "Model : $MODEL"
echo "Host  : $HOST:$PORT"
echo "========================================"

export VLLM_DISABLE_COMPILE_CACHE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

/home/scads/venvs/vllm/bin/vllm serve "$MODEL" \
  --tokenizer "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --block-size 16 \
  --limit-mm-per-prompt '{"image":0}'\
  --enable-prefix-caching \
  -O3 \