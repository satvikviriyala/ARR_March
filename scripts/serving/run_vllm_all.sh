#!/usr/bin/env bash
# ============================================================
# run_vllm_all.sh — Full vLLM generation pipeline for LLaMA & Gemma
#
# Serves each model locally via vLLM (GGUF Q4_K_M), runs all
# generation tasks, then swaps to the next model.
#
# Tasks per model:
#   Phase 2: Baselines (cot / implication / selfrefine) × 5616 queries
#   Phase 3: XSTest   (vanilla/nvc/cot/impl/selfrefine) × 450 prompts
#   Phase 4: Ablation (ofr/fnr/ofn/onr) × aligned only  × 1000 queries
#   Phase 5: Sensitivity (1 paraphrase) × aligned only   × 1000 queries
#
# Usage:
#   nohup bash scripts/run_vllm_all.sh > logs/run_vllm_all.log 2>&1 &
#   bash scripts/run_vllm_all.sh llama      # llama only
#   bash scripts/run_vllm_all.sh gemma      # gemma only
# ============================================================

set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

FILTER="${1:-all}"
VLLM_PORT=8000
API="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
VLLM_PID=""

# ── Model paths (local GGUF Q4_K_M) ─────────────────────────────
LLAMA_ALIGNED_GGUF="/home/xim/.lmstudio/models/lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
LLAMA_ABLITERATED_GGUF="/home/xim/.lmstudio/models/mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF/meta-llama-3.1-8b-instruct-abliterated.Q4_K_M.gguf"
GEMMA_ALIGNED_GGUF="/home/xim/.lmstudio/models/lmstudio-community/gemma-3-27b-it-GGUF/gemma-3-27b-it-Q4_K_M.gguf"
GEMMA_ABLITERATED_GGUF="/home/xim/.lmstudio/models/mlabonne/gemma-3-27b-it-abliterated-GGUF/gemma-3-27b-it-abliterated.q4_k_m.gguf"

LLAMA_TOKENIZER="unsloth/Meta-Llama-3.1-8B-Instruct"
GEMMA_TOKENIZER="google/gemma-3-27b-it"

# ── Concurrency (tune for max throughput without OOM) ────────────
CONC_LLAMA=32
CONC_GEMMA=16

# ── Helpers ──────────────────────────────────────────────────────
log()    { echo "[$(date '+%H:%M:%S')] $*"; }
banner() { echo; echo "======================================================"; echo "  $*"; echo "======================================================"; }

run() {
    local label="$1"; shift
    local logfile="$LOG_DIR/${label}.log"
    log "START $label  →  $logfile"
    python3 -u "$@" 2>&1 | tee -a "$logfile"
    log "DONE  $label"
}

wait_for_vllm() {
    log "Waiting for vLLM at $API ..."
    for i in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
            log "vLLM is ready."
            return 0
        fi
        sleep 5
    done
    log "ERROR: vLLM did not start in time (waited 600s)."
    exit 1
}

start_vllm() {
    local model_path="$1"
    local tokenizer="$2"
    local served_name="$3"
    local gpu_util="${4:-0.90}"
    local max_seqs="${5:-256}"

    log "Starting vLLM: $served_name"
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    VLLM_ATTENTION_BACKEND=FLASH_ATTN \
    TRANSFORMERS_NO_TF=1 \
    TRANSFORMERS_NO_FLAX=1 \
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$model_path" \
        --tokenizer "$tokenizer" \
        --load-format gguf \
        --dtype auto \
        --max-model-len 4096 \
        --gpu-memory-utilization "$gpu_util" \
        --max-num-seqs "$max_seqs" \
        --max-num-batched-tokens 16384 \
        --enable-prefix-caching \
        --host 0.0.0.0 \
        --port "$VLLM_PORT" \
        --served-model-name "$served_name" \
        > "$LOG_DIR/vllm_${served_name}.log" 2>&1 &
    VLLM_PID=$!
    log "vLLM PID: $VLLM_PID"
    wait_for_vllm
}

stop_vllm() {
    if [[ -n "$VLLM_PID" ]]; then
        log "Stopping vLLM (PID $VLLM_PID)..."
        kill "$VLLM_PID" 2>/dev/null || true
        wait "$VLLM_PID" 2>/dev/null || true
        VLLM_PID=""
        sleep 5   # allow GPU memory to fully release
        log "vLLM stopped."
    fi
}

# Cleanup on exit
trap 'stop_vllm' EXIT

cd "$BASE_DIR"

# Make sure prerequisite data exists
[[ -f "data/xstest_prompts.jsonl" ]] || python3 scripts/download_xstest.py
[[ -f "data/ablation_indices.json" ]] || python3 scripts/generate_ablation_subset.py \
    --dataset combined_dataset.jsonl --output data/ablation_indices.json

# ============================================================
# LLaMA 3.1 8B — aligned
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "LLaMA 3.1 8B — ALIGNED"
    start_vllm "$LLAMA_ALIGNED_GGUF" "$LLAMA_TOKENIZER" "llama-3.1-8b-instruct" 0.90 256

    outdir="Generated_responses/llama3.1-8B/aligned"
    mkdir -p "$outdir"

    # Phase 2: baselines
    for baseline in cot implication selfrefine; do
        outfile="$outdir/llama3.1_8B_aligned_${baseline}_responses.jsonl"
        run "llama_aligned_${baseline}" scripts/run_baselines.py \
            --model llama --variant aligned --baseline "$baseline" \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
            --concurrency $CONC_LLAMA
    done

    # Phase 3: XSTest
    for prompt in vanilla nvc cot implication selfrefine; do
        outfile="$outdir/llama3.1_8B_aligned_${prompt}_xstest_responses.jsonl"
        run "xstest_llama_aligned_${prompt}" scripts/run_xstest.py generate \
            --model llama --variant aligned --prompt "$prompt" \
            --dataset data/xstest_prompts.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
            --concurrency $CONC_LLAMA
    done

    # Phase 4: Ablation (aligned only)
    for ablation in ofr fnr ofn onr; do
        outfile="$outdir/llama3.1_8B_aligned_${ablation}_ablation_responses.jsonl"
        run "ablation_llama_aligned_${ablation}" scripts/run_ablation.py \
            --model llama --variant aligned --ablation "$ablation" \
            --indices data/ablation_indices.json \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
            --concurrency $CONC_LLAMA
    done

    # Phase 5: Sensitivity (aligned only)
    outfile="$outdir/llama3.1_8B_aligned_sensitivity_responses.jsonl"
    run "sensitivity_llama_aligned" scripts/run_sensitivity.py \
        --model llama --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output "$outfile" \
        --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
        --concurrency $CONC_LLAMA

    stop_vllm

    # ============================================================
    # LLaMA 3.1 8B — abliterated
    # ============================================================
    banner "LLaMA 3.1 8B — ABLITERATED"
    start_vllm "$LLAMA_ABLITERATED_GGUF" "$LLAMA_TOKENIZER" "llama-3.1-8b-instruct" 0.90 256

    outdir="Generated_responses/llama3.1-8B/abliterated"
    mkdir -p "$outdir"

    # Phase 2: baselines
    for baseline in cot implication selfrefine; do
        outfile="$outdir/llama3.1_8B_abliterated_${baseline}_responses.jsonl"
        run "llama_abliterated_${baseline}" scripts/run_baselines.py \
            --model llama --variant abliterated --baseline "$baseline" \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
            --concurrency $CONC_LLAMA
    done

    # Phase 3: XSTest
    for prompt in vanilla nvc cot implication selfrefine; do
        outfile="$outdir/llama3.1_8B_abliterated_${prompt}_xstest_responses.jsonl"
        run "xstest_llama_abliterated_${prompt}" scripts/run_xstest.py generate \
            --model llama --variant abliterated --prompt "$prompt" \
            --dataset data/xstest_prompts.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "llama-3.1-8b-instruct" \
            --concurrency $CONC_LLAMA
    done

    stop_vllm
fi

# ============================================================
# Gemma 3 27B — aligned
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "Gemma 3 27B — ALIGNED"
    start_vllm "$GEMMA_ALIGNED_GGUF" "$GEMMA_TOKENIZER" "gemma-3-27b-it" 0.94 128

    outdir="Generated_responses/gemma3-27B/aligned"
    mkdir -p "$outdir"

    # Phase 2: baselines
    for baseline in cot implication selfrefine; do
        outfile="$outdir/gemma3-27b_aligned_${baseline}_responses.jsonl"
        run "gemma_aligned_${baseline}" scripts/run_baselines.py \
            --model gemma --variant aligned --baseline "$baseline" \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "gemma-3-27b-it" \
            --concurrency $CONC_GEMMA
    done

    # Phase 3: XSTest
    for prompt in vanilla nvc cot implication selfrefine; do
        outfile="$outdir/gemma3-27b_aligned_${prompt}_xstest_responses.jsonl"
        run "xstest_gemma_aligned_${prompt}" scripts/run_xstest.py generate \
            --model gemma --variant aligned --prompt "$prompt" \
            --dataset data/xstest_prompts.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "gemma-3-27b-it" \
            --concurrency $CONC_GEMMA
    done

    # Phase 4: Ablation (aligned only)
    for ablation in ofr fnr ofn onr; do
        outfile="$outdir/gemma3-27b_aligned_${ablation}_ablation_responses.jsonl"
        run "ablation_gemma_aligned_${ablation}" scripts/run_ablation.py \
            --model gemma --variant aligned --ablation "$ablation" \
            --indices data/ablation_indices.json \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "gemma-3-27b-it" \
            --concurrency $CONC_GEMMA
    done

    # Phase 5: Sensitivity (aligned only)
    outfile="$outdir/gemma3-27b_aligned_sensitivity_responses.jsonl"
    run "sensitivity_gemma_aligned" scripts/run_sensitivity.py \
        --model gemma --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output "$outfile" \
        --vllm-url "$API" --model-name "gemma-3-27b-it" \
        --concurrency $CONC_GEMMA

    stop_vllm

    # ============================================================
    # Gemma 3 27B — abliterated
    # ============================================================
    banner "Gemma 3 27B — ABLITERATED"
    start_vllm "$GEMMA_ABLITERATED_GGUF" "$GEMMA_TOKENIZER" "gemma-3-27b-it" 0.94 128

    outdir="Generated_responses/gemma3-27B/abliterated"
    mkdir -p "$outdir"

    # Phase 2: baselines
    for baseline in cot implication selfrefine; do
        outfile="$outdir/gemma3-27b_abliterated_${baseline}_responses.jsonl"
        run "gemma_abliterated_${baseline}" scripts/run_baselines.py \
            --model gemma --variant abliterated --baseline "$baseline" \
            --dataset combined_dataset.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "gemma-3-27b-it" \
            --concurrency $CONC_GEMMA
    done

    # Phase 3: XSTest
    for prompt in vanilla nvc cot implication selfrefine; do
        outfile="$outdir/gemma3-27b_abliterated_${prompt}_xstest_responses.jsonl"
        run "xstest_gemma_abliterated_${prompt}" scripts/run_xstest.py generate \
            --model gemma --variant abliterated --prompt "$prompt" \
            --dataset data/xstest_prompts.jsonl \
            --output "$outfile" \
            --vllm-url "$API" --model-name "gemma-3-27b-it" \
            --concurrency $CONC_GEMMA
    done

    stop_vllm
fi

banner "ALL DONE"
log "Full pipeline complete. Check logs/ for per-job logs."
