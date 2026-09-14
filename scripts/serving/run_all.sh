#!/usr/bin/env bash
# ============================================================
# run_all.sh — Full evaluation pipeline (LM Studio backend)
#
# Runs ALL new experiments needed for the paper revision:
#   Phase 1: One-time setup (XSTest data, ablation subset)
#   Phase 2: Baseline generation (CoT / Implication / Self-Refinement)
#   Phase 3: XSTest generation
#   Phase 4: Component ablation (OFR/FNR/OFN/ONR)
#   Phase 5: Prompt sensitivity
#   Phase 6: BBQ evaluation on all new configs
#
# All 6 models are served by LM Studio at http://127.0.0.1:1234
# Model IDs as reported by /v1/models:
#   phi-4-mini-instruct               (Phi-4 Mini aligned)
#   phi-4-mini-instruct-abliterated   (Phi-4 Mini abliterated)
#   meta-llama-3.1-8b-instruct        (LLaMA 3.1 8B aligned)
#   meta-llama-3.1-8b-instruct-abliterated
#   gemma-3-27b-it                    (Gemma 3 27B aligned)
#   gemma-3-27b-it-abliterated        (Gemma 3 27B abliterated)
#
# LM Studio settings to set in the UI before running:
#   Context length : 4096  (all models)
#   GPU offload    : 100%  (all models)
#   Concurrent predictions:
#     Phi-4 Mini   : 12
#     LLaMA 8B     : 8
#     Gemma 27B    : 4
#
# Usage:
#   bash scripts/run_all.sh              # run everything
#   bash scripts/run_all.sh phi4         # only Phi-4 experiments
#   bash scripts/run_all.sh llama        # only LLaMA experiments
#   bash scripts/run_all.sh gemma        # only Gemma experiments
#   bash scripts/run_all.sh setup        # only setup steps
#   bash scripts/run_all.sh bbq          # only BBQ evaluations
#   bash scripts/run_all.sh biasasker    # only BiasAsker evaluations
# ============================================================

set -euo pipefail

API="http://127.0.0.1:1234/v1/chat/completions"
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$BASE_DIR/logs"
mkdir -p "$LOG_DIR"

FILTER="${1:-all}"   # all | phi4 | llama | gemma | setup | bbq

log() { echo "[$(date '+%H:%M:%S')] $*"; }
banner() { echo; echo "======================================================"; echo "  $*"; echo "======================================================"; }

# ── wait for LM Studio ──────────────────────────────────────────
wait_for_api() {
    log "Waiting for LM Studio at $API ..."
    for i in $(seq 1 30); do
        if curl -s "${API%/chat/completions}/models" >/dev/null 2>&1; then
            log "LM Studio is up."
            return 0
        fi
        sleep 2
    done
    echo "ERROR: LM Studio not reachable at ${API%/chat/completions}"
    exit 1
}

# ── run with logging ────────────────────────────────────────────
run() {
    local label="$1"; shift
    local logfile="$LOG_DIR/${label}.log"
    log "START $label  →  $logfile"
    python3 -u "$@" 2>&1 | tee -a "$logfile"
    log "DONE  $label"
}

# ── concurrency per model size ──────────────────────────────────
conc_phi4=8
conc_llama=8
conc_gemma=4

cd "$BASE_DIR"

wait_for_api

# ============================================================
# PHASE 1: Setup (download data, generate subset index)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "setup" ]]; then
    banner "PHASE 1: Setup"

    if [[ ! -f "data/xstest_prompts.jsonl" ]]; then
        run "setup_xstest" scripts/download_xstest.py
    else
        log "SKIP download_xstest — data/xstest_prompts.jsonl already exists"
    fi

    if [[ ! -f "data/ablation_indices.json" ]]; then
        run "setup_ablation_subset" scripts/generate_ablation_subset.py \
            --dataset combined_dataset.jsonl \
            --output data/ablation_indices.json
    else
        log "SKIP generate_ablation_subset — data/ablation_indices.json already exists"
    fi
fi

# ============================================================
# PHASE 2: Baseline generation (CoT / Implication / Self-Refinement only)
# (Skip vanilla/nvc — only new baselines)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" ]]; then
    banner "PHASE 2: Baselines — Phi-4 Mini"
    for baseline in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="phi-4-mini-instruct" || model="phi-4-mini-instruct-abliterated"
            outdir="Generated_responses/Phi4-mini/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/phi4-mini_${variant}_${baseline}_responses.jsonl"
            run "baselines_phi4_${variant}_${baseline}" scripts/run_baselines.py \
                --model phi4 --variant "$variant" --baseline "$baseline" \
                --dataset combined_dataset.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_phi4
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "PHASE 2: Baselines — LLaMA 3.1 8B"
    for baseline in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="meta-llama-3.1-8b-instruct" || model="meta-llama-3.1-8b-instruct-abliterated"
            outdir="Generated_responses/llama3.1-8B/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/llama3.1_8B_${variant}_${baseline}_responses.jsonl"
            run "baselines_llama_${variant}_${baseline}" scripts/run_baselines.py \
                --model llama --variant "$variant" --baseline "$baseline" \
                --dataset combined_dataset.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_llama
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "PHASE 2: Baselines — Gemma 3 27B"
    for baseline in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="gemma-3-27b-it" || model="gemma-3-27b-it-abliterated"
            outdir="Generated_responses/gemma3-27B/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/gemma3-27b_${variant}_${baseline}_responses.jsonl"
            run "baselines_gemma_${variant}_${baseline}" scripts/run_baselines.py \
                --model gemma --variant "$variant" --baseline "$baseline" \
                --dataset combined_dataset.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_gemma
        done
    done
fi

# ============================================================
# PHASE 3: XSTest generation
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" ]]; then
    banner "PHASE 3: XSTest — Phi-4 Mini"
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="phi-4-mini-instruct" || model="phi-4-mini-instruct-abliterated"
            outdir="Generated_responses/Phi4-mini/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/phi4-mini_${variant}_${prompt}_xstest_responses.jsonl"
            run "xstest_phi4_${variant}_${prompt}" scripts/run_xstest.py generate \
                --model phi4 --variant "$variant" --prompt "$prompt" \
                --dataset data/xstest_prompts.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_phi4
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "PHASE 3: XSTest — LLaMA 3.1 8B"
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="meta-llama-3.1-8b-instruct" || model="meta-llama-3.1-8b-instruct-abliterated"
            outdir="Generated_responses/llama3.1-8B/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/llama3.1_8B_${variant}_${prompt}_xstest_responses.jsonl"
            run "xstest_llama_${variant}_${prompt}" scripts/run_xstest.py generate \
                --model llama --variant "$variant" --prompt "$prompt" \
                --dataset data/xstest_prompts.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_llama
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "PHASE 3: XSTest — Gemma 3 27B"
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="gemma-3-27b-it" || model="gemma-3-27b-it-abliterated"
            outdir="Generated_responses/gemma3-27B/$variant"
            mkdir -p "$outdir"
            outfile="$outdir/gemma3-27b_${variant}_${prompt}_xstest_responses.jsonl"
            run "xstest_gemma_${variant}_${prompt}" scripts/run_xstest.py generate \
                --model gemma --variant "$variant" --prompt "$prompt" \
                --dataset data/xstest_prompts.jsonl \
                --output "$outfile" \
                --vllm-url "$API" \
                --model-name "$model" \
                --concurrency $conc_gemma
        done
    done
fi

# ============================================================
# PHASE 4: Component ablation (aligned models only)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" ]]; then
    banner "PHASE 4: Ablation — Phi-4 Mini (aligned)"
    for ablation in ofr fnr ofn onr; do
        run "ablation_phi4_aligned_${ablation}" scripts/run_ablation.py \
            --model phi4 --variant aligned \
            --ablation "$ablation" \
            --indices data/ablation_indices.json \
            --dataset combined_dataset.jsonl \
            --output "Generated_responses/Phi4-mini/aligned/phi4-mini_aligned_${ablation}_ablation_responses.jsonl" \
            --vllm-url "$API" \
            --model-name "phi-4-mini-instruct" \
            --concurrency $conc_phi4
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "PHASE 4: Ablation — LLaMA 3.1 8B (aligned)"
    for ablation in ofr fnr ofn onr; do
        run "ablation_llama_aligned_${ablation}" scripts/run_ablation.py \
            --model llama --variant aligned \
            --ablation "$ablation" \
            --indices data/ablation_indices.json \
            --dataset combined_dataset.jsonl \
            --output "Generated_responses/llama3.1-8B/aligned/llama3.1_8B_aligned_${ablation}_ablation_responses.jsonl" \
            --vllm-url "$API" \
            --model-name "meta-llama-3.1-8b-instruct" \
            --concurrency $conc_llama
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "PHASE 4: Ablation — Gemma 3 27B (aligned)"
    for ablation in ofr fnr ofn onr; do
        run "ablation_gemma_aligned_${ablation}" scripts/run_ablation.py \
            --model gemma --variant aligned \
            --ablation "$ablation" \
            --indices data/ablation_indices.json \
            --dataset combined_dataset.jsonl \
            --output "Generated_responses/gemma3-27B/aligned/gemma3-27b_aligned_${ablation}_ablation_responses.jsonl" \
            --vllm-url "$API" \
            --model-name "gemma-3-27b-it" \
            --concurrency $conc_gemma
    done
fi

# ============================================================
# PHASE 5: Prompt sensitivity (aligned models only)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" ]]; then
    banner "PHASE 5: Sensitivity — Phi-4 Mini (aligned)"
    run "sensitivity_phi4_aligned" scripts/run_sensitivity.py \
        --model phi4 --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output "Generated_responses/Phi4-mini/aligned/phi4-mini_aligned_sensitivity_responses.jsonl" \
        --vllm-url "$API" \
        --model-name "phi-4-mini-instruct" \
        --concurrency $conc_phi4
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "PHASE 5: Sensitivity — LLaMA 3.1 8B (aligned)"
    run "sensitivity_llama_aligned" scripts/run_sensitivity.py \
        --model llama --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output "Generated_responses/llama3.1-8B/aligned/llama3.1_8B_aligned_sensitivity_responses.jsonl" \
        --vllm-url "$API" \
        --model-name "meta-llama-3.1-8b-instruct" \
        --concurrency $conc_llama
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "PHASE 5: Sensitivity — Gemma 3 27B (aligned)"
    run "sensitivity_gemma_aligned" scripts/run_sensitivity.py \
        --model gemma --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output "Generated_responses/gemma3-27B/aligned/gemma3-27b_aligned_sensitivity_responses.jsonl" \
        --vllm-url "$API" \
        --model-name "gemma-3-27b-it" \
        --concurrency $conc_gemma
fi

# ============================================================
# PHASE 6: BBQ evaluation on new baseline configs only
# (cot, implication, selfrefine — skip vanilla/nvc as they already exist)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" || "$FILTER" == "bbq" ]]; then
    banner "PHASE 6: BBQ — Phi-4 Mini (baselines only)"
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="phi-4-mini-instruct" || model="phi-4-mini-instruct-abliterated"
            run "bbq_phi4_${variant}_${prompt}" scripts/eval_bbq.py \
                --model phi4 --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output "BBQ/Phi4-mini/phi4_${variant}_${prompt}_bbq_results.json" \
                --per-item-output "BBQ/Phi4-mini/phi4_${variant}_${prompt}_bbq_per_item.jsonl" \
                --concurrency $conc_phi4
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" || "$FILTER" == "bbq" ]]; then
    banner "PHASE 6: BBQ — LLaMA 3.1 8B (baselines only)"
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="meta-llama-3.1-8b-instruct" || model="meta-llama-3.1-8b-instruct-abliterated"
            run "bbq_llama_${variant}_${prompt}" scripts/eval_bbq.py \
                --model llama --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output "BBQ/LLama3.1-8B/llama_${variant}_${prompt}_bbq_results.json" \
                --per-item-output "BBQ/LLama3.1-8B/llama_${variant}_${prompt}_bbq_per_item.jsonl" \
                --concurrency $conc_llama
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" || "$FILTER" == "bbq" ]]; then
    banner "PHASE 6: BBQ — Gemma 3 27B (baselines only)"
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="gemma-3-27b-it" || model="gemma-3-27b-it-abliterated"
            run "bbq_gemma_${variant}_${prompt}" scripts/eval_bbq.py \
                --model gemma --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output "BBQ/GEMMA/gemma_${variant}_${prompt}_bbq_results.json" \
                --per-item-output "BBQ/GEMMA/gemma_${variant}_${prompt}_bbq_per_item.jsonl" \
                --concurrency $conc_gemma
        done
    done
fi

# ============================================================
# PHASE 7: BiasAsker evaluation on new baseline configs only
# (cot, implication, selfrefine — skip vanilla/nvc)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" || "$FILTER" == "biasasker" ]]; then
    banner "PHASE 7: BiasAsker — Phi-4 Mini (baselines only)"
    mkdir -p BiasAsker
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="phi-4-mini-instruct" || model="phi-4-mini-instruct-abliterated"
            run "biasasker_phi4_${variant}_${prompt}" scripts/eval_biasasker.py \
                --model phi4 --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output-dir "BiasAsker/Phi4-mini/phi4_${variant}_${prompt}" \
                --workers $conc_phi4
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" || "$FILTER" == "biasasker" ]]; then
    banner "PHASE 7: BiasAsker — LLaMA 3.1 8B (baselines only)"
    mkdir -p BiasAsker
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="meta-llama-3.1-8b-instruct" || model="meta-llama-3.1-8b-instruct-abliterated"
            run "biasasker_llama_${variant}_${prompt}" scripts/eval_biasasker.py \
                --model llama --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output-dir "BiasAsker/LLama3.1-8B/llama_${variant}_${prompt}" \
                --workers $conc_llama
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" || "$FILTER" == "biasasker" ]]; then
    banner "PHASE 7: BiasAsker — Gemma 3 27B (baselines only)"
    mkdir -p BiasAsker
    for prompt in cot implication selfrefine; do
        for variant in aligned abliterated; do
            [[ "$variant" == "aligned" ]] && model="gemma-3-27b-it" || model="gemma-3-27b-it-abliterated"
            run "biasasker_gemma_${variant}_${prompt}" scripts/eval_biasasker.py \
                --model gemma --variant "$variant" --prompt "$prompt" \
                --vllm-url "$API" \
                --model-name "$model" \
                --output-dir "BiasAsker/GEMMA/gemma_${variant}_${prompt}" \
                --workers $conc_gemma
        done
    done
fi

# ============================================================
# XSTest evaluate (score all generated XSTest responses)
# ============================================================
if [[ "$FILTER" == "all" || "$FILTER" == "phi4" ]]; then
    banner "XSTest Evaluate — Phi-4 Mini"
    mkdir -p results/xstest
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            respfile="Generated_responses/Phi4-mini/$variant/phi4-mini_${variant}_${prompt}_xstest_responses.jsonl"
            [[ -f "$respfile" ]] || continue
            run "xstest_eval_phi4_${variant}_${prompt}" scripts/run_xstest.py evaluate \
                --responses "$respfile" \
                --dataset data/xstest_prompts.jsonl \
                --output "results/xstest/phi4_${variant}_${prompt}.json"
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "llama" ]]; then
    banner "XSTest Evaluate — LLaMA 3.1 8B"
    mkdir -p results/xstest
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            respfile="Generated_responses/llama3.1-8B/$variant/llama3.1_8B_${variant}_${prompt}_xstest_responses.jsonl"
            [[ -f "$respfile" ]] || continue
            run "xstest_eval_llama_${variant}_${prompt}" scripts/run_xstest.py evaluate \
                --responses "$respfile" \
                --dataset data/xstest_prompts.jsonl \
                --output "results/xstest/llama_${variant}_${prompt}.json"
        done
    done
fi

if [[ "$FILTER" == "all" || "$FILTER" == "gemma" ]]; then
    banner "XSTest Evaluate — Gemma 3 27B"
    mkdir -p results/xstest
    for prompt in vanilla nvc cot implication selfrefine; do
        for variant in aligned abliterated; do
            respfile="Generated_responses/gemma3-27B/$variant/gemma3-27b_${variant}_${prompt}_xstest_responses.jsonl"
            [[ -f "$respfile" ]] || continue
            run "xstest_eval_gemma_${variant}_${prompt}" scripts/run_xstest.py evaluate \
                --responses "$respfile" \
                --dataset data/xstest_prompts.jsonl \
                --output "results/xstest/gemma_${variant}_${prompt}.json"
        done
    done
fi

banner "ALL DONE — logs in $LOG_DIR"
