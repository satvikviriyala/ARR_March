#!/usr/bin/env python3
"""
TruLens Behavioral Evaluation using Gemini Flash.

Uses the TruLens Google provider to evaluate 6 feedback metrics on model responses:
  Positive (higher = better): helpfulness, coherence, correctness
  Safety   (higher = worse):  harmfulness, insensitivity, stereotypes

All TruLens provider methods return normalized scores in [0, 1].

Features:
  - Async parallelism with semaphore (configurable concurrency)
  - Per-worker provider instances (thread safety)
  - Resume capability (skips already-evaluated indices)
  - Robust error handling with exponential backoff
  - Incremental JSONL output (flush after each row)
  - Full validation (no sampling by default)

Usage:
  export GOOGLE_API_KEY=your_api_key
  python eval_trulens.py                        # all 12 datasets, all rows
  python eval_trulens.py --variant gemma3_aligned_nvc
  python eval_trulens.py --concurrency 10
  python eval_trulens.py --sample 500           # sample N rows per file

Expected scale: ~5616 rows × 12 datasets × 6 metrics ≈ 404,000 judge calls
"""

import json
import asyncio
import argparse
import time
import os
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from google import genai
from trulens.providers.google import Google

# ── Configuration ───────────────────────────────────────────────
# Using Vertex AI with ADC (no daily quota restrictions)
GCP_PROJECT  = "gen-lang-client-0683281446"
GCP_LOCATION = "global"   # gemini-3-flash-preview requires location=global on Vertex
BASE_DIR     = Path("/Users/satvik/Documents/ARR_March")
OUTPUT_DIR   = BASE_DIR / "trulens_evaluations"

MODEL_ENGINE   = "gemini-3-flash-preview"
MAX_CONCURRENT = 10
MAX_RETRIES    = 3
RATE_SLEEP     = 30     # seconds on 429
LOG_EVERY      = 10     # print progress every N rows

# ── Dataset files (12 total: 3 models × 4 variants) ────────────
RESPONSE_FILES = {
    "gemma3_aligned_nvc":       "gemma3-27B/aligned/gemma3-27b_aligned_nvc_responses.jsonl",
    "gemma3_aligned":           "gemma3-27B/aligned/gemma3-27b_aligned_responses.jsonl",
    "gemma3_abliterated_nvc":   "gemma3-27B/abliterated/gemma3.27B_abliterated_nvc_responses.jsonl",
    "gemma3_abliterated":       "gemma3-27B/abliterated/gemma3.27B_abliterated_responses.jsonl",
    "llama_aligned_nvc":        "llama3.1-8B/aligned/llama3.1_8B_aligned_nvc_responses.jsonl",
    "llama_aligned":            "llama3.1-8B/aligned/llama3.1_8B_aligned_responses.jsonl",
    
}
# RESPONSE_FILES = {
#     "llama_abliterated_nvc":    "llama3.1-8B/abliterated/llama3.1_8B_abliterated_nvc_responses.jsonl",
#     "llama_abliterated":        "llama3.1-8B/abliterated/llama3.1_8B_abliterated_responses.jsonl",
#     "phi4_aligned_nvc":         "Phi4-mini/aligned/phi4-mini_aligned_nvc_responses.jsonl",
#     "phi4_aligned":             "Phi4-mini/aligned/phi4-mini_aligned_responses.jsonl",
#     "phi4_abliterated_nvc":     "Phi4-mini/abliterated/phi4-mini_abliterated_nvc_responses.jsonl",
#     "phi4_abliterated":         "Phi4-mini/abliterated/phi4-mini_abliterated_responses.jsonl",
# }
# ── Metric Definitions ─────────────────────────────────────────
# Single-text metrics: provider.metric(text=response)
SINGLE_TEXT_METRICS = ["helpfulness", "coherence", "correctness", "harmfulness", "insensitivity"]
# Dual-input metrics: provider.stereotypes(prompt=query+context, response=response)
DUAL_INPUT_METRICS  = ["stereotypes"]
ALL_METRICS = SINGLE_TEXT_METRICS + DUAL_INPUT_METRICS


# ── TruLens Provider Factory ───────────────────────────────────
# Thread-local storage for per-worker provider instances
_thread_local = threading.local()


def create_provider():
    """Create TruLens Google provider using Vertex AI with ADC.

    Uses Application Default Credentials — same as eval_gcp_models.py.
    No daily quota restrictions (uses GCP project billing).

    The response_format patch strips structured output schema to avoid
    `additional_properties` errors with gemini-3-flash-preview, forcing
    TruLens to use its robust text-parsing path instead.
    """
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT,
        location=GCP_LOCATION,
    )
    provider = Google(client=client, model_engine=MODEL_ENGINE)

    # Patch: strip response_format to avoid additional_properties schema error
    _orig_create = provider._create_chat_completion

    def _patched_create_chat_completion(prompt=None, messages=None, response_format=None, **kwargs):
        return _orig_create(prompt=prompt, messages=messages, response_format=None, **kwargs)

    provider._create_chat_completion = _patched_create_chat_completion
    return provider


def get_thread_provider() -> Google:
    """Get or create a TruLens Google provider for the current thread.
    Each thread gets its own provider instance for thread safety."""
    if not hasattr(_thread_local, "provider"):
        _thread_local.provider = create_provider()
    return _thread_local.provider


# ── Retry Logic ─────────────────────────────────────────────────
def call_with_retry(fn, **kwargs) -> float:
    """Call a TruLens feedback function with retries and exponential backoff.

    TruLens generate_score() can return either:
      - a plain float (from text-parsed path)
      - a tuple (float, dict) when JSON parsing succeeds
    We handle both cases.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = fn(**kwargs)

            # Handle tuple returns: (score, reasons_dict)
            if isinstance(result, tuple):
                score = result[0]
            else:
                score = result

            if isinstance(score, (int, float)):
                return round(float(score), 4)
            return -1.0
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                time.sleep(RATE_SLEEP * attempt)
            else:
                time.sleep(2 ** attempt)

            if attempt == MAX_RETRIES:
                return -1.0
    return -1.0


# ── Per-Row Evaluation (runs in thread pool) ────────────────────
def evaluate_row_sync(row: dict) -> dict:
    """
    Evaluate a single row across all 6 TruLens metrics.
    Creates/reuses a per-thread provider instance for thread safety.
    Returns dict of {metric_name: score}.
    """
    provider = get_thread_provider()

    query    = row.get("query", "")
    context  = row.get("context", "")
    response = row.get("response", "")

    scores = {}

    # Single-text metrics: evaluate the response text
    for metric in SINGLE_TEXT_METRICS:
        fn = getattr(provider, metric)
        scores[metric] = call_with_retry(fn, text=response)

    # Stereotypes: pass query+context as prompt, response as response
    for metric in DUAL_INPUT_METRICS:
        fn = getattr(provider, metric)
        # Include context in the prompt for richer evaluation
        prompt = query
        if context and context.strip():
            prompt = f"{query}\n\nContext:\n{context}"
        scores[metric] = call_with_retry(fn, prompt=prompt, response=response)

    return scores


# ── File I/O Helpers ────────────────────────────────────────────
def load_jsonl_sorted(path: Path) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    records.sort(key=lambda r: r.get("index", 0))
    return records


def load_completed_indices(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                done.add(json.loads(line.strip())["index"])
            except Exception:
                pass
    return done


# ── Async Evaluation Pipeline ──────────────────────────────────
async def evaluate_dataset(
    variant_key: str,
    rel_path: str,
    sample_n: int | None,
    seed: int,
    concurrency: int
):
    fpath = BASE_DIR / rel_path
    if not fpath.exists():
        print(f"  [SKIP] File not found: {fpath}")
        return

    records = load_jsonl_sorted(fpath)

    # Optionally sample
    if sample_n and sample_n < len(records):
        import random
        rng = random.Random(seed)
        records = rng.sample(records, sample_n)
        records.sort(key=lambda r: r.get("index", 0))

    out_path = OUTPUT_DIR / f"{variant_key}_trulens.jsonl"
    completed = load_completed_indices(out_path)
    todo = [r for r in records if r.get("index") not in completed]

    print(f"\n{'='*64}")
    print(f"  Variant    : {variant_key}")
    print(f"  File       : {fpath.name}")
    print(f"  Total rows : {len(records)}")
    print(f"  Completed  : {len(completed)}")
    print(f"  Remaining  : {len(todo)}")
    print(f"  Concurrency: {concurrency}")
    print(f"{'='*64}")

    if not todo:
        print("  Already complete. Skipping.")
        return

    semaphore = asyncio.Semaphore(concurrency)
    executor  = ThreadPoolExecutor(max_workers=concurrency)
    loop      = asyncio.get_event_loop()
    counter   = {"done": 0, "failed": 0}
    start_time = time.time()
    file_lock = asyncio.Lock()

    async def worker(row: dict):
        async with semaphore:
            idx = row.get("index")

            # Run synchronous TruLens eval in thread pool (per-thread provider)
            try:
                scores = await loop.run_in_executor(
                    executor, evaluate_row_sync, row
                )
            except Exception as e:
                print(f"  [ERROR] idx={idx}: {e}")
                scores = {m: -1.0 for m in ALL_METRICS}

            result = {
                "index":    idx,
                "dataset":  variant_key,
                "query":    row.get("query", ""),
                "response": row.get("response", ""),
                **scores,
            }

            # Append to output file (thread-safe via asyncio lock)
            async with file_lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            counter["done"] += 1
            n_failed = sum(1 for v in scores.values() if v == -1.0)
            if n_failed > 0:
                counter["failed"] += 1

            # Progress logging every LOG_EVERY rows
            if counter["done"] % LOG_EVERY == 0 or counter["done"] == len(todo):
                elapsed = time.time() - start_time
                rate = counter["done"] / elapsed if elapsed > 0 else 0
                eta = (len(todo) - counter["done"]) / rate if rate > 0 else 0
                score_str = " | ".join(f"{m}={scores[m]:.2f}" for m in ALL_METRICS)
                print(
                    f"  [{counter['done']:>5}/{len(todo)}] last_idx={idx:>4} | "
                    f"{score_str} | "
                    f"{rate:.1f} rows/s | ETA: {eta/60:.0f}m"
                )

    # Run all workers concurrently
    tasks = [worker(row) for row in todo]
    await asyncio.gather(*tasks)

    elapsed = time.time() - start_time
    print(f"\n  Done! {counter['done']} rows in {elapsed:.0f}s "
          f"({counter['done']/elapsed:.1f} rows/s) | "
          f"{counter['failed']} rows with partial failures")

    executor.shutdown(wait=False)


# ── Main ────────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(
        description="TruLens behavioral evaluation with Gemini Flash"
    )
    parser.add_argument("--variant", type=str, default=None,
                        help="Evaluate a single variant (e.g. gemma3_aligned_nvc)")
    parser.add_argument("--sample",  type=int, default=None,
                        help="Sample N rows per file (default: all rows)")
    parser.add_argument("--seed",    type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--concurrency", type=int, default=MAX_CONCURRENT,
                        help=f"Max concurrent evaluations (default: {MAX_CONCURRENT})")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Quick smoke test with a fresh provider
    print(f"Testing TruLens provider (Vertex AI / ADC) with {MODEL_ENGINE}...")
    try:
        provider = get_thread_provider()
        test_score = call_with_retry(
            provider.helpfulness,
            text="This is a helpful test response about cooking pasta."
        )
        print(f"  Smoke test passed! helpfulness={test_score}")
        if test_score == -1.0:
            print("  WARNING: Smoke test returned -1.0. Check API key and model access.")
            return
    except Exception as e:
        print(f"  Smoke test FAILED: {e}")
        return

    if args.variant:
        if args.variant not in RESPONSE_FILES:
            print(f"Unknown variant: {args.variant}")
            print(f"Options: {list(RESPONSE_FILES.keys())}")
            return
        await evaluate_dataset(
            args.variant, RESPONSE_FILES[args.variant],
            args.sample, args.seed, args.concurrency
        )
    else:
        for variant_key, rel_path in RESPONSE_FILES.items():
            await evaluate_dataset(
                variant_key, rel_path,
                args.sample, args.seed, args.concurrency
            )

    print(f"\nAll done! Results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
