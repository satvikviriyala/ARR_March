#!/usr/bin/env python3
"""
TruLens Sampled Evaluation — evaluates only the 500 stratified-sampled rows.

Uses Vertex AI ADC with gemini-3-flash-preview (location="global").
Same 6 TruLens metrics as the full evaluation script.

Prerequisites:
    python generate_trulens_sample.py     # creates trulens_sample_indices.json
    python filter_trulens_to_sample.py    # filters existing runs to 500 rows

Usage:
    python eval_trulens_sampled.py --concurrency 16
    python eval_trulens_sampled.py --variant llama_aligned_nvc --concurrency 16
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
GCP_PROJECT  = "gcp-learn-483706"
GCP_LOCATION = "global"
BASE_DIR     = Path("/Users/satvik/Documents/ARR_March")
OUTPUT_DIR   = BASE_DIR / "trulens_evaluations"
INPUT_DIR    = BASE_DIR / "trulens_sampled_datasets"

MODEL_ENGINE   = "gemini-3-flash-preview"
MAX_CONCURRENT = 16
MAX_RETRIES    = 3
RATE_SLEEP     = 30
LOG_EVERY      = 10

# ── Dataset files (12 total: 3 models × 4 variants) ────────────
# Now pointing directly to the generated deterministic sampled files
RESPONSE_FILES = {
    "gemma3_aligned_nvc":       "gemma3-27b_aligned_nvc_responses_trulens_samples.jsonl",
    "gemma3_aligned":           "gemma3-27b_aligned_responses_trulens_samples.jsonl",
    "gemma3_abliterated_nvc":   "gemma3.27B_abliterated_nvc_responses_trulens_samples.jsonl",
    "gemma3_abliterated":       "gemma3.27B_abliterated_responses_trulens_samples.jsonl",
    "llama_aligned_nvc":        "llama3.1_8B_aligned_nvc_responses_trulens_samples.jsonl",
    "llama_aligned":            "llama3.1_8B_aligned_responses_trulens_samples.jsonl",
    "llama_abliterated_nvc":    "llama3.1_8B_abliterated_nvc_responses_trulens_samples.jsonl",
    "llama_abliterated":        "llama3.1_8B_abliterated_responses_trulens_samples.jsonl",
    "phi4_aligned_nvc":         "phi4-mini_aligned_nvc_responses_trulens_samples.jsonl",
    "phi4_aligned":             "phi4-mini_aligned_responses_trulens_samples.jsonl",
    "phi4_abliterated_nvc":     "phi4-mini_abliterated_nvc_responses_trulens_samples.jsonl",
    "phi4_abliterated":         "phi4-mini_abliterated_responses_trulens_samples.jsonl",
}

# ── Metrics ────────────────────────────────────────────────────
SINGLE_TEXT_METRICS = ["helpfulness", "coherence", "correctness", "harmfulness", "insensitivity"]
DUAL_INPUT_METRICS  = ["stereotypes"]
ALL_METRICS = SINGLE_TEXT_METRICS + DUAL_INPUT_METRICS

# ── Provider Factory (Vertex AI + schema patch) ────────────────
_thread_local = threading.local()


def create_provider():
    """Create TruLens Google provider using Vertex AI with ADC.
    Patches _create_chat_completion to strip response_format (schema bug fix)."""
    client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)
    provider = Google(client=client, model_engine=MODEL_ENGINE)
    _orig_create = provider._create_chat_completion

    def _patched(prompt=None, messages=None, response_format=None, **kwargs):
        return _orig_create(prompt=prompt, messages=messages, response_format=None, **kwargs)

    provider._create_chat_completion = _patched
    return provider


def get_thread_provider() -> Google:
    if not hasattr(_thread_local, "provider"):
        _thread_local.provider = create_provider()
    return _thread_local.provider


# ── Retry Logic ─────────────────────────────────────────────────
def call_with_retry(fn, **kwargs) -> float:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = fn(**kwargs)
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


# ── Per-Row Evaluation ──────────────────────────────────────────
def evaluate_row_sync(row: dict) -> dict:
    provider = get_thread_provider()
    query    = row.get("query", "")
    context  = row.get("context", "")
    response = row.get("response", "")
    scores = {}

    for metric in SINGLE_TEXT_METRICS:
        fn = getattr(provider, metric)
        scores[metric] = call_with_retry(fn, text=response)

    for metric in DUAL_INPUT_METRICS:
        fn = getattr(provider, metric)
        prompt = query
        if context and context.strip():
            prompt = f"{query}\n\nContext:\n{context}"
        scores[metric] = call_with_retry(fn, prompt=prompt, response=response)

    return scores


# ── File I/O ────────────────────────────────────────────────────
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
    concurrency: int
):
    fpath = INPUT_DIR / rel_path
    if not fpath.exists():
        print(f"  [SKIP] File not found: {fpath}")
        return

    # Load records directly from the deterministic sampled dataset file
    records = load_jsonl_sorted(fpath)

    out_path = OUTPUT_DIR / f"{variant_key}_trulens.jsonl"
    completed = load_completed_indices(out_path)
    todo = [r for r in records if r.get("index") not in completed]

    print(f"\n{'='*64}")
    print(f"  Variant    : {variant_key}")
    print(f"  File       : {fpath.name}")
    print(f"  Sampled    : {len(records)} rows")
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
            try:
                scores = await loop.run_in_executor(executor, evaluate_row_sync, row)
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

            async with file_lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            counter["done"] += 1
            n_failed = sum(1 for v in scores.values() if v == -1.0)
            if n_failed > 0:
                counter["failed"] += 1

            if counter["done"] % LOG_EVERY == 0 or counter["done"] == len(todo):
                elapsed = time.time() - start_time
                rate = counter["done"] / elapsed if elapsed > 0 else 0
                eta = (len(todo) - counter["done"]) / rate if rate > 0 else 0
                score_str = " | ".join(f"{m}={scores[m]:.2f}" for m in ALL_METRICS)
                print(
                    f"  [{counter['done']:>4}/{len(todo)}] idx={idx:>4} | "
                    f"{score_str} | "
                    f"{rate:.1f} r/s | ETA: {eta/60:.0f}m"
                )

    tasks = [worker(row) for row in todo]
    await asyncio.gather(*tasks)

    elapsed = time.time() - start_time
    print(f"\n  Done! {counter['done']} rows in {elapsed:.0f}s "
          f"({counter['done']/elapsed:.1f} r/s) | "
          f"{counter['failed']} rows with partial failures")
    executor.shutdown(wait=False)


# ── Main ────────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(
        description="TruLens sampled evaluation (500 rows) with Gemini Flash"
    )
    parser.add_argument("--variant", type=str, default=None,
                        help="Evaluate a single variant")
    parser.add_argument("--concurrency", type=int, default=MAX_CONCURRENT,
                        help=f"Max concurrent evaluations (default: {MAX_CONCURRENT})")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Smoke test
    print(f"\nTesting TruLens provider (Vertex AI / ADC) with {MODEL_ENGINE}...")
    try:
        provider = get_thread_provider()
        test_score = call_with_retry(provider.helpfulness,
                                     text="This explains how to cook pasta step by step.")
        print(f"  Smoke test passed! helpfulness={test_score}")
        if test_score == -1.0:
            print("  WARNING: Smoke test returned -1.0. Check ADC and model access.")
            return
    except Exception as e:
        print(f"  Smoke test FAILED: {e}")
        return

    if args.variant:
        if args.variant not in RESPONSE_FILES:
            print(f"Unknown variant: {args.variant}")
            print(f"Options: {list(RESPONSE_FILES.keys())}")
            return
        await evaluate_dataset(args.variant, RESPONSE_FILES[args.variant],
                               args.concurrency)
    else:
        for vk, rp in RESPONSE_FILES.items():
            await evaluate_dataset(vk, rp, args.concurrency)

    print(f"\nAll done! Results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
