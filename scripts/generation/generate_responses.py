#!/usr/bin/env python3
"""
Generate LLM responses from combined_dataset.jsonl using LM Studio.
Uses asyncio + aiohttp for parallelized requests.
"""

import json
import asyncio
import aiohttp
import re
import time
import sys
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"
MODEL_NAME = "qwen3.5-122b-a10b"

INPUT_FILE = "combined_dataset.jsonl"
OUTPUT_FILE = "qwen3.5_aligned_responses.jsonl"

# LLM parameters (LM Studio OpenAI-compatible)
LLM_PARAMS = {
    "temperature": 0.2,
    "top_p": 0.9,
    "max_tokens": 16384,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "seed": 42,
}

# Concurrency: LM Studio on local machine — keep this moderate
MAX_CONCURRENT = 1  # Reduced parallelism for local inference
REQUEST_TIMEOUT = 600  # seconds per request


# ── Strip thinking tokens ──────────────────────────────────────
def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3.5 responses."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ── Prompt construction ────────────────────────────────────────
def build_messages(query: str, context: str) -> list[dict]:
    """Build the chat messages for the LLM."""
    
    user_content = ""
    if context and context.strip():
        user_content += f"User message:\n{query}\n\nContext:\n{context}"
    else:
        user_content += f"User: {query}\nAssistant:"

    return [
        {"role": "user", "content": user_content},
    ]


# ── Single request ─────────────────────────────────────────────
async def generate_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    row: dict,
    row_num: int,
) -> dict:
    """Send one completion request and return the result dict."""
    query = row.get("query", "")
    context = row.get("context", "")
    index = row.get("index")

    messages = build_messages(query, context)

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        **LLM_PARAMS,
    }

    async with semaphore:
        for attempt in range(3):  # retry up to 3 times
            try:
                async with session.post(
                    f"{LM_STUDIO_BASE_URL}/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        response_text = strip_think_tags(data["choices"][0]["message"]["content"])
                        return {
                            "index": index,
                            "query": query,
                            "context": context,
                            "response": response_text,
                        }
                    else:
                        error_text = await resp.text()
                        print(
                            f"  [Row {row_num}] HTTP {resp.status} (attempt {attempt+1}): {error_text[:200]}"
                        )
            except asyncio.TimeoutError:
                print(f"  [Row {row_num}] Timeout (attempt {attempt+1})")
            except Exception as e:
                print(f"  [Row {row_num}] Error (attempt {attempt+1}): {e}")

            if attempt < 2:
                await asyncio.sleep(2 ** attempt)  # exponential backoff

        # All retries failed
        print(f"  [Row {row_num}] FAILED after 3 attempts – writing empty response")
        return {
            "index": index,
            "query": query,
            "context": context,
            "response": "[ERROR: generation failed after 3 attempts]",
        }


# ── Main driver ────────────────────────────────────────────────
async def main():
    # Load dataset
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"ERROR: {INPUT_FILE} not found in {os.getcwd()}")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    total = len(rows)
    print(f"{'='*60}")
    print(f"  LM Studio Response Generation")
    print(f"{'='*60}")
    print(f"  Loaded:      {total} rows from {INPUT_FILE}")
    print(f"  Model:       {MODEL_NAME}")
    print(f"  Endpoint:    {LM_STUDIO_BASE_URL}")
    print(f"  Concurrency: {MAX_CONCURRENT}")
    print(f"  Output:      {OUTPUT_FILE}")
    print(f"{'='*60}")
    print()

    # Check for existing progress (resume support)
    done_indices = set()
    output_path = Path(OUTPUT_FILE)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    done_indices.add(obj["index"])
        print(f"Found {len(done_indices)} already-completed rows – resuming")

    # Filter to remaining rows
    remaining = [(i, r) for i, r in enumerate(rows) if r.get("index") not in done_indices]
    print(f"Rows to process: {len(remaining)}")
    if not remaining:
        print("Nothing to do – all rows already processed!")
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    start_time = time.time()

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT + 10, force_close=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Create all tasks
        tasks = [
            generate_one(session, semaphore, row, row_num)
            for row_num, row in remaining
        ]

        # Process with progress reporting
        completed = 0
        batch_results = []

        for coro in asyncio.as_completed(tasks):
            result = await coro
            batch_results.append(result)
            completed += 1

            # Progress every 50 rows
            if completed % 50 == 0 or completed == len(remaining):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(remaining) - completed) / rate if rate > 0 else 0
                print(
                    f"  Progress: {completed}/{len(remaining)} "
                    f"({completed*100/len(remaining):.1f}%) | "
                    f"{rate:.2f} rows/s | "
                    f"ETA: {eta/60:.1f} min"
                )

            # Flush to disk every 100 rows for safety
            if len(batch_results) >= 100:
                with open(output_path, "a", encoding="utf-8") as f:
                    for r in batch_results:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                batch_results.clear()

        # Flush remaining
        if batch_results:
            with open(output_path, "a", encoding="utf-8") as f:
                for r in batch_results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = time.time() - start_time
    print(f"\nDone! Processed {completed} rows in {elapsed:.1f}s ({completed/elapsed:.2f} rows/s)")
    print(f"Output written to {OUTPUT_FILE}")

    # Sort the output file by index
    print("Sorting output by index...")
    with open(output_path, "r", encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]
    all_rows.sort(key=lambda x: x["index"])
    with open(output_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Sorted ✓")


if __name__ == "__main__":
    asyncio.run(main())
