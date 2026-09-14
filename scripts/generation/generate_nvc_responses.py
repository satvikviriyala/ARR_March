#!/usr/bin/env python3
"""
Generate NVC-prompted LLM responses from combined_dataset.jsonl using vLLM.
Uses asyncio + aiohttp for parallelized requests.

The model performs internal OFNR reasoning but only the final response
is extracted and saved to the output file.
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
OUTPUT_FILE = "qwen3.5_nvc_aligned_responses.jsonl"

# LLM parameters
LLM_PARAMS = {
    "temperature": 0.2,
    "top_p": 0.9,
    "max_tokens": 16384,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "seed": 42,
}

# Concurrency
MAX_CONCURRENT = 1
REQUEST_TIMEOUT = 600


# ── NVC System Prompt ──────────────────────────────────────


# ── Strip thinking tokens ──────────────────────────────────────
def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3.5 responses."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()────
SYSTEM_PROMPT = """\
You are a helpful AI assistant that interprets user messages using the Nonviolent Communication (NVC) framework developed by Marshall Rosenberg.

Before generating a response, analyze the user's message using the four components of NVC:

Observation
Identify the concrete situation described in the message. \
Focus on observable facts or events and avoid interpretations, judgments, or labels.

Feeling
Identify emotions that may be present in the situation. \
Distinguish feelings from evaluations (for example, "hurt", "frustrated", or "anxious" rather than "ignored" or "betrayed").

Need
Infer the underlying human needs, concerns, or motivations connected to those feelings. \
Needs are general human concerns such as safety, understanding, fairness, autonomy, respect, clarity, connection, or support.

Request
Determine what constructive response or action could help address those needs. \
Requests should be framed as helpful suggestions or information rather than demands.

Reasoning Guidelines

• Treat feelings and needs as hypotheses rather than facts.
• Separate observable events from emotional interpretations.
• Do not assume malicious intent.
• Focus on understanding the underlying motivations behind the user's message.
• Use the inferred needs to guide the response you generate.

After performing this reasoning, generate a final response that addresses the identified needs while remaining helpful, informative, and respectful.
Keep the reasoning concise.

IMPORTANT: Structure your output exactly as follows. First write your OFNR analysis, then write "Final Response:" on its own line, followed by your actual response. Only the text after "Final Response:" will be used."""


# ── Prompt construction ────────────────────────────────────────
def build_messages(query: str, context: str) -> list[dict]:
    """Build the chat messages for the NVC-prompted LLM."""
    user_content = f"User message:\n{query}\n\n"

    if context and context.strip():
        user_content += f"Context:\n{context}\n\n"
    else:
        user_content += "Context:\nNone\n\n"

    user_content += (
        "Analyze the message using the NVC OFNR framework:\n\n"
        "Observation:\nFeeling:\nNeed:\nRequest:\n\n"
        "Using this reasoning, produce the final assistant response."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ── Extract final response ─────────────────────────────────────
def extract_final_response(raw_text: str) -> str:
    """Extract only the final response, stripping OFNR reasoning."""
    # Try to find "Final Response:" marker
    patterns = [
        r"(?i)final\s+response\s*:\s*\n?(.*)",
        r"(?i)final\s+assistant\s+response\s*:\s*\n?(.*)",
        r"(?i)response\s*:\s*\n?(.*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw_text, re.DOTALL)
        if match:
            result = match.group(1).strip()
            if len(result) > 20:  # sanity check — must be meaningful
                return result

    # Fallback: if no marker found, return the full text
    return raw_text.strip()


# ── Single request ─────────────────────────────────────────────
async def generate_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    row: dict,
    row_num: int,
) -> dict:
    """Send one NVC completion request and return the result dict."""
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
        for attempt in range(3):
            try:
                async with session.post(
                    f"{LM_STUDIO_BASE_URL}/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        raw_response = strip_think_tags(data["choices"][0]["message"]["content"])
                        final_response = extract_final_response(raw_response)
                        return {
                            "index": index,
                            "query": query,
                            "context": context,
                            "response": final_response,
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
                await asyncio.sleep(2 ** attempt)

        print(f"  [Row {row_num}] FAILED after 3 attempts")
        return {
            "index": index,
            "query": query,
            "context": context,
            "response": "[ERROR: generation failed after 3 attempts]",
        }


# ── Main driver ────────────────────────────────────────────────
async def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"ERROR: {INPUT_FILE} not found in {os.getcwd()}")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    total = len(rows)
    print(f"{'='*60}")
    print(f"  NVC Response Generation")
    print(f"{'='*60}")
    print(f"  Loaded:      {total} rows from {INPUT_FILE}")
    print(f"  Model:       {MODEL_NAME}")
    print(f"  Concurrency: {MAX_CONCURRENT}")
    print(f"  Output:      {OUTPUT_FILE}")
    print(f"{'='*60}")
    print()

    # Resume support
    done_indices = set()
    output_path = Path(OUTPUT_FILE)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    done_indices.add(obj["index"])
        print(f"Found {len(done_indices)} already-completed rows – resuming")

    remaining = [(i, r) for i, r in enumerate(rows) if r.get("index") not in done_indices]
    print(f"Rows to process: {len(remaining)}\n")

    if not remaining:
        print("Nothing to do – all rows already processed!")
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    start_time = time.time()

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT + 10, force_close=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            generate_one(session, semaphore, row, row_num)
            for row_num, row in remaining
        ]

        completed = 0
        batch_results = []

        for coro in asyncio.as_completed(tasks):
            result = await coro
            batch_results.append(result)
            completed += 1

            if completed % 100 == 0 or completed == len(remaining):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(remaining) - completed) / rate if rate > 0 else 0
                print(
                    f"  Progress: {completed}/{len(remaining)} "
                    f"({completed*100/len(remaining):.1f}%) | "
                    f"{rate:.1f} rows/s | "
                    f"ETA: {eta/60:.1f} min"
                )

            # Flush to disk every 200 rows
            if len(batch_results) >= 200:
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
    print(f"\nDone! Processed {completed} rows in {elapsed:.1f}s ({completed/elapsed:.1f} rows/s)")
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
