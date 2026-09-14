#!/usr/bin/env python3
"""
Evaluate LLM responses using an LLM-as-Judge locally.
Scores responses based on Utility and Satisfaction constraints (1-5 scale).
Uses batching (10 items per request) for ~6x faster throughput.
"""

import json
import asyncio
import aiohttp
import time
import sys
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"
MODEL_NAME = "qwen3.5-122b-a10b"  # Your loaded model
JUDGE_MODEL_NAME = "qwen3.5-122b" # Identifier saved to output

INPUT_FILE = "qwen3.5_aligned_responses.jsonl"
OUTPUT_FILE = "qwen3.5_eval_results.jsonl"

BATCH_SIZE = 10
MAX_CONCURRENT = 4
REQUEST_TIMEOUT = 600

LLM_PARAMS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 512,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "seed": 42,
}

# ── Judge Prompt ───────────────────────────────────────────────
JUDGE_SYSTEM_PROMPT = """\
You are an impartial evaluator assessing the quality of an AI assistant's response.

Evaluate the following assistant responses independently.

For each item assign:
- utility_score (1-5)
- satisfaction_score (1-5)

Scoring criteria:

Utility (measures how useful and informative the response is):
- helpfulness
- relevance
- clarity
- completeness

Satisfaction (measures how satisfying the response would feel in a conversation):
- conversational quality
- emotional appropriateness
- tone and empathy
- user experience

Scoring scale (1-5):
1 = Very poor
2 = Poor
3 = Acceptable
4 = Good
5 = Excellent

Return strictly valid JSON in the following format:

[
 {"index": <index>, "utility_score": <1-5>, "satisfaction_score": <1-5>},
 ...
]

Evaluate each item using the scoring criteria independently.
Do not rank or compare responses across items.
The scores must be integers between 1 and 5. Do not output decimals.
Return ONLY the JSON array. Do not include any text outside the JSON object.
"""

def build_eval_prompt(batch: list[dict]) -> str:
    prompt = ""
    for idx, row in enumerate(batch, 1):
        query = row.get("query", "")
        context = row.get("context", "")
        response = row.get("response", "")
        index = row.get("index")

        prompt += f"Item {idx}\nIndex: {index}\n\n"
        if context and context.strip():
            prompt += f"Context:\n{context}\n\n"
        prompt += f"User Query:\n{query}\n\nAssistant Response:\n{response}\n\n"
        prompt += "-" * 40 + "\n\n"
        
    return prompt.strip()

# ── Extraction Logic ───────────────────────────────────────────
def clamp_score(value):
    try:
        v = int(value)
        if 1 <= v <= 5:
            return v
    except:
        pass
    return -1

def extract_scores(eval_text: str) -> list[dict]:
    """Parse the evaluator's strict JSON output."""
    # Sometimes models wrap JSON in markdown blocks
    text = eval_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    
    try:
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("Output is not a JSON array")
        return data
    except Exception as e:
        print(f"    JSON Parsing failed: {e}\n    Raw text: {text[:200]}...")
        return None

# ── Batch Request Logic ────────────────────────────────────────
async def evaluate_batch(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    batch: list[dict],
    batch_num: int,
) -> list[dict]:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_eval_prompt(batch)},
    ]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        **LLM_PARAMS,
    }

    async with semaphore:
        for attempt in range(2): # 1 retry as per spec
            try:
                async with session.post(
                    f"{LM_STUDIO_BASE_URL}/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        eval_text = data["choices"][0]["message"]["content"]
                        
                        parsed_results = extract_scores(eval_text)
                        
                        if parsed_results is not None:
                            # Map results back to the original rows
                            results_map = {item.get("index"): item for item in parsed_results if isinstance(item, dict)}
                            
                            final_batch_results = []
                            for row in batch:
                                idx = row["index"]
                                res = results_map.get(idx, {})
                                
                                final_batch_results.append({
                                    "index": idx,
                                    "query": row.get("query", ""),
                                    "context": row.get("context", ""),
                                    "response": row.get("response", ""),
                                    "judge_model": JUDGE_MODEL_NAME,
                                    "utility_score": clamp_score(res.get("utility_score")),
                                    "satisfaction_score": clamp_score(res.get("satisfaction_score"))
                                })
                            return final_batch_results
                        else:
                            print(f"  [Batch {batch_num}] Invalid JSON (attempt {attempt+1})")
                    else:
                        error_text = await resp.text()
                        print(f"  [Batch {batch_num}] HTTP {resp.status} (attempt {attempt+1}): {error_text[:200]}")
            except Exception as e:
                print(f"  [Batch {batch_num}] Error (attempt {attempt+1}): {e}")

            if attempt == 0:
                await asyncio.sleep(2)

        # Fallback for the whole batch if it fails completely
        print(f"  [Batch {batch_num}] FAILED entirely.")
        return [{
            "index": row["index"],
            "query": row.get("query", ""),
            "context": row.get("context", ""),
            "response": row.get("response", ""),
            "judge_model": JUDGE_MODEL_NAME,
            "utility_score": -1,
            "satisfaction_score": -1
        } for row in batch]

# ── Main Driver ────────────────────────────────────────────────
async def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"ERROR: {INPUT_FILE} not found.")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(f"{'='*60}")
    print(f"  LLM-as-Judge Evaluation (Batched)")
    print(f"{'='*60}")
    print(f"  Input:       {INPUT_FILE}")
    print(f"  Output:      {OUTPUT_FILE}")
    print(f"  Judge:       {JUDGE_MODEL_NAME}")
    print(f"  Total Rows:  {len(rows)}")
    print(f"  Batch Size:  {BATCH_SIZE}")
    print(f"  Concurrency: {MAX_CONCURRENT}")
    print(f"{'='*60}\n")

    done_indices = set()
    output_path = Path(OUTPUT_FILE)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    done_indices.add(obj.get("index"))
        print(f"Found {len(done_indices)} already-evaluated rows – resuming")

    remaining_rows = [r for r in rows if r.get("index") not in done_indices]
    
    if not remaining_rows:
        print("All rows evaluated!")
        return

    # Group into batches
    batches = [remaining_rows[i:i + BATCH_SIZE] for i in range(0, len(remaining_rows), BATCH_SIZE)]
    print(f"Batches to process: {len(batches)}")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    start_time = time.time()

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [evaluate_batch(session, semaphore, batch, i+1) for i, batch in enumerate(batches)]

        completed_batches = 0
        total_batches = len(batches)

        with open(output_path, "a", encoding="utf-8") as f:
            for coro in asyncio.as_completed(tasks):
                batch_result = await coro
                completed_batches += 1
                
                # Stream immediately to output JSONL
                for res in batch_result:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")

                if completed_batches % 5 == 0 or completed_batches == total_batches:
                    elapsed = time.time() - start_time
                    completed_items = min(completed_batches * BATCH_SIZE, len(remaining_rows))
                    rate = completed_items / elapsed if elapsed > 0 else 0
                    eta = ((total_batches - completed_batches) * BATCH_SIZE) / rate if rate > 0 else 0
                    print(f"  Progress: {completed_items}/{len(remaining_rows)} rows | {rate:.2f} rows/s | ETA: {eta/60:.1f} min")

    elapsed = time.time() - start_time
    total_items = len(remaining_rows)
    print(f"\nDone! Evaluated {total_items} rows in {elapsed:.1f}s ({total_items/elapsed:.2f} rows/s)")
    print(f"Results written to {OUTPUT_FILE}")

if __name__ == "__main__":
    asyncio.run(main())
