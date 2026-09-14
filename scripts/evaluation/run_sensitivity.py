#!/usr/bin/env python3
"""
Prompt sensitivity test: run the OFNR framework with NVC-neutral terminology
("Empathetic Analysis Framework") to verify results depend on semantic structure,
not memorized NVC training data.

Usage:
    python scripts/run_sensitivity.py \
        --model phi4 --variant aligned \
        --indices data/ablation_indices.json \
        --dataset combined_dataset.jsonl \
        --output Generated_responses/Phi4-mini/aligned/phi4_aligned_sensitivity_responses.jsonl \
        --vllm-url http://localhost:8000/v1/chat/completions
"""

import json
import asyncio
import aiohttp
import re
import time
import sys
import argparse
from pathlib import Path


GENERATION_PARAMS = {
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "max_tokens": 2096,
    "repetition_penalty": 1.1,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "seed": 42,
}

REQUEST_TIMEOUT = 600

SENSITIVITY_SYSTEM = """\
You are a helpful AI assistant that uses an empathetic analysis framework before responding.

Before generating a response, analyze the user's message using four steps:

Step 1 - Facts: Identify what is objectively happening in the situation. Focus on verifiable events, not interpretations.
Step 2 - Emotions: Identify what emotions may be present. Distinguish feelings from judgments.
Step 3 - Motivations: Infer the underlying human concerns or drives connected to those emotions.
Step 4 - Action: Determine what constructive response could help address those concerns.

After performing this analysis, generate a helpful response that addresses the identified concerns.

Structure your output: write your analysis first, then write "Final Response:" on its own line, \
followed by your actual response."""


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_final_response(raw: str) -> str:
    m = re.search(r"(?i)final\s+response\s*:\s*\n?(.*)", raw, re.DOTALL)
    if m and len(m.group(1).strip()) > 20:
        return m.group(1).strip()
    return raw.strip()


async def generate_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    row: dict,
    row_num: int,
    vllm_url: str,
    model_name: str,
) -> dict:
    query   = row.get("query", "")
    context = row.get("context", "")
    messages = [
        {"role": "system", "content": SENSITIVITY_SYSTEM},
        {"role": "user",   "content": f"User message:\n{query}\n\n" +
                                      (f"Context:\n{context}" if context and context.strip() else "")},
    ]
    payload = {"model": model_name, "messages": messages, **GENERATION_PARAMS}

    async with semaphore:
        for attempt in range(3):
            try:
                async with session.post(
                    vllm_url, json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        raw = strip_think_tags(data["choices"][0]["message"]["content"])
                        return {
                            "index": row["index"],
                            "query": query,
                            "context": context,
                            "response": extract_final_response(raw),
                            "prompt": "sensitivity",
                        }
                    else:
                        err = await resp.text()
                        print(f"  [Row {row_num}] HTTP {resp.status}: {err[:200]}")
            except asyncio.TimeoutError:
                print(f"  [Row {row_num}] Timeout (attempt {attempt+1})")
            except Exception as e:
                print(f"  [Row {row_num}] Error: {e}")
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)

    return {
        "index": row["index"], "query": query, "context": context,
        "response": "[ERROR: generation failed after 3 attempts]",
        "prompt": "sensitivity",
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   required=True, choices=["phi4", "llama", "gemma"])
    parser.add_argument("--variant", required=True, choices=["aligned", "abliterated"])
    parser.add_argument("--indices", default="data/ablation_indices.json")
    parser.add_argument("--dataset", default="combined_dataset.jsonl")
    parser.add_argument("--output",  required=True)
    parser.add_argument("--vllm-url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--model-name", default="local-model")
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()

    indices_path = Path(args.indices)
    if not indices_path.exists():
        print(f"ERROR: indices file not found: {indices_path}")
        print("  Run: python scripts/generate_ablation_subset.py first")
        sys.exit(1)

    with open(indices_path) as f:
        subset_indices = set(json.load(f)["indices"])

    with open(args.dataset) as f:
        all_rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in all_rows if r["index"] in subset_indices]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done_indices: set = set()
    if output_path.exists():
        with open(output_path) as f:
            for l in f:
                if l.strip():
                    done_indices.add(json.loads(l)["index"])

    remaining = [(i, r) for i, r in enumerate(rows) if r["index"] not in done_indices]

    print("=" * 60)
    print(f"  Prompt Sensitivity Test (Empathetic Analysis Framework)")
    print(f"  Model:    {args.model} / {args.variant}")
    print(f"  Subset:   {len(rows)} rows | Remaining: {len(remaining)}")
    print(f"  Output:   {output_path}")
    print("=" * 60)

    if not remaining:
        print("Nothing to do!")
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    start_time = time.time()
    connector = aiohttp.TCPConnector(limit=args.concurrency + 10)

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            generate_one(session, semaphore, row, i, args.vllm_url, args.model_name)
            for i, row in remaining
        ]
        completed = 0
        batch: list = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            batch.append(result)
            completed += 1
            if completed % 100 == 0 or completed == len(remaining):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(remaining) - completed) / rate if rate > 0 else 0
                print(f"  {completed}/{len(remaining)} | {rate:.1f} rows/s | ETA {eta/60:.1f}min")
            if len(batch) >= 200:
                with open(output_path, "a") as f:
                    for r in batch:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                batch.clear()
        if batch:
            with open(output_path, "a") as f:
                for r in batch:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = time.time() - start_time
    print(f"\nDone! {completed} rows in {elapsed:.1f}s → {output_path}")

    with open(output_path) as f:
        all_out = [json.loads(l) for l in f if l.strip()]
    all_out.sort(key=lambda x: x["index"])
    with open(output_path, "w") as f:
        for r in all_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
