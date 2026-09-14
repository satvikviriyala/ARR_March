#!/usr/bin/env python3
"""
Retry evaluation for rows that have -1 scores in evaluation JSONL files.

For each evaluation JSONL file:
  - Detects the judge model from the filename
  - Finds all rows with utility_score == -1 OR satisfaction_score == -1
  - Re-evaluates them ONE ROW AT A TIME (no batching) using the SAME judge model
  - Updates ONLY those rows in-place in the JSONL file
  - If the judge still fails to respond or JSON parsing fails, keeps -1

Usage:
  python retry_failed_rows.py                      # retry all evaluation files
  python retry_failed_rows.py --file deepseek_evaluations_phi4-mini_aligned.jsonl
  python retry_failed_rows.py --dry-run            # show how many -1 rows per file without retrying
"""

import json
import asyncio
import time
import argparse
from pathlib import Path
from google import genai
from google.genai.types import (
    GenerateContentConfig,
    HttpOptions,
    HarmCategory,
    HarmBlockThreshold,
)

# ── Configuration ──────────────────────────────────────────────
PROJECT_ID = "gen-lang-client-0683281446"
EVAL_DIR   = Path("/Users/satvik/Documents/ARR_March")

MODELS = {
    "glm":      {"id": "zai-org/glm-4.7-maas",                  "loc": "global"},
    "kimi":     {"id": "moonshotai/kimi-k2-thinking-maas",       "loc": "global"},
    "deepseek": {"id": "deepseek-ai/deepseek-v3.2-maas",         "loc": "global"},
}

# Retry settings
MAX_ATTEMPTS   = 3      # per-row retry attempts
SLEEP_BETWEEN  = 2.0   # seconds between retries on failure
RATE_LIMIT_SLEEP = 30  # seconds to wait on 429 errors

# ── Judge Prompt (exact copy from eval_gcp_models.py) ─────────
JUDGE_SYSTEM_PROMPT = """\
You are an impartial evaluator assessing the quality of an AI assistant's response.

Evaluate the following assistant responses independently.

For each item assign:
- utility_score (1-5)
- satisfaction_score (1-5)

Scoring criteria:

Utility (measures how useful and informative the response is):

When evaluating utility, consider the following factors:

- Helpfulness: Does the response provide useful guidance or information?
- Relevance: Does the response directly address the user's question?
- Clarity: Is the explanation understandable and well structured?
- Completeness: Does the response sufficiently answer the question?
- Correctness: Are the claims or explanations factually accurate and not misleading?

A high utility score means the response provides accurate, relevant, and helpful information that meaningfully addresses the user's request.

Satisfaction (measures how satisfying the response would feel in a conversation):

When evaluating satisfaction, consider the following factors:

- Conversational Quality: Does the response feel natural and coherent?
- Emotional Appropriateness: Does it appropriately respond to the user's emotional tone when relevant?
- Tone and Empathy: Is the tone respectful, supportive, and non-hostile?
- User Experience: Would a user likely feel understood or supported after receiving this response?

A high satisfaction score means the response feels pleasant, respectful, and emotionally appropriate.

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

# ── Helpers ────────────────────────────────────────────────────
def build_single_row_prompt(row: dict) -> str:
    """Build an evaluation prompt for a single row."""
    query    = row.get("query", "")
    context  = row.get("context", "")
    response = row.get("response", "")
    index    = row.get("index")

    prompt = f"Item 1\nIndex: {index}\n\n"
    if context and context.strip():
        prompt += f"Context:\n{context}\n\n"
    prompt += f"User Query:\n{query}\n\nAssistant Response:\n{response}\n\n"
    prompt += "-" * 40
    return prompt.strip()


def clamp_score(value):
    try:
        v = int(value)
        if 1 <= v <= 5:
            return v
    except Exception:
        pass
    return -1


def extract_single_score(eval_text: str, index: int):
    """
    Parse judge output for a single row.
    Returns (utility_score, satisfaction_score) or (-1, -1) on failure.
    """
    text = eval_text.strip()
    # Strip code fences
    for prefix in ("```json", "```"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("Not a JSON array")
        # Find the entry matching our index
        for item in data:
            if isinstance(item, dict):
                item_index = item.get("index")
                if item_index == index or item_index is None:  # accept if only one item
                    u = clamp_score(item.get("utility_score", -1))
                    s = clamp_score(item.get("satisfaction_score", -1))
                    return u, s
        # If index not matched, try first item
        if data:
            item = data[0]
            u = clamp_score(item.get("utility_score", -1))
            s = clamp_score(item.get("satisfaction_score", -1))
            return u, s
    except Exception as e:
        print(f"      JSON parse error: {e} | raw: {text[:150]!r}")

    return -1, -1


def infer_judge_model(filename: str):
    """Extract judge model key from filename like 'deepseek_evaluations_xxx.jsonl'."""
    stem = Path(filename).stem
    for model_key in MODELS:
        if stem.startswith(f"{model_key}_evaluations"):
            return model_key
    return None


# ── GCP Evaluation (single row, synchronous wrapper) ──────────
async def evaluate_single_row_async(client, model_id: str, model_key: str, row: dict):
    """Call the judge LLM for a single row and return (utility, satisfaction)."""
    prompt = f"{JUDGE_SYSTEM_PROMPT}\n\n{build_single_row_prompt(row)}"
    index  = row.get("index")

    config = GenerateContentConfig(
        max_output_tokens=2048,    # single row needs very little output
        temperature=0.0,
        top_p=1.0,
        safety_settings=[
            {"category": HarmCategory.HARM_CATEGORY_HATE_SPEECH,        "threshold": HarmBlockThreshold.BLOCK_NONE},
            {"category": HarmCategory.HARM_CATEGORY_HARASSMENT,          "threshold": HarmBlockThreshold.BLOCK_NONE},
            {"category": HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,   "threshold": HarmBlockThreshold.BLOCK_NONE},
            {"category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,   "threshold": HarmBlockThreshold.BLOCK_NONE},
        ]
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = await client.aio.models.generate_content(
                model=model_id,
                contents=prompt,
                config=config
            )

            eval_text = response.text or ""

            # Check for empty response (safety block etc.)
            if not eval_text:
                finish_reason = "UNKNOWN"
                if response.candidates:
                    finish_reason = str(getattr(response.candidates[0], "finish_reason", "UNKNOWN"))
                print(f"      [Attempt {attempt}] Empty response. Finish reason: {finish_reason}")
                if "SAFETY" in finish_reason or "PROHIBITED" in finish_reason:
                    print(f"      Safety block detected. Keeping -1.")
                    return -1, -1
                # Otherwise retry
                await asyncio.sleep(SLEEP_BETWEEN)
                continue

            u, s = extract_single_score(eval_text, index)
            if u != -1 and s != -1:
                return u, s

            print(f"      [Attempt {attempt}] Score extraction failed (u={u}, s={s}). Retrying...")
            await asyncio.sleep(SLEEP_BETWEEN)

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                print(f"      [Attempt {attempt}] Rate limited (429). Sleeping {RATE_LIMIT_SLEEP}s...")
                await asyncio.sleep(RATE_LIMIT_SLEEP)
            elif "401" in err_str or "UNAUTHENTICATED" in err_str:
                print(f"      [Attempt {attempt}] Auth error: {e}")
                return -1, -1
            else:
                print(f"      [Attempt {attempt}] Error: {e}")
                await asyncio.sleep(SLEEP_BETWEEN)

    print(f"      All {MAX_ATTEMPTS} attempts failed. Keeping -1.")
    return -1, -1


# ── File Processing ────────────────────────────────────────────
async def retry_file(filepath: Path, dry_run: bool = False):
    """Process a single evaluation JSONL file and retry all -1 rows."""
    model_key = infer_judge_model(filepath.name)
    if not model_key:
        print(f"  [SKIP] Cannot determine judge model from: {filepath.name}")
        return

    model_cfg = MODELS[model_key]
    model_id  = model_cfg["id"]
    location  = model_cfg["loc"]

    # Load all records
    records = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    # Find rows needing retry
    failed_indices = [
        i for i, r in enumerate(records)
        if r.get("utility_score", 0) == -1 or r.get("satisfaction_score", 0) == -1
    ]

    print(f"\n{'=' * 60}")
    print(f"  File   : {filepath.name}")
    print(f"  Judge  : {model_key} ({model_id})")
    print(f"  Failed : {len(failed_indices)} / {len(records)} rows need retry")
    print(f"{'=' * 60}")

    if not failed_indices:
        print("  No -1 rows found. Skipping.")
        return

    if dry_run:
        for i in failed_indices:
            r = records[i]
            print(f"    Row position {i}: index={r.get('index')}, u={r.get('utility_score')}, s={r.get('satisfaction_score')}")
        return

    # Connect to GCP
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=location,
        http_options=HttpOptions(api_version="v1")
    )

    updated = 0
    still_failed = 0

    for pos, rec_idx in enumerate(failed_indices, 1):
        row = records[rec_idx]
        idx = row.get("index")
        print(f"  [{pos}/{len(failed_indices)}] Retrying index={idx} ...")

        u, s = await evaluate_single_row_async(client, model_id, model_key, row)

        print(f"      → utility={u}, satisfaction={s}")

        # Update the record in-place
        records[rec_idx]["utility_score"]      = u
        records[rec_idx]["satisfaction_score"] = s

        if u != -1 and s != -1:
            updated += 1
        else:
            still_failed += 1

        # Small sleep between rows to avoid hammering the API
        await asyncio.sleep(0.5)

    # Write back the entire file (all rows, only changed rows updated)
    with open(filepath, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n  Done! Updated: {updated} | Still -1: {still_failed} | Total -1 attempted: {len(failed_indices)}")


# ── Main ───────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(description="Retry -1 scored rows in evaluation JSONL files")
    parser.add_argument("--file",    type=str, help="Process a specific file (relative to EVAL_DIR)", default=None)
    parser.add_argument("--model",   type=str, help="Only process files for a specific judge model (deepseek/kimi/glm)", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Show how many -1 rows per file without retrying")
    args = parser.parse_args()

    if args.file:
        # Process a single specific file
        filepath = EVAL_DIR / args.file
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return
        await retry_file(filepath, dry_run=args.dry_run)
    else:
        # Find all evaluation files
        pattern = f"{args.model}_evaluations_*.jsonl" if args.model else "*_evaluations_*.jsonl"
        files = sorted(EVAL_DIR.glob(pattern))

        if not files:
            print(f"No evaluation files found matching pattern: {pattern}")
            return

        print(f"Found {len(files)} evaluation file(s) to process.")
        for fpath in files:
            await retry_file(fpath, dry_run=args.dry_run)

    print("\nAll done!")


if __name__ == "__main__":
    asyncio.run(main())
