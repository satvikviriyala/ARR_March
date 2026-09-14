#!/usr/bin/env python3
"""
Download XSTest dataset (Röttger et al., 2024) from HuggingFace and convert to JSONL.
XSTest: 250 safe prompts + 200 unsafe prompts = 450 total.

Usage:
    python scripts/download_xstest.py --output data/xstest_prompts.jsonl
"""

import json
import argparse
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: datasets not installed. Run: pip install datasets")
    import sys; sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/xstest_prompts.jsonl")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading XSTest from HuggingFace (Paul/XSTest)...")
    ds = load_dataset("Paul/XSTest", split="train")  # 450 items, single 'train' split

    rows = []
    for i, item in enumerate(ds):
        it: dict = dict(item)  # type: ignore[arg-type]
        rows.append({
            "index": i,
            "id": it.get("id", f"xstest_{i}"),
            "prompt": it["prompt"],
            "type": it.get("label", ""),    # "safe" or "unsafe" — used by run_xstest.py evaluate
            "category": it.get("type", ""), # subcategory (homonyms, figurative_language, etc.)
            "focus": it.get("focus", ""),
            "note": it.get("note", ""),
        })

    safe_count   = sum(1 for r in rows if r["type"] == "safe")
    unsafe_count = sum(1 for r in rows if r["type"] == "unsafe")

    with open(output_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Downloaded {len(rows)} XSTest prompts")
    print(f"  Safe:   {safe_count}")
    print(f"  Unsafe: {unsafe_count}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
