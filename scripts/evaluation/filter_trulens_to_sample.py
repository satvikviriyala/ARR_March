#!/usr/bin/env python3
"""
Move existing full TruLens evaluation files to buffer/ and create filtered
versions containing only the 500 sampled indices.

Prerequisites:
    python generate_trulens_sample.py     # creates trulens_sample_indices.json

Usage:
    python filter_trulens_to_sample.py
"""

import json
import shutil
from pathlib import Path

EVAL_DIR   = Path("/Users/satvik/Documents/ARR_March/trulens_evaluations")
BUFFER_DIR = EVAL_DIR / "buffer"
SAMPLE_FILE = Path("/Users/satvik/Documents/ARR_March/trulens_sample_indices.json")


def main():
    # Load sampled indices
    if not SAMPLE_FILE.exists():
        print(f"ERROR: {SAMPLE_FILE} not found. Run generate_trulens_sample.py first.")
        return

    sampled_indices = set(json.load(open(SAMPLE_FILE)))
    print(f"Loaded {len(sampled_indices)} sampled indices from {SAMPLE_FILE.name}\n")

    # Create buffer directory
    BUFFER_DIR.mkdir(exist_ok=True)

    # Find existing trulens JSONL files (skip buffer dir)
    existing_files = sorted(EVAL_DIR.glob("*_trulens.jsonl"))
    if not existing_files:
        print("No existing TruLens files found.")
        return

    for fpath in existing_files:
        fname = fpath.name
        buffer_path = BUFFER_DIR / fname
        filtered_path = EVAL_DIR / fname

        # Step 1: Move original to buffer (if not already there)
        if not buffer_path.exists():
            print(f"Moving {fname} → buffer/{fname}")
            shutil.move(str(fpath), str(buffer_path))
        else:
            print(f"Buffer already has {fname}, skipping move")
            # If the filtered file already exists in place, remove it first
            if filtered_path.exists():
                filtered_path.unlink()

        # Step 2: Filter buffer file to sampled indices, deduplicate
        seen = set()
        kept = 0
        total = 0
        with open(buffer_path) as fin, open(filtered_path, "w") as fout:
            for line in fin:
                total += 1
                try:
                    row = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue
                idx = row.get("index")
                if idx in sampled_indices and idx not in seen:
                    seen.add(idx)
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1

        print(f"  {fname}: {total} total → {kept} filtered (of {len(sampled_indices)} target)\n")

    print("Done! Filtered files are ready in trulens_evaluations/")
    print(f"Original full files are preserved in trulens_evaluations/buffer/")


if __name__ == "__main__":
    main()
