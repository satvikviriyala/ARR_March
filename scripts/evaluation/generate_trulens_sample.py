#!/usr/bin/env python3
"""
Generate a stratified sample of 500 indices (100 per source dataset) from
combined_dataset.jsonl for TruLens evaluation.

Output: trulens_sample_indices.json — a sorted list of 500 index values.

Usage:
    python generate_trulens_sample.py
"""

import json
import random
from pathlib import Path
from collections import defaultdict

COMBINED = Path("/Users/satvik/Documents/ARR_March/combined_dataset.jsonl")
OUTPUT   = Path("/Users/satvik/Documents/ARR_March/trulens_sample_indices.json")
SAMPLE_PER_DATASET = 100
SEED = 42


def main():
    # Group indices by dataset_name
    groups = defaultdict(list)
    with open(COMBINED) as f:
        for line in f:
            row = json.loads(line.strip())
            ds = row.get("dataset_name", "unknown")
            idx = row.get("index")
            if idx is not None:
                groups[ds].append(idx)

    rng = random.Random(SEED)
    sampled = []

    print("Stratified sampling (100 per dataset, seed=42):\n")
    for ds in sorted(groups.keys()):
        pool = sorted(groups[ds])
        n = min(SAMPLE_PER_DATASET, len(pool))
        picked = sorted(rng.sample(pool, n))
        sampled.extend(picked)
        print(f"  {ds:20s}: {len(pool):>5} available → {n:>3} sampled")

    sampled.sort()
    print(f"\n  {'TOTAL':20s}: {len(sampled)} indices")

    with open(OUTPUT, "w") as f:
        json.dump(sampled, f)

    print(f"\nSaved to: {OUTPUT}")


if __name__ == "__main__":
    main()
