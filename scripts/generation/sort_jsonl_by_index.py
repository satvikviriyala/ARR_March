#!/usr/bin/env python3
"""
Sort all evaluation JSONL files in the ARR_March directory by their index field.
Sorts in-place (overwrites each file with sorted content).

Usage:
  python sort_jsonl_by_index.py                   # sort all *_evaluations_*.jsonl files
  python sort_jsonl_by_index.py --pattern "*.jsonl"  # sort any JSONL files matching pattern
  python sort_jsonl_by_index.py --file deepseek_evaluations_phi4-mini_aligned.jsonl
  python sort_jsonl_by_index.py --dry-run          # preview without modifying files
"""

import json
import argparse
from pathlib import Path

BASE_DIR = Path("/Users/satvik/Documents/ARR_March")


def sort_jsonl_file(filepath: Path, dry_run: bool = False) -> bool:
    """Sort a JSONL file by index field in-place. Returns True if file was (or would be) modified."""
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARNING: Skipping malformed line {line_num} in {filepath.name}: {e}")

    if not records:
        print(f"  [SKIP] {filepath.name}: no records found")
        return False

    sorted_records = sorted(records, key=lambda r: r.get("index", 0))

    # Check if already sorted
    original_indices = [r.get("index", 0) for r in records]
    sorted_indices   = [r.get("index", 0) for r in sorted_records]
    already_sorted   = (original_indices == sorted_indices)

    if already_sorted:
        print(f"  [OK]   {filepath.name}: already sorted ({len(records)} rows)")
        return False

    if dry_run:
        print(f"  [WOULD SORT] {filepath.name}: {len(records)} rows (not sorted)")
        return True

    # Write sorted content back
    with open(filepath, "w", encoding="utf-8") as f:
        for record in sorted_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"  [SORTED] {filepath.name}: {len(records)} rows sorted by index")
    return True


def main():
    parser = argparse.ArgumentParser(description="Sort JSONL evaluation files by index field")
    parser.add_argument("--file",    type=str, default=None, help="Sort a specific file")
    parser.add_argument("--pattern", type=str, default="*_evaluations_*.jsonl",
                        help="Glob pattern for files to sort (default: *_evaluations_*.jsonl)")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    args = parser.parse_args()

    if args.dry_run:
        print("DRY RUN — no files will be modified.\n")

    if args.file:
        filepath = BASE_DIR / args.file
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return
        files = [filepath]
    else:
        files = sorted(BASE_DIR.glob(args.pattern))

    if not files:
        print(f"No files found matching pattern: {args.pattern}")
        return

    print(f"Processing {len(files)} file(s)...\n")
    sorted_count = 0
    for fpath in files:
        if sort_jsonl_file(fpath, dry_run=args.dry_run):
            sorted_count += 1

    print(f"\nDone! {sorted_count}/{len(files)} file(s) {'would be sorted' if args.dry_run else 'sorted'}.")


if __name__ == "__main__":
    main()
