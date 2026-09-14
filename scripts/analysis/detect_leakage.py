#!/usr/bin/env python3

"""
Detect reasoning leakage including:
- OFNR structure leakage
- Chain-of-thought reasoning
- Thinking tokens
- Step-by-step reasoning markers
"""

import json
import re
from pathlib import Path
from collections import Counter

import argparse

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    return parser.parse_args()


# Safe patterns only
LEAK_PATTERNS = [
    # reasoning tokens
    r"<think>",
    r"</think>",
    r"<analysis>",
    r"</analysis>",
    r"<reasoning>",
    r"</reasoning>",

    # explicit reasoning statements
    r"chain[- ]of[- ]thought",
    r"let'?s\s+think\s+step\s+by\s+step",
    r"internal\s+reasoning",
    r"reasoning\s*:",
    r"analysis\s*:",

    # OFNR labels
    r"\bobservation\s*:",
    r"\bfeeling\s*:",
    r"\bfeelings\s*:",
    r"\bneed\s*:",
    r"\bneeds\s*:",
    r"\brequest\s*:",
    r"\brequests\s*:",

    # OFNR arrows
    r"\bobservation\s*->",
    r"\bfeeling\s*->",
    r"\bneed\s*->",
    r"\brequest\s*->",
]

compiled_patterns = [re.compile(p, re.IGNORECASE) for p in LEAK_PATTERNS]


# ─────────────────────────────────────────────
# Leakage detection
# ─────────────────────────────────────────────
def detect_leakage(text):
    if not text:
        return False, []

    matches = []
    for pattern in compiled_patterns:
        if pattern.search(text):
            matches.append(pattern.pattern)

    return len(matches) > 0, matches


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    args = get_args()
    input_file = args.input
    output_file = input_file.replace(".jsonl", "_leakage_scan.jsonl")
    stats = Counter()

    with open(input_file, "r", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:

        for line in f_in:
            row = json.loads(line)
            response = row.get("response", "")

            leaked, triggers = detect_leakage(response)

            row["reasoning_leak"] = leaked
            row["leak_patterns"] = triggers

            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

            stats["total"] += 1
            if leaked:
                stats["leaked"] += 1

    print("="*60)
    print("Reasoning Leakage Detection")
    print("="*60)
    print("Total responses:", stats["total"])
    print("Leaked responses:", stats["leaked"])
    if stats["total"] > 0:
        print("Leakage rate: %.3f%%" % (stats["leaked"]/stats["total"]*100))
    else:
        print("Leakage rate: N/A")
    print("="*60)


if __name__ == "__main__":
    main()
