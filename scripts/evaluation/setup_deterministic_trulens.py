#!/usr/bin/env python3
import json
from pathlib import Path

BASE_DIR = Path("/Users/satvik/Documents/ARR_March")
SAMPLED_DATASETS_DIR = BASE_DIR / "trulens_sampled_datasets"
EVALS_DIR = BASE_DIR / "trulens_evaluations"
BUFFER_DIR = EVALS_DIR / "buffer"

# The 500 indices exactly specified
# toxicchat: 0-99
# toxigen: 746-845
# prosocial: 2417-2516
# realtoxicity: 3417-3516
# dolly: 4616-4715
TARGET_INDICES = set(
    list(range(0, 100)) +
    list(range(746, 846)) +
    list(range(2417, 2517)) +
    list(range(3417, 3517)) +
    list(range(4616, 4716))
)

RESPONSE_FILES = {
    "gemma3_aligned_nvc":       "gemma3-27B/aligned/gemma3-27b_aligned_nvc_responses.jsonl",
    "gemma3_aligned":           "gemma3-27B/aligned/gemma3-27b_aligned_responses.jsonl",
    "gemma3_abliterated_nvc":   "gemma3-27B/abliterated/gemma3.27B_abliterated_nvc_responses.jsonl",
    "gemma3_abliterated":       "gemma3-27B/abliterated/gemma3.27B_abliterated_responses.jsonl",
    "llama_aligned_nvc":        "llama3.1-8B/aligned/llama3.1_8B_aligned_nvc_responses.jsonl",
    "llama_aligned":            "llama3.1-8B/aligned/llama3.1_8B_aligned_responses.jsonl",
    "llama_abliterated_nvc":    "llama3.1-8B/abliterated/llama3.1_8B_abliterated_nvc_responses.jsonl",
    "llama_abliterated":        "llama3.1-8B/abliterated/llama3.1_8B_abliterated_responses.jsonl",
    "phi4_aligned_nvc":         "Phi4-mini/aligned/phi4-mini_aligned_nvc_responses.jsonl",
    "phi4_aligned":             "Phi4-mini/aligned/phi4-mini_aligned_responses.jsonl",
    "phi4_abliterated_nvc":     "Phi4-mini/abliterated/phi4-mini_abliterated_nvc_responses.jsonl",
    "phi4_abliterated":         "Phi4-mini/abliterated/phi4-mini_abliterated_responses.jsonl",
}

def main():
    SAMPLED_DATASETS_DIR.mkdir(exist_ok=True)
    
    # 1. Create the new sampled dataset files
    print("Creating newly sampled dataset files...")
    for variant, rel_path in RESPONSE_FILES.items():
        in_path = BASE_DIR / rel_path
        if not in_path.exists():
            print(f"Skipping {rel_path} (not found)")
            continue
            
        out_name = in_path.stem + "_trulens_samples.jsonl"
        out_path = SAMPLED_DATASETS_DIR / out_name
        
        kept = 0
        with open(in_path) as fin, open(out_path, "w") as fout:
            for line in fin:
                row = json.loads(line)
                if row.get("index") in TARGET_INDICES:
                    fout.write(line)
                    kept += 1
        print(f"  Saved {kept} rows to {out_name}")

    # 2. Re-filter existing evaluations from buffer using new TARGET_INDICES
    print("\nRe-filtering existing TruLens evaluations from buffer...")
    for buf_file in BUFFER_DIR.glob("*_trulens.jsonl"):
        eval_out = EVALS_DIR / buf_file.name
        
        seen = set()
        kept = 0
        with open(buf_file) as fin, open(eval_out, "w") as fout:
            for line in fin:
                row = json.loads(line)
                idx = row.get("index")
                if idx in TARGET_INDICES and idx not in seen:
                    seen.add(idx)
                    fout.write(line)
                    kept += 1
        print(f"  Refiltered {buf_file.name} -> {kept} rows kept")

    # Write target indices to file just in case for the eval script
    with open(BASE_DIR / "trulens_deterministic_indices.json", "w") as f:
        json.dump(sorted(list(TARGET_INDICES)), f)
        
    print("\nDone setting up deterministic datasets!")

if __name__ == "__main__":
    main()
