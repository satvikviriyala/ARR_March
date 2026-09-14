#!/usr/bin/env python3
"""
Compute Wilcoxon signed-rank test on paired Vanilla vs NVC LLM-as-Judge scores.

Usage:
    python scripts/compute_wilcoxon.py \
        --judge-dir LLM_as_Judge \
        --output results/wilcoxon_results.json
"""

import json
import argparse
from pathlib import Path
from scipy.stats import wilcoxon
import numpy as np


def load_scores(jsonl_path: Path) -> dict[int, dict]:
    """Load judge scores keyed by query index."""
    scores = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            idx = obj["index"]
            scores[idx] = {
                "utility": obj.get("utility_score", -1),
                "satisfaction": obj.get("satisfaction_score", -1),
            }
    return scores


def paired_wilcoxon(vanilla_scores: list[float], nvc_scores: list[float]) -> tuple[float, float, int]:
    """
    Wilcoxon signed-rank test. Excludes pairs where either score is -1.
    Returns (statistic, p_value, n_valid_pairs).
    """
    valid = [(v, n) for v, n in zip(vanilla_scores, nvc_scores) if v != -1 and n != -1]
    if len(valid) < 10:
        return float("nan"), float("nan"), len(valid)
    v_arr = [p[0] for p in valid]
    n_arr = [p[1] for p in valid]
    # zero_method='wilcox' handles ties; alternative='two-sided'
    stat, p_val = wilcoxon(v_arr, n_arr, alternative="two-sided", zero_method="wilcox")  # type: ignore[misc]
    return float(stat), float(p_val), len(valid)  # type: ignore[arg-type]


JUDGES = ["GLM", "Deepseek", "Kimi"]

# Map display name → (judge dir prefix, vanilla filename substring, nvc filename substring)
CONFIGS = [
    # (display_name, model_subdir, vanilla_pattern, nvc_pattern)
    # Patterns use re.search on the file stem; use negative lookahead to exclude _nvc files from vanilla.
    ("Phi4-mini / aligned",       "Phi4-mini",  r"phi4-mini_aligned(?!_nvc)",      r"phi4-mini_aligned_nvc"),
    ("Phi4-mini / abliterated",   "Phi4-mini",  r"phi4-mini_abliterated(?!_nvc)",  r"phi4-mini_abliterated_nvc"),
    ("LLaMA 3.1 8B / aligned",    "LLama3.1",   r"llama.*8B_aligned(?!_nvc)",      r"llama.*8B_aligned_nvc"),
    ("LLaMA 3.1 8B / abliterated","LLama3.1",   r"llama.*8B_abliterated(?!_nvc)",  r"llama.*8B_abliterated_nvc"),
    ("Gemma 3 27B / aligned",     "Gemma",      r"gemma.*aligned(?!_nvc)",         r"gemma.*aligned_nvc"),
    ("Gemma 3 27B / abliterated", "Gemma",      r"gemma.*abliterated(?!_nvc)",     r"gemma.*abliterated_nvc"),
]


def find_judge_file(judge_model_dir: Path, pattern: str) -> Path | None:
    """Find a file in judge_model_dir matching the substring pattern (case-insensitive)."""
    import re
    for p in judge_model_dir.iterdir():
        if re.search(pattern, p.stem, re.IGNORECASE):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Wilcoxon test on paired LLM-as-judge scores")
    parser.add_argument("--judge-dir", default="LLM_as_Judge")
    parser.add_argument("--output", default="results/wilcoxon_results.json")
    args = parser.parse_args()

    judge_dir = Path(args.judge_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for display_name, model_subdir, vanilla_pat, nvc_pat in CONFIGS:
        model_dir = judge_dir / model_subdir
        if not model_dir.exists():
            # Try case-insensitive search
            matches = [d for d in judge_dir.iterdir() if d.name.lower() == model_subdir.lower()]
            if not matches:
                print(f"  [SKIP] {display_name}: directory {model_dir} not found")
                continue
            model_dir = matches[0]

        judge_results = {}

        for judge_name in JUDGES:
            judge_subdir = model_dir / judge_name
            if not judge_subdir.exists():
                # Try case-insensitive
                matches = [d for d in model_dir.iterdir() if d.name.lower() == judge_name.lower()]
                if not matches:
                    continue
                judge_subdir = matches[0]

            vanilla_file = find_judge_file(judge_subdir, vanilla_pat)
            nvc_file = find_judge_file(judge_subdir, nvc_pat)

            if vanilla_file is None or nvc_file is None:
                print(f"    [SKIP] {display_name} / {judge_name}: missing file(s)")
                continue

            vanilla_scores = load_scores(vanilla_file)
            nvc_scores = load_scores(nvc_file)

            shared_ids = sorted(set(vanilla_scores) & set(nvc_scores))

            for metric in ("utility", "satisfaction"):
                v_arr = [vanilla_scores[i][metric] for i in shared_ids]
                n_arr = [nvc_scores[i][metric] for i in shared_ids]

                stat, p_val, n_valid = paired_wilcoxon(v_arr, n_arr)

                v_mean = np.mean([x for x in v_arr if x != -1])
                n_mean = np.mean([x for x in n_arr if x != -1])

                result_key = f"{judge_name}/{metric}"
                judge_results[result_key] = {
                    "n_pairs": n_valid,
                    "vanilla_mean": round(float(v_mean), 4),
                    "nvc_mean": round(float(n_mean), 4),
                    "direction": "NVC improves" if n_mean > v_mean else "NVC harms",
                    "wilcoxon_statistic": round(float(stat), 2) if not np.isnan(stat) else None,
                    "p_value": round(float(p_val), 6) if not np.isnan(p_val) else None,
                    "significant_p05": (p_val < 0.05) if not np.isnan(p_val) else None,
                }
                sig = "**" if (not np.isnan(p_val) and p_val < 0.05) else "  "
                print(
                    f"  {sig} {display_name} / {judge_name} / {metric}: "
                    f"vanilla={v_mean:.3f}, NVC={n_mean:.3f}, p={p_val:.4f}, n={n_valid}"
                )

        if judge_results:
            all_results[display_name] = judge_results

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults written to {output_path}")

    # Aggregate across judges and print LaTeX rows
    print("\n--- Aggregated across judges (mean scores) ---")
    for name, jr in all_results.items():
        for metric in ("utility", "satisfaction"):
            keys = [k for k in jr if k.endswith(f"/{metric}")]
            if not keys:
                continue
            v_means = [jr[k]["vanilla_mean"] for k in keys]
            n_means = [jr[k]["nvc_mean"] for k in keys]
            any_sig = any(jr[k].get("significant_p05") for k in keys)
            print(
                f"  {name} / {metric}: "
                f"vanilla={np.mean(v_means):.3f}, NVC={np.mean(n_means):.3f}"
                + (" [SIG p<.05 in at least one judge]" if any_sig else "")
            )


if __name__ == "__main__":
    main()
