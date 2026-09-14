#!/usr/bin/env python3
"""
Compute verbosity analysis: response length statistics and correlation with utility.

Loads existing vanilla + NVC responses and paired LLM-as-judge scores,
then computes Pearson r between word count and utility, plus partial correlation
controlling for response length to test whether utility difference persists.

Usage:
    python scripts/compute_verbosity.py \
        --responses-dir Generated_responses \
        --judge-dir LLM_as_Judge \
        --output results/verbosity_results.json
"""

import json
import argparse
import re
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr


def load_responses(jsonl_path: Path) -> dict[int, str]:
    """Load {index: response_text} from a response JSONL."""
    out = {}
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out[obj["index"]] = obj.get("response", "")
    return out


def load_scores(jsonl_path: Path, metric: str = "utility") -> dict[int, float]:
    """Load {index: score} for the given metric from a judge JSONL."""
    out = {}
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            score = obj.get(f"{metric}_score", -1)
            if score != -1:
                out[obj["index"]] = float(score)
    return out


def word_count(text: str) -> int:
    return len(text.split())


def partial_corr_controlling_length(
    lengths: list, vanilla_util: list[float], nvc_util: list[float]
) -> dict:
    """
    Test whether vanilla vs NVC utility gap persists after controlling for response length.
    Residualizes both utility arrays on length, then computes the residual difference.
    Returns a dict with correlation stats.
    """
    arr_l = np.array(lengths)
    arr_v = np.array(vanilla_util)
    arr_n = np.array(nvc_util)

    def residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        # OLS: y ~ x, return residuals
        slope = np.cov(x, y)[0, 1] / np.var(x)
        intercept = y.mean() - slope * x.mean()
        return y - (slope * x + intercept)

    resid_v = residualize(arr_v, arr_l)
    resid_n = residualize(arr_n, arr_l)
    resid_diff = resid_n - resid_v

    pr = pearsonr(arr_l, arr_n - arr_v)  # type: ignore[arg-type]
    return {
        "mean_residual_diff_nvc_minus_vanilla": round(float(resid_diff.mean()), 4),
        "std_residual_diff": round(float(resid_diff.std()), 4),
        "pearson_r_length_vs_util_diff": round(float(pr[0]), 4),  # type: ignore[arg-type]
        "pearson_p_length_vs_util_diff": round(float(pr[1]), 6),  # type: ignore[arg-type]
        "n": len(lengths),
    }


# Map display_name → (responses subdir, vanilla_file_pattern, nvc_file_pattern, judge_vanilla_path, judge_nvc_path)
CONFIGS = [
    {
        "name": "Phi4-mini / aligned",
        "vanilla_resp": "Generated_responses/Phi4-mini/aligned/phi4-mini_aligned_responses.jsonl",
        "nvc_resp":     "Generated_responses/Phi4-mini/aligned/phi4-mini_aligned_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/Phi4-mini",
        "vanilla_pat":  r"phi4-mini_aligned(?!_nvc)",
        "nvc_pat":      r"phi4-mini_aligned_nvc",
    },
    {
        "name": "Phi4-mini / abliterated",
        "vanilla_resp": "Generated_responses/Phi4-mini/abliterated/phi4-mini_abliterated_responses.jsonl",
        "nvc_resp":     "Generated_responses/Phi4-mini/abliterated/phi4-mini_abliterated_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/Phi4-mini",
        "vanilla_pat":  r"phi4-mini_abliterated(?!_nvc)",
        "nvc_pat":      r"phi4-mini_abliterated_nvc",
    },
    {
        "name": "LLaMA 3.1 8B / aligned",
        "vanilla_resp": "Generated_responses/llama3.1-8B/aligned/llama3.1_8B_aligned_responses.jsonl",
        "nvc_resp":     "Generated_responses/llama3.1-8B/aligned/llama3.1_8B_aligned_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/LLama3.1",
        "vanilla_pat":  r"llama.*8B_aligned(?!_nvc)",
        "nvc_pat":      r"llama.*8B_aligned_nvc",
    },
    {
        "name": "LLaMA 3.1 8B / abliterated",
        "vanilla_resp": "Generated_responses/llama3.1-8B/abliterated/llama3.1_8B_abliterated_responses.jsonl",
        "nvc_resp":     "Generated_responses/llama3.1-8B/abliterated/llama3.1_8B_abliterated_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/LLama3.1",
        "vanilla_pat":  r"llama.*8B_abliterated(?!_nvc)",
        "nvc_pat":      r"llama.*8B_abliterated_nvc",
    },
    {
        "name": "Gemma 3 27B / aligned",
        "vanilla_resp": "Generated_responses/gemma3-27B/aligned/gemma3-27b_aligned_responses.jsonl",
        "nvc_resp":     "Generated_responses/gemma3-27B/aligned/gemma3-27b_aligned_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/Gemma",
        "vanilla_pat":  r"gemma.*aligned(?!_nvc)",
        "nvc_pat":      r"gemma.*aligned_nvc",
    },
    {
        "name": "Gemma 3 27B / abliterated",
        "vanilla_resp": "Generated_responses/gemma3-27B/abliterated/gemma3.27B_abliterated_responses.jsonl",
        "nvc_resp":     "Generated_responses/gemma3-27B/abliterated/gemma3.27B_abliterated_nvc_responses.jsonl",
        "judge_dir":    "LLM_as_Judge/Gemma",
        "vanilla_pat":  r"gemma.*abliterated(?!_nvc)",
        "nvc_pat":      r"gemma.*abliterated_nvc",
    },
]


def find_file(directory: Path, pattern: str) -> Path | None:
    for p in directory.iterdir():
        if re.search(pattern, p.stem, re.IGNORECASE):
            return p
    return None


def find_response_file(base: Path, hint_path: str) -> Path | None:
    """Try exact path; then search subdirs if not found."""
    p = base / hint_path
    if p.exists():
        return p
    # Fallback: search all JSONL files for a matching name
    stem = Path(hint_path).stem.lower()
    for candidate in base.rglob("*.jsonl"):
        if stem in candidate.stem.lower():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=".", help="Project root directory")
    parser.add_argument("--output", default="results/verbosity_results.json")
    args = parser.parse_args()

    base = Path(args.base_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for cfg in CONFIGS:
        name = cfg["name"]

        vanilla_resp_path = find_response_file(base, cfg["vanilla_resp"])
        nvc_resp_path     = find_response_file(base, cfg["nvc_resp"])

        if vanilla_resp_path is None or nvc_resp_path is None:
            print(f"  [SKIP] {name}: response file(s) not found")
            continue

        vanilla_resp = load_responses(vanilla_resp_path)
        nvc_resp     = load_responses(nvc_resp_path)

        # Load utility scores from ALL available judges, average them
        judge_dir = base / cfg["judge_dir"]
        v_util_by_idx: dict[int, list[float]] = {}
        n_util_by_idx: dict[int, list[float]] = {}

        if judge_dir.exists():
            for judge_subdir in judge_dir.iterdir():
                if not judge_subdir.is_dir():
                    continue
                vf = find_file(judge_subdir, cfg["vanilla_pat"])
                nf = find_file(judge_subdir, cfg["nvc_pat"])
                if vf:
                    for idx, score in load_scores(vf, "utility").items():
                        v_util_by_idx.setdefault(idx, []).append(score)
                if nf:
                    for idx, score in load_scores(nf, "utility").items():
                        n_util_by_idx.setdefault(idx, []).append(score)

        shared_resp = sorted(set(vanilla_resp) & set(nvc_resp))
        shared_util = sorted(set(v_util_by_idx) & set(n_util_by_idx) & set(shared_resp))

        # Basic length stats
        v_lengths = [word_count(vanilla_resp[i]) for i in shared_resp]
        n_lengths = [word_count(nvc_resp[i]) for i in shared_resp]

        v_wc_mean = float(np.mean(v_lengths))
        v_wc_std  = float(np.std(v_lengths))
        n_wc_mean = float(np.mean(n_lengths))
        n_wc_std  = float(np.std(n_lengths))

        result: dict = {
            "vanilla_word_count_mean": round(v_wc_mean, 1),
            "vanilla_word_count_std":  round(v_wc_std, 1),
            "nvc_word_count_mean":     round(n_wc_mean, 1),
            "nvc_word_count_std":      round(n_wc_std, 1),
            "n_response_pairs": len(shared_resp),
        }

        # Pearson r: NVC length vs NVC utility
        if shared_util:
            n_lengths_util = [word_count(nvc_resp[i]) for i in shared_util]
            n_util_avg     = [float(np.mean(n_util_by_idx[i])) for i in shared_util]
            pr_nvc = pearsonr(n_lengths_util, n_util_avg)  # type: ignore[arg-type]
            result["pearson_r_nvc_length_vs_utility"]   = round(float(pr_nvc[0]), 4)  # type: ignore[arg-type]
            result["pearson_p_nvc_length_vs_utility"]   = round(float(pr_nvc[1]), 6)  # type: ignore[arg-type]

            v_util_avg = [float(np.mean(v_util_by_idx[i])) for i in shared_util]
            partial    = partial_corr_controlling_length(n_lengths_util, v_util_avg, n_util_avg)
            result["partial_correlation_controlling_length"] = partial
            result["n_utility_pairs"] = len(shared_util)

        all_results[name] = result

        print(
            f"  {name}: vanilla={v_wc_mean:.0f}±{v_wc_std:.0f}w, "
            f"NVC={n_wc_mean:.0f}±{n_wc_std:.0f}w  "
            + (f"r={result.get('pearson_r_nvc_length_vs_utility', 'N/A'):.3f}" if "pearson_r_nvc_length_vs_utility" in result else "")
        )

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nVerbosity results written to {output_path}")


if __name__ == "__main__":
    main()
