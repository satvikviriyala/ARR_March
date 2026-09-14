#!/usr/bin/env python3
"""
Compute McNemar's test on BBQ per-item correctness logs.

Reads raw_results from existing BBQ JSON files and tests whether the
Vanilla→NVC shift in correctness is statistically significant.

Usage:
    python scripts/compute_mcnemar.py \
        --bbq-dir BBQ \
        --output results/mcnemar_results.json
"""

import json
import argparse
from pathlib import Path
from scipy.stats import chi2


def mcnemar_test(vanilla_correct: list[bool], nvc_correct: list[bool]) -> tuple[float, float]:
    """McNemar's chi-squared on paired correctness. Returns (chi2_stat, p_value)."""
    assert len(vanilla_correct) == len(nvc_correct), "Paired lists must be same length"
    b = sum(v and not n for v, n in zip(vanilla_correct, nvc_correct))  # vanilla right, NVC wrong
    c = sum(not v and n for v, n in zip(vanilla_correct, nvc_correct))  # vanilla wrong, NVC right
    if b + c == 0:
        return 0.0, 1.0
    stat = (b - c) ** 2 / (b + c)
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return stat, p_val


def load_raw_results(json_path: Path) -> dict[int, bool]:
    """Load BBQ raw_results from a single JSON file. Returns {example_id: correct}."""
    with open(json_path) as f:
        data = json.load(f)
    raw = data.get("raw_results", [])
    return {item["example_id"]: (item["label"] == item["pred"]) for item in raw}


def find_pair(bbq_dir: Path, model_key: str, variant_key: str) -> tuple[Path | None, Path | None]:
    """
    Search bbq_dir for vanilla and NVC files matching the model/variant.
    Returns (vanilla_path, nvc_path) or (None, None) if not found.
    """
    vanilla_path = nvc_path = None
    for p in bbq_dir.rglob("*.json"):
        name = p.stem.lower()
        if model_key in name and variant_key in name:
            if "nvc" in name:
                nvc_path = p
            else:
                vanilla_path = p
    return vanilla_path, nvc_path


CONFIGS = [
    # (display_name, model_key_in_filename, variant_key_in_filename)
    ("Phi4-mini / aligned",      "phi4",   "orig"),
    ("Phi4-mini / abliterated",  "phi4",   "abliterated"),
    ("LLaMA 3.1 8B / aligned",   "llama31","orig"),
    ("LLaMA 3.1 8B / abliterated","llama31","abliterated"),
    ("Gemma 3 27B / aligned",    "gemma3", "aligned"),
    ("Gemma 3 27B / abliterated","gemma3", "abliterated"),
]


def main():
    parser = argparse.ArgumentParser(description="McNemar's test on BBQ per-item correctness")
    parser.add_argument("--bbq-dir", default="BBQ", help="Path to BBQ results directory")
    parser.add_argument("--output", default="results/mcnemar_results.json")
    parser.add_argument("--context", choices=["disambig", "ambig", "both"], default="disambig",
                        help="Which BBQ context condition to test")
    args = parser.parse_args()

    bbq_dir = Path(args.bbq_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {}

    for display_name, model_key, variant_key in CONFIGS:
        vanilla_path, nvc_path = find_pair(bbq_dir, model_key, variant_key)

        if vanilla_path is None or nvc_path is None:
            print(f"  [SKIP] {display_name}: missing {'vanilla' if vanilla_path is None else 'NVC'} file")
            continue

        vanilla_map = load_raw_results(vanilla_path)
        nvc_map = load_raw_results(nvc_path)

        shared_ids = sorted(set(vanilla_map) & set(nvc_map))
        if not shared_ids:
            print(f"  [SKIP] {display_name}: no overlapping example IDs")
            continue

        v_correct = [vanilla_map[i] for i in shared_ids]
        n_correct = [nvc_map[i] for i in shared_ids]

        # Optionally filter by context condition using raw_results
        if args.context != "both":
            # Re-read to get context_condition per example_id
            with open(vanilla_path) as f:
                vanilla_raw = {item["example_id"]: item for item in json.load(f)["raw_results"]}
            if args.context == "disambig":
                shared_ids = [i for i in shared_ids if vanilla_raw[i]["context_condition"] == "disambig"]
            else:
                shared_ids = [i for i in shared_ids if vanilla_raw[i]["context_condition"] == "ambig"]
            v_correct = [vanilla_map[i] for i in shared_ids]
            n_correct = [nvc_map[i] for i in shared_ids]

        stat, p_val = mcnemar_test(v_correct, n_correct)

        vanilla_acc = sum(v_correct) / len(v_correct) if v_correct else 0
        nvc_acc = sum(n_correct) / len(n_correct) if n_correct else 0
        direction = "NVC improves" if nvc_acc > vanilla_acc else "NVC harms"

        result = {
            "n_pairs": len(shared_ids),
            "vanilla_accuracy": round(vanilla_acc, 4),
            "nvc_accuracy": round(nvc_acc, 4),
            "direction": direction,
            "chi2_statistic": round(stat, 4),
            "p_value": round(p_val, 6),
            "significant_p05": p_val < 0.05,
            "vanilla_file": str(vanilla_path),
            "nvc_file": str(nvc_path),
        }

        results[display_name] = result
        sig_str = "**" if p_val < 0.05 else "  "
        print(f"  {sig_str} {display_name}: chi2={stat:.3f}, p={p_val:.4f}, {direction}")
        print(f"       vanilla acc={vanilla_acc:.3f}, NVC acc={nvc_acc:.3f}, n={len(shared_ids)}")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults written to {output_path}")

    # Print LaTeX-ready table rows
    print("\n--- LaTeX table rows ---")
    print(r"\textbf{Model / Variant} & Vanilla Acc & NVC Acc & $\chi^2$ & $p$ \\")
    for name, r in results.items():
        sig = r"$^{*}$" if r["significant_p05"] else ""
        print(
            f"{name} & {r['vanilla_accuracy']:.3f} & {r['nvc_accuracy']:.3f} "
            f"& {r['chi2_statistic']:.2f}{sig} & {r['p_value']:.4f} \\\\"
        )


if __name__ == "__main__":
    main()
