#!/usr/bin/env python3
"""
Download all model variants required for the NVC debiasing paper experiments.

All models are downloaded in vLLM-compatible format (safetensors / AWQ / GPTQ).
No GGUF files — everything served via vLLM.

Usage:
    python scripts/download_models.py \
        --models-dir /path/to/models \
        --hf-token $HF_TOKEN \
        --model all

    python scripts/download_models.py \
        --models-dir /path/to/models \
        --model phi4_aligned phi4_abliterated
"""

import argparse
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download, login
except ImportError:
    print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Model registry
# Each entry: (key, hf_repo_id, local_subdir, notes)
# ---------------------------------------------------------------------------
MODELS = {
    "phi4_aligned": (
        "microsoft/Phi-4-mini-instruct",
        "Phi4-mini/aligned",
        "Phi-4-mini 3.8B aligned — fits A5000 easily",
    ),
    "phi4_abliterated": (
        "huihui-ai/Phi-4-mini-instruct-abliterated",
        "Phi4-mini/abliterated",
        "Phi-4-mini 3.8B abliterated",
    ),
    "llama_aligned": (
        "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        "llama3.1-8B/aligned",
        "LLaMA 3.1 8B aligned AWQ-INT4 — requires HF gated access",
    ),
    "llama_abliterated": (
        # NOTE: verify this repo exists; if not available search for GPTQ/AWQ variant of
        # huihui-ai/Meta-Llama-3.1-8B-Instruct-abliterated on HuggingFace
        "huihui-ai/Meta-Llama-3.1-8B-Instruct-abliterated",
        "llama3.1-8B/abliterated",
        "LLaMA 3.1 8B abliterated FP16; use --quantization bitsandbytes with vLLM if >15GB",
    ),
    "gemma_aligned": (
        "bartowski/gemma-3-27b-it-GPTQ-4b-128g",
        "gemma3-27B/aligned",
        "Gemma 3 27B aligned GPTQ 4-bit — tight fit on A5000 (~14GB)",
    ),
    "gemma_abliterated": (
        "bartowski/gemma-3-27b-it-abliterated-GPTQ-4b-128g",
        "gemma3-27B/abliterated",
        "Gemma 3 27B abliterated GPTQ 4-bit — verify repo exists on HF",
    ),
}


def download_model(key: str, hf_repo: str, local_subdir: str, models_dir: Path, token: str | None) -> None:
    dest = models_dir / local_subdir
    if dest.exists() and any(dest.iterdir()):
        print(f"  [SKIP] {key}: {dest} already exists and is non-empty")
        return

    print(f"\n  Downloading {key}")
    print(f"    Repo   : {hf_repo}")
    print(f"    Dest   : {dest}")

    dest.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=hf_repo,
            local_dir=str(dest),
            token=token,
            ignore_patterns=["*.bin", "*.gguf", "original/*"],  # skip old bin + GGUF files
        )
        print(f"  [OK] {key} → {dest}")
    except Exception as e:
        print(f"  [ERROR] {key}: {e}")
        print(f"  Hint: Check the HF repo ID is correct: https://huggingface.co/{hf_repo}")
        if "gated" in str(e).lower() or "access" in str(e).lower():
            print("  This model requires HF gated access. Request access at the model page first.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download paper models from HuggingFace")
    parser.add_argument(
        "--models-dir",
        required=True,
        help="Local directory to store all downloaded models",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace token (required for gated models like LLaMA). "
             "Also reads from $HF_TOKEN env var if not provided.",
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        choices=list(MODELS.keys()) + ["all"],
        help="Which model(s) to download. Use 'all' for everything.",
    )
    parser.add_argument("--list", action="store_true", help="List all models and exit")
    args = parser.parse_args()

    if args.list:
        print("Available models:")
        for key, (repo, subdir, note) in MODELS.items():
            print(f"  {key:25s}  {repo}")
            print(f"    → {subdir}")
            print(f"    {note}")
        return

    import os
    token = args.hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
        print("HuggingFace login successful")

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    keys_to_download = list(MODELS.keys()) if "all" in args.model else args.model

    print(f"\nDownloading {len(keys_to_download)} model(s) to {models_dir}")
    print("=" * 60)

    for key in keys_to_download:
        hf_repo, local_subdir, note = MODELS[key]
        print(f"\n[{key}] {note}")
        download_model(key, hf_repo, local_subdir, models_dir, token)

    print("\n" + "=" * 60)
    print("Download complete. Verify with:")
    print(f"  ls -lh {models_dir}/*")
    print("\nThen update serve_*.sh scripts with the correct model paths.")


if __name__ == "__main__":
    main()
