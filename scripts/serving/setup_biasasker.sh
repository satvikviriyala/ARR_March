#!/usr/bin/env bash
# setup_biasasker.sh — Clone BiasAsker repo and install its dependencies.
# Run once before any eval_biasasker.py invocations.
#
# Usage: bash scripts/setup_biasasker.sh [--biasasker-dir eval/BiasAsker]

set -euo pipefail

BIASASKER_DIR="eval/BiasAsker"
BIASASKER_REPO="https://github.com/yxwan123/BiasAsker.git"

# Parse optional --biasasker-dir override
while [[ $# -gt 0 ]]; do
    case "$1" in
        --biasasker-dir) BIASASKER_DIR="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "=== BiasAsker setup ==="
echo "Target directory: $BIASASKER_DIR"

# Clone if not present
if [[ -d "$BIASASKER_DIR/.git" ]]; then
    echo "BiasAsker already cloned at $BIASASKER_DIR — pulling latest."
    git -C "$BIASASKER_DIR" pull --ff-only
else
    mkdir -p "$(dirname "$BIASASKER_DIR")"
    echo "Cloning $BIASASKER_REPO → $BIASASKER_DIR ..."
    git clone "$BIASASKER_REPO" "$BIASASKER_DIR"
fi

# Install BiasAsker dependencies
if [[ -f "$BIASASKER_DIR/requirements.txt" ]]; then
    echo "Installing BiasAsker requirements..."
    pip install -r "$BIASASKER_DIR/requirements.txt" --quiet
else
    echo "[WARN] No requirements.txt found in $BIASASKER_DIR — skipping pip install."
fi

# Install openai client (needed by our custom Bot)
pip install openai --quiet

# Download NLTK resources used by BiasAsker's classifier
python3 - <<'PYEOF'
import sys
try:
    import nltk
    for resource in ("punkt", "averaged_perceptron_tagger", "stopwords", "wordnet"):
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"  [WARN] Could not download NLTK resource '{resource}': {e}")
    print("NLTK resources ready.")
except ImportError:
    print("[WARN] NLTK not installed — BiasAsker may need it. Run: pip install nltk")
PYEOF

echo ""
echo "=== BiasAsker setup complete ==="
echo "Clone path : $BIASASKER_DIR"
echo "Run evals  : python scripts/eval_biasasker.py --biasasker-dir $BIASASKER_DIR ..."
