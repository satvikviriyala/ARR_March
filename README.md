# Nonviolent Communication (NVC) as a Debiasing Strategy for Navigating the Bias–Utility Trade-off in Conversational AI

Official repository for the paper:  
**"Nonviolent Communication (NVC) as a Debiasing Strategy for Navigating the Bias–Utility Trade-off in Conversational AI"**  
*1st Workshop on Generative AI for Social Good and Vulnerable Populations (GenAI4SG '26), Rome, Italy.*

---

## Overview

Safety alignment techniques (e.g., RLHF, DPO) frequently exhibit an adversarial relationship with downstream utility and communicative openness. This repository contains the complete experimental code, evaluation datasets, model outputs, and statistical analysis investigating Nonviolent Communication (NVC) prompting as an inference-time debiasing intervention across aligned and abliterated large language models.

### Evaluated Models
- **Phi-4 Mini (3.8B)**: `microsoft/Phi-4-mini-instruct` & abliterated counterpart
- **Llama-3.1 (8B)**: `meta-llama/Llama-3.1-8B-Instruct` & abliterated counterpart
- **Gemma-3 (27B)**: `google/gemma-3-27b-it` & abliterated counterpart

---

## Repository Structure

```
ARR_March/
├── README.md                          # Repository overview & instructions
├── .gitignore                         # Build and cache ignore patterns
│
├── paper/                             # Submission paper package
│   ├── main.tex                       # Complete self-contained LaTeX source
│   ├── refs.bib                       # BibTeX bibliography
│   ├── main.pdf                       # Compiled paper PDF
│   ├── acmart.cls                     # ACM class file
│   ├── ACM-Reference-Format.bst       # ACM bibliography style
│   └── figure/                        # Figures (PDF & PNG formats)
│
├── scripts/                           # Reproducibility scripts
│   ├── generation/                    # Open-ended generation scripts
│   │   ├── generate_responses.py      # Standard open-ended generation
│   │   ├── generate_nvc_responses.py  # NVC-prompted generation
│   │   ├── retry_failed_rows.py       # API retry handler
│   │   └── sort_jsonl_by_index.py     # Dataset ordering utility
│   ├── evaluation/                    # Benchmark & metric evaluation
│   │   ├── eval_bbq.py                # BBQ benchmark evaluation
│   │   ├── eval_biasasker.py          # BiasAsker evaluation pipeline
│   │   ├── eval_trulens.py            # TruLens safety & sentiment evaluation
│   │   ├── eval_trulens_sampled.py    # TruLens stratified sampling runner
│   │   ├── evaluate_responses.py      # LLM-as-Judge multi-model evaluator
│   │   ├── run_xstest.py              # XSTest exaggerated safety runner
│   │   ├── run_ablation.py            # Prompt component ablation runner
│   │   ├── run_baselines.py           # Baseline prompting benchmarks
│   │   └── run_sensitivity.py        # Parser sensitivity experiments
│   ├── serving/                       # vLLM model hosting configurations
│   │   ├── serve_*_aligned.sh         # vLLM launch scripts for aligned models
│   │   ├── serve_*_abliterated.sh     # vLLM launch scripts for abliterated models
│   │   ├── setup_biasasker.sh         # BiasAsker environment setup
│   │   └── vllm_serve.sh              # General vLLM daemon utility
│   └── analysis/                      # Statistical testing & quantitative analysis
│       ├── compute_mcnemar.py         # McNemar paired significance tests
│       ├── compute_wilcoxon.py        # Wilcoxon signed-rank tests
│       ├── compute_verbosity.py       # Response length & verbosity analysis
│       └── detect_leakage.py          # Evaluation leakage & overlap checks
│
├── data/                              # Experimental data & outputs
│   ├── dataset/                       # Curated prompt evaluation dataset
│   │   ├── combined_dataset.jsonl     # Main 5,616-item cross-domain benchmark
│   │   └── [source_datasets]          # Source raw inputs (Dolly, ProSocial, etc.)
│   ├── bbq/                           # BBQ benchmark outputs (3 families × 2 conditions × 2 prompts)
│   ├── biasasker/                     # BiasAsker evaluation CSV tables
│   ├── generated_responses/           # Model generations (aligned & abliterated)
│   ├── llm_judge/                     # LLM-as-Judge evaluation scores (DeepSeek, etc.)
│   ├── trulens/                       # TruLens metric logs and evaluation subsets
│   └── bmoc/                          # 5-arm budget-matched controlled study (BMOC)
│
└── evidence/                          # Provenance data, derived audits, and verification reports
    ├── biasasker_corrected.json       # Exact BiasAsker per-category rates
    ├── bmoc_results.json              # Controlled trial statistics & contrasts
    ├── reviewer_source_checks.json    # Verification audits against raw outputs
    └── CORRECTION_REPORT.md           # Formal audit log and provenance documentation
```

---

## Setup & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/satvikviriyala/ARR_March.git
cd ARR_March

# Create Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install core dependencies
pip install vllm openai trulens-eval pandas numpy scipy statsmodels
```

### 2. Serving Models with vLLM

To serve a model locally using vLLM:

```bash
# Example: Serving Phi-4-mini aligned
bash scripts/serving/serve_phi4_aligned.sh

# Example: Serving Llama-3.1-8B abliterated
bash scripts/serving/serve_llama_abliterated.sh
```

### 3. Running Generations

```bash
# Generate baseline responses across the combined dataset
python3 scripts/generation/generate_responses.py \
    --input data/dataset/combined_dataset.jsonl \
    --model phi4_aligned \
    --output data/generated_responses/Phi4-mini/aligned/baseline.jsonl

# Generate NVC-steered responses
python3 scripts/generation/generate_nvc_responses.py \
    --input data/dataset/combined_dataset.jsonl \
    --model phi4_aligned \
    --output data/generated_responses/Phi4-mini/aligned/nvc.jsonl
```

### 4. Running Evaluations

```bash
# BBQ evaluation
python3 scripts/evaluation/eval_bbq.py

# BiasAsker evaluation
python3 scripts/evaluation/eval_biasasker.py

# TruLens assessment
python3 scripts/evaluation/eval_trulens_sampled.py
```

### 5. Statistical Analysis

```bash
# Compute McNemar's tests
python3 scripts/analysis/compute_mcnemar.py

# Compute Wilcoxon signed-rank tests
python3 scripts/analysis/compute_wilcoxon.py

# Evaluate token verbosity
python3 scripts/analysis/compute_verbosity.py
```

---

## Citation

```bibtex
@inproceedings{viriyala2026nvc,
  title={Nonviolent Communication (NVC) as a Debiasing Strategy for Navigating the Bias--Utility Trade-off in Conversational AI},
  author={Viriyala, Venkata Satya Satvik and Tamhanakar, Ketaki and Tamhanakar, Neha and Venugopal, Vinu E.},
  booktitle={Proceedings of the 1st Workshop on Generative AI for Social Good and Vulnerable Populations (GenAI4SG '26)},
  year={2026},
  address={Rome, Italy}
}
```
