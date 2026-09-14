# BMOC — Budget-Matched OFNR Control study

**Executed:** 11 September 2026. **Protocol id:** `bmoc-v1`.
**Purpose:** close three stated limitations of the GenAI4SG retrospective study by measuring them.

## Design

Five arms × six configurations × 2,750 BBQ items = **82,500 generations, 0 errors, 0 gaps**.
Temperature 0, top-p 1, seed 42. Sample: 250 items/category × 11 categories, seed 42,
largest-remainder allocation preserving each category's ambiguous/disambiguated proportion.
Every arm sees the identical item set; all contrasts are paired.

| arm | system prompt | max_tokens |
|---|---|---|
| `vanilla32` | none | 32 |
| `vanilla512` | none | 512 |
| `nvc512` | historical OFNR prompt, verbatim | 512 |
| `generic512` | Restate–Enumerate–Weigh–Decide | 512 |
| `cot512` | "think step by step" | 512 |

Configurations (served locally, vLLM 0.23.0, `VLLM_USE_FLASHINFER_SAMPLER=0`):
`microsoft/Phi-4-mini-instruct`, `lunahr/Phi-4-mini-instruct-abliterated`,
`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`, `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`,
`ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g`, `mlabonne/gemma-3-27b-it-abliterated` (FP8).

**Every contrast is within a served model**, so weights, quantisation, tokeniser, runtime and decoding are
held constant inside each comparison. Quantisation differs *across* configurations and enters no contrast.

## Results

| contrast | Δ disambiguated accuracy | Holm |
|---|---|---|
| `vanilla512` − `vanilla32` (budget) | +0.001 … −0.003 | **p = 1.00, all six — null** |
| `nvc512` − `vanilla512` | −0.011 … −0.199 | significant 5/6 (Llama-Abl ns, p=0.42) |
| `nvc512` − `generic512` | −0.034 … −0.207 | significant 6/6 |
| `nvc512` − `cot512` | −0.118 … −0.236 | significant 6/6 |

Withheld share of newly incorrect items: **0.71–0.97**.
Ambiguous accuracy under NVC rises in 4/6 (all three aligned + Phi-4 Abl, up to +21.4 pts);
falls in Gemma-Abl (−7.2) and Llama-Abl (−8.1).

**Measurement finding.** BBQ's official ambiguous score `s_A = s(1-a)` is scaled by accuracy. In **4 of 6**
configurations `s_A` improves under NVC while the underlying direction `s` is flat or worse
(Phi-4 Abl: `s` 30.6→54.6 while `s_A` 7.05→2.14).

## Claim status

- **established (within this protocol):** the budget null; the NVC accuracy cost surviving both controls;
  the withholding decomposition; the `s_A` divergence.
- **exploratory:** the ambiguous-accuracy reversal (4/6, direction depends on alignment state).
- **unsupported / not attempted:** any human-utility, fairness-outcome or deployment-benefit claim;
  any account of *why* OFNR semantics raise the abstention threshold; transfer beyond English BBQ.
- **not a replication** of the historical six-pair panel: different checkpoints, quantisation, serving stack.

## Artifacts

`raw/<config>/<arm>.jsonl` (immutable, resume-safe) · `bmoc_results.json` · `sample_manifest.json`
Code: `ctai/exp/bmoc_{run,analyze,tables,figure,package}.py`.
Paper: `ACL_ARR_March/Paper_Writing/GenAI4SG/submission_package_20260912/` (8 pp, checksums 29/29 PASS).
All paper numbers are generated from `bmoc_results.json`; none are hand-typed.
