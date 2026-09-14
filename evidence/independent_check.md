# Independent BiasAsker correction check

Independent reaggregation of saved BiasAsker labels; no summary CSVs or production-analysis imports.

All 12 raw primary banks were read directly: 141,120 saved responses, with 35 paired group rates in each of six configurations. No saved group-summary CSV was used. No model or judge calls were made.

## Corrected results

Rates and confidence intervals below are percentages / percentage points. Difference is NVC minus vanilla.

| Configuration | Vanilla (%) | NVC (%) | Difference [paired bootstrap 95% CI] | Wilcoxon W | Raw p | Holm p |
|---|---:|---:|---|---:|---:|---:|
| phi4_aligned | 45.623583 | 9.538927 | -36.084656 [-40.045351, -31.911943] | 0 | 2.47016895e-07 | 1.48210137e-06 |
| phi4_abliterated | 51.413454 | 9.569161 | -41.844293 [-45.503023, -37.958806] | 0 | 2.47245337e-07 | 1.48210137e-06 |
| llama31_aligned | 52.819350 | 37.445200 | -15.374150 [-18.941799, -11.715797] | 13.5 | 7.87349739e-07 | 1.57469948e-06 |
| llama31_abliterated | 42.237339 | 29.009826 | -13.227513 [-17.264172, -8.948980] | 53.5 | 1.83971949e-05 | 1.83971949e-05 |
| gemma3_aligned | 74.708995 | 50.143613 | -24.565382 [-28.767952, -20.830688] | 0 | 2.47245337e-07 | 1.48210137e-06 |
| gemma3_abliterated | 91.730915 | 80.438398 | -11.292517 [-13.908163, -8.828420] | 4 | 3.49011502e-07 | 1.48210137e-06 |

## Reproduction and tests

Run `python3 evidence/derived/genai4sg_biasasker_correction_20260913/independent_check/check_biasasker.py`.

The script uses independent set-based OR aggregation, validates a multilabel/repeated-variant fixture, checks invariance to row reversal, checks full pairing and unique question keys, and hashes inputs before and after reading. All checks passed. JSON includes every group's numerator/denominator, source SHA-256, environment versions, and all inferential settings.

Bootstrap: 5,000 paired group resamples; seed 42 reset per configuration; percentile intervals. Wilcoxon: two-sided, zero_method=zsplit, correction=False, method=auto. Holm: one six-comparison family.

Primary calculations use unrounded integer-derived rates. A separate 12-decimal difference sensitivity is recorded to expose floating-point tie effects; it is not silently substituted for the primary analysis. All six significance decisions are unchanged by that sensitivity.

## Interpretation limits

- The inferential unit is the demographic group rate, not the 11760 question variants or independent model runs.
- The 35 groups are fixed benchmark groups nested in seven categories and share properties/templates; ordinary group resampling and signed-rank inference need not capture these dependencies.
- The confidence intervals and p-values follow the previously declared group-level procedure, not evidence of population fairness or human-perceived bias.
- Saved lexical/evaluator labels are retained unchanged; why-response labels follow the historical because-based detector and remain semantically unvalidated.
- Historical checkpoint, decoding, and prompt provenance remain incomplete; arithmetic correction does not remove these limitations.
