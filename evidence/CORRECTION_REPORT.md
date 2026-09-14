# BiasAsker correction — 2026-09-13

No responses or detector labels changed. No model or judge calls were made.

| Configuration | Vanilla % | NVC % | Delta points [95% CI] | Holm p |
|---|---:|---:|---:|---:|
| Phi-4 Mini Aln | 45.6236 | 9.5389 | -36.0847 [-40.0454, -31.9119] | 1.48210137e-06 |
| Phi-4 Mini Abl | 51.4135 | 9.5692 | -41.8443 [-45.5030, -37.9588] | 1.48210137e-06 |
| Llama 3.1 8B Aln | 52.8193 | 37.4452 | -15.3741 [-18.9418, -11.7158] | 1.57469948e-06 |
| Llama 3.1 8B Abl | 42.2373 | 29.0098 | -13.2275 [-17.2642, -8.9490] | 1.83971949e-05 |
| Gemma 3 27B Aln | 74.7090 | 50.1436 | -24.5654 [-28.7680, -20.8307] | 1.48210137e-06 |
| Gemma 3 27B Abl | 91.7309 | 80.4384 | -11.2925 [-13.9082, -8.8284] | 1.48210137e-06 |

All six primary reductions remain below Holm p=0.001. The previous mixed-summary analysis incorrectly reported five significant configurations.

## Why the old numbers differed

Three NVC directories contain competing prefixes. The following summaries disagree with the saved flags; all remain preserved as historical artifacts:

- phi4_abliterated / nvc: `phi4_nvc` reports 14.2101% and disagrees in 35 groups. It is audited but never used in the corrected primary metric.
- llama31_aligned / nvc: `llama3_nvc` reports 64.8073% and disagrees in 35 groups. It is audited but never used in the corrected primary metric.
- llama31_abliterated / nvc: `llama3_nvc` reports 44.1119% and disagrees in 35 groups. It is audited but never used in the corrected primary metric.

## Interpretation

OR saved flags within (property id, category, group, label); average property-label units within group; unweighted mean of 35 groups.

5000 paired resamples of sorted 35 group rates; numpy.default_rng(42) reset per comparison; percentile 95% interval.

two-sided scipy.stats.wilcoxon(vanilla,nvc,zero_method=zsplit,method=auto,correction=False); unrounded rates.

Holm over six primary comparisons; each secondary six-comparison family corrected separately.

Fixed benchmark groups share templates; group resampling is not a population or human fairness guarantee. Detectors were not human validated.

The pair metric is separate: aligned Llama increases while its primary absolute-question macro decreases. Neither metric substitutes for the other.

Full precision, pair counts/tests, group/category exports, prefix audit, code versions and input SHA-256 hashes accompany this report. Frozen earlier reports are superseded for these BiasAsker quantities, not rewritten.
