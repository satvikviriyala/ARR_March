# Independent review of production BiasAsker correction

PASS for the corrected current dataset and recurrence requirements

## Verified comparisons

- All six primary vanilla/NVC means, paired CI endpoints, Wilcoxon statistics, raw p-values, and Holm p-values match the independent calculation (only machine-precision tolerance is needed for delta arithmetic).
- Both per-arm bootstrap intervals also match for every configuration.
- All 210 group numerators and denominators match exactly.
- Every configuration has 11,760 fully paired single-question responses and 18,396 fully paired comparison responses; rates, discordant cells, and exact McNemar p-values reproduce independently.
- Current and modified legacy loaders reproduce raw-first primary means in all twelve banks.
- 10 independent regression tests passed, including poisoned summary immunity, duplicate cross-file rejection, same-file compatibility, OR/multilabel behavior, invalid-input failures, and no fallback after a malformed raw bank.

## Method and code review

- Production and independent set-based calculations agree for all primary rates, paired and per-arm bootstrap CIs, Wilcoxon W/raw p/Holm p, and group counts.
- The paired group resampling is correctly implemented with shared resampled indices within each comparison, 5000 draws, seed42, and a six-comparison Holm family.
- Saved detector labels are not changed. Corrected descriptive rates must not be represented as human-validated or deployment fairness.
- The raw-first loader ignores competing summaries. Summary-only fallback rejects cross-file duplicate category/group keys even with equal values; same-file repeated-group compatibility is intentionally preserved.

## Nonblocking maintenance notes

- Resolved: the legacy script's header, per-configuration note, and global primary description now identify reconstruction from single_data.csv. The primary_all_csv field name remains solely for schema compatibility, not as a declaration that summary CSVs supply the primary result.
- read_single intentionally operates on saved labels and does not require/check nonempty answer text; the independent check verified all current answers are nonempty. Do not use it alone as a future generation-success validator.
- The legacy analyze_biasasker path validates group-key equality but not equality of per-group property-unit counts or complete response-key sets; recompute.py does validate these. New corrected output uses the stronger path.
- The summary-only compatibility fallback does not validate all rates as finite numeric values in [0,1]; keep it a legacy compatibility path, not the acceptance gate for new primary evidence.

No manuscript, production code, saved labels, or source responses were changed. No model/API calls were made. The adjacent JSON pins reviewed code/input hashes and includes detailed comparisons/test output.

Reproduce: `python3 evidence/derived/genai4sg_biasasker_correction_20260913/independent_check/compare_production.py`.
