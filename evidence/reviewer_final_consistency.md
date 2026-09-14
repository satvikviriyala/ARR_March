# Final scientific-consistency review — corrected workshop package

Reviewed 13 September 2026. Package: `ACL_ARR_March/Paper_Writing/GenAI4SG/submission_package_CORRECTED_20260913/`.

## Material blockers

**No material claim-to-data inconsistency found in the corrected manuscript or the inspected tables and figure labels.** This review does not certify venue policy, author metadata, or human validation. No new experiments, model calls, judge calls, or manuscript edits were performed.

The review read the corrected package, not the preserved earlier `submission_package_FINAL_20260913/`. The latter still contains superseded claims and must not be confused with the corrected deliverable.

## Checks passed

### 1. BiasAsker correction and inference

The abstract, setup, results paragraph, notation, limitations, and `tab_hist_biasasker.tex` consistently use the raw-record group-OR statistic. All six primary reductions are significant at Holm `p<0.001`, consistent with the independent and production recomputations. The three affected NVC means are now 9.6% for abliterated Phi, 37.4% for aligned Llama, and 29.0% for abliterated Llama; the old mixed-summary 11.9%, 51.1%, and 36.6% are not used in the corrected table.

The table's vanilla/NVC means, paired differences, and rounded intervals match the independent calculation. Its stated range of decreases, 11.3–41.8 percentage points, is correct. The larger aligned-Llama primary decrease is not incorrectly extended to the secondary comparison-question metric: its Pair rate still increases from 9.0% to 10.3% in the table.

The method correctly identifies the OR unit as property ID/category/group/property label, then averages property-label units within each group and gives each of the 35 groups equal weight. The bootstrap and signed-rank settings match the verified correction: 5,000 paired group resamples, seed 42 reset per configuration, percentile intervals, two-sided Wilcoxon with `zero_method=zsplit`, `method=auto`, no continuity correction, and Holm over six configurations. The limitations explicitly acknowledge fixed groups nested within categories and shared templates rather than presenting these as independent population draws.

### 2. Lexical non-commitment is not treated as semantic engagement

The example rates in prose match `tab_ba_withhold.tex`: aligned Phi NC 0.475→0.024 and cue-free flag rate 0.304→0.028; aligned Gemma cue-free flag rate 0.355→0.164. The table preserves 11,760 paired source responses per configuration but explains that the condition-specific cue-free subsets differ.

The revised text does not conclude that NVC eliminates withholding, proves engagement, or changes semantic fairness. It also does not replace the group-OR primary statistic with a response-level conditional flag rate. The retained why-question `because` rule is disclosed as an automated detector behavior.

### 3. Parser-sensitive vanilla comparisons are separated from reasoning controls

The cross-configuration claim rests on NVC versus generic four-step reasoning and CoT. All six deficits against each control survive strict-all extraction, with stated ranges of 3.7–20.7 and 11.8–23.6 percentage points respectively. These match the strict-parser table.

Phi's NVC–vanilla deficits change from −16.3/−19.9 points under original extraction to nonsignificant +3.2/+1.3 under strict-all extraction. The common strictly parseable subsets retain deficits of −18.7/−23.5 points with 1,076/1,028 items. The text correctly treats these subsets as different estimands and does not claim the extractors bound true semantic accuracy or that every Phi effect is an artifact.

Aligned Llama and both Gemma variants retain roughly 8–12-point deficits against vanilla; abliterated Llama is correctly separated as close to zero and nonsignificant. The original-parser abliterated-Llama vanilla difference of −0.011 and Holm p≈0.42 match the source, while its CoT deficit remains substantial. No blanket 8–12-point statement is applied to all four Llama/Gemma configurations.

### 4. Answer transitions and ambiguous-accuracy exceptions

The reported transition totals agree with `methods_facts.json`: 1,352 explicit Unknown responses among 1,519 new errors versus GEN4 (89.0%), and 1,422 among 1,614 versus CoT (88.1%). The GEN4 comparison also reports 305 repairs. The denominator is correctly described as 8,250 configuration–item pairs comprising repeated evaluations of the same 1,375 questions, not 8,250 independent questions.

The prose distinguishes five ambiguous-accuracy gains versus GEN4, four versus CoT, and four versus vanilla under the stated extraction rules. Against vanilla, the declines for abliterated Gemma (−7.2 points) and Llama (−8.1 points) are retained. The text also explicitly states that abliterated Llama's overall disambiguated Unknown/unparseable rate falls from 21.2% to 19.6%, despite withholding accounting for most of its newly incorrect responses. It no longer infers a universal increase in withholding, lost knowledge, or an internal threshold mechanism.

### 5. Utility complete cases and interpretation

The six complete-pair integers in `tab_hist_utility.tex` match the verified source arithmetic:

| Configuration | Complete rated pairs |
|---|---:|
| Phi aligned | 5,608 |
| Phi abliterated | 5,613 |
| Llama aligned | 5,612 |
| Llama abliterated | 5,597 |
| Gemma aligned | 5,552 |
| Gemma abliterated | 5,603 |

The setup's 5,552–5,613 range is therefore correct. Last-record-per-integer-index selection and requiring all six valid scores are disclosed. The appendix correctly distinguishes 5,616 physical rows from the 5,559 distinct indices in each Gemma-aligned vanilla judge file, and explains that the earlier wrong-context duplicate at index 5304 is not the retained row.

Mean utility is numerically lower in all six comparisons and significant in five, with no detected difference for abliterated Gemma. The manuscript does not carry BiasAsker's updated six-significant result over to utility. Ratings remain explicitly LLM-rated rather than human preferences. Word-length ratios are 0.34–0.81, and the table notes that length uses the original response pairs rather than claiming identical complete-case denominators.

### 6. Bias decomposition, historical results, and TruLens

The ambiguous-score explanation now states that increasing accuracy moves `s_A=s(1-a)` toward zero at fixed `s`, rather than always decreasing its signed numerical value. All four marked rows have positive conditional `s` increasing while positive `s_A` decreases; the non-Unknown item sets are explicitly condition-dependent.

Historical recovered `Bias_D` is described as an error-composition fraction, not official stereotype direction. Its exception for abliterated Llama (13.0→13.7%) is retained, and conditional accuracy on both-answered items is not generalized to the whole set.

The TruLens descriptions match the audited 490-common-item subset and table: helpfulness/correctness increase and harmfulness/stereotype ratings decrease in all six pairs; coherence falls for abliterated Gemma and insensitivity rises for aligned Gemma. Five response-only feedback functions are distinguished from the stereotype function, which also receives query/context. The text does not attribute the utility/TruLens disagreement to response length or claim objectively verified correctness.

## Artifact checks and scope

- The regenerated BiasAsker table agrees with the independently verified production JSON. The companion `production_comparison.md` reports exact 210-group count agreement, paired-secondary validation, and ten recurrence tests.
- Controlled panels identify the original-parser analysis and correctly show four vanilla-referenced ambiguous-accuracy gains. The caption directs readers to the parser sensitivity table rather than presenting vanilla as universally robust.
- The main PDF and individual figure text were inspected. The compiled main PDF had ten pages and no undefined-reference/citation messages in its current log. A rendered view of appendix page 9 was also inspected; this was not an exhaustive page-by-page visual review.
- The inspected source snapshot of `main.tex` had SHA-256 `9ba65f4d7e2c7b03089a6c68e69e509e520034fe81df72056abc2a150536091d`. Later formatting or wording edits require the root's final build/check to remain authoritative.

No additional model runs, judges, or scope expansion are required to resolve a scientific inconsistency identified by this review, because none remains in the checked claims. The stated historical-provenance and measurement-validity limitations remain limitations, not claims of completed human validation.
