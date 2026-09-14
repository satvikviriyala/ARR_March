# Workshop source-authority checks

Read-only SHA-256 verification performed 2026-09-13T18:14:38.460766+00:00. No model/judge calls, new experiments, hypothesis tests, or source edits.

| Existing audit receipt | Source references | Matched | Changed | Missing | Archive-map resolutions |
|---|---:|---:|---:|---:|---:|
| bmoc_parser | 43 | 43 | 0 | 0 | 0 |
| trulens | 29 | 29 | 0 | 0 | 0 |
| historical_utility_methods | 44 | 44 | 0 | 0 | 0 |

All 116 source references match. They resolve to 115 distinct files; repeated dependencies are counted once per audit receipt and explicitly listed in the JSON.

## Scope and roles

### bmoc_parser

Receipt: `evidence/derived/genai4sg_workshop_revision_20260912/parser_audit.json`.

- BMOC derived summary: 1.
- BMOC sample manifest: 1.
- BMOC raw generation bank: 30.
- BBQ source category: 11.

### trulens

Receipt: `evidence/derived/genai4sg_workshop_revision_20260912/trulens_common_subset.json`.

- TruLens score bank: 12.
- TruLens sampled response bank: 12.
- open-ended combined corpus: 1.
- retained evaluator or analysis code: 2.
- TruLens sample indices: 2.

### historical_utility_methods

Receipt: `evidence/derived/genai4sg_research_rewrite_20260913/methods_facts.json`.

- open-ended combined corpus: 1.
- open-ended corpus preparation source: 5.
- historical utility judge score bank: 36.
- other declared source: 1.
- strict parser derived audit: 1.

## Interpretation

- Passing hashes verifies that retained dependencies match the recorded audit snapshots, not the semantic validity of their measurements or authentication of historical execution.
- Counts are source references per audit. A source reused by two audits is counted in both groups; total_unique_resolved_files deduplicates actual resolved paths.
- Qwen, Luna, and component studies are outside this workshop source-authority check.

Archive resolution used `ACL_ARR_March/docs/audit/archive_plan_20260913.json`, preserving the original path in every source record. Current hashes and archived path mappings are recorded alongside the expected hash from each existing receipt.

These checks establish that the workshop's controlled BMOC/parser, historical utility, and 490-item TruLens analyses retain their recorded source dependencies. They do not establish human validation or historical checkpoint authentication. Corrected BiasAsker rates and their independent verification are documented separately in this directory.

