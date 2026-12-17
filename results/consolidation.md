# Consolidation Quality Evaluation

Command: `python3 -m memory_arch eval-consolidation`

Note: All measurements below come from a synthetic issue-tracking corpus and the built-in deterministic lexical scorer, not from LongMemEval and not from an LLM. These are not benchmark figures from the paper.

Corpus: 36 canonical issue facts, 1 exact duplicate and 1 near-duplicate per fact, plus 14 low-salience noise turns (122 total turns).

Calibrated deduplication threshold: 0.6500

| Configuration | Before | After | Merged | Store Reduction | Canonical Fact Recall | Retention Precision | Promoted Episodes | Semantic Relations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| consolidation_enabled | 122 | 41 | 81 | 66.4% | 100.0% | 87.8% | 33 | 198 |
| consolidation_disabled | 122 | 122 | 0 | 0.0% | 100.0% | 29.5% | 0 | 0 |

Definitions:
- Store Reduction: `(before_active - after_active) / before_active`.
- Canonical Fact Recall: fraction of the 36 ground-truth ticket facts still present in active episodes.
- Retention Precision: `distinct_canonical_facts_retained / after_active` (measures non-redundant density of the surviving store).
