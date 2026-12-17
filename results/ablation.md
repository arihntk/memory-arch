# Six-Mechanism Ablation Matrix

Command: `python3 -m memory_arch eval-ablation`

Note: All measurements below come from a synthetic issue-tracking corpus and the built-in deterministic lexical scorer, not from LongMemEval and not from an LLM. These are not benchmark figures from the paper.

Question set: 32 fixed synthetic issue-tracking questions across 4 categories (8 foundational over-budget queries, 8 duplicate-crowded queries, 8 superseded-update queries, 8 salience-vs-chatter queries).

| Configuration | Top-1 Accuracy | Top-3 Accuracy | Foundational (Over-Budget) | Duplicate Consolidation | Interference Update | Salience Filtering |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all_enabled | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| no_consolidation | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| importance_recency_only | 25.0% | 25.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| importance_frequency_only | 50.0% | 50.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| no_sigmoid_maturation | 75.0% | 75.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| no_interference_forgetting | 75.0% | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| no_graceful_degradation | 12.5% | 12.5% | 0.0% | 0.0% | 0.0% | 50.0% |
| no_reconsolidation | 75.0% | 75.0% | 0.0% | 100.0% | 100.0% | 100.0% |
