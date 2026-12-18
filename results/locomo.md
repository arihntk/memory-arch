# LoCoMo Evaluation

Command: `python -m memory_arch eval-locomo`

Answers are extracted from retrieved turns by a deterministic span picker; no language model is used. The only memory system is raw retrieval: every turn is stored, ranking uses the lexical scorer, and there is no consolidation, decay, or graph. Category 5 adversarial items are reported separately and are excluded from the main average. A lexical extractor is weak on this benchmark by construction, so read the figures as retrieval quality, not as generation quality.

Main average covers categories 1 to 4 with top k = 5. Evidence recall is the primary number, because it is the one that moves when the memory changes; F1 is secondary and is capped by the reader.

| System | Questions | Evidence recall@5 | F1 | EM | Tokens per query | Latency (ms per query) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw_retrieval | 1540 | 53.6% | 15.9% | 3.4% | 270.0 | 20.2 |
| xmemory | 1540 | 42.4% | 14.9% | 3.1% | 159.1 | 8.8 |
| mem0_style | 1540 | 38.4% | 13.8% | 2.7% | 159.6 | 40.4 |
| zep_style | 1540 | 10.5% | 7.9% | 0.5% | 137.2 | 1.5 |

| System | Single hop F1 | Multi hop F1 | Temporal F1 | Open domain F1 |
| --- | ---: | ---: | ---: | ---: |
| raw_retrieval | 9.7% | 4.5% | 45.5% | 4.4% |
| xmemory | 8.7% | 3.8% | 44.3% | 3.8% |
| mem0_style | 8.7% | 3.4% | 39.5% | 3.7% |
| zep_style | 3.0% | 2.3% | 27.5% | 2.3% |

| System | Questions | Refusal accuracy | Evidence recall@5 | Distractor F1 | Distractor EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw_retrieval | 446 | 0.0% | 58.1% | 9.2% | 0.7% |
| xmemory | 446 | 0.0% | 49.3% | 8.5% | 0.4% |
| mem0_style | 446 | 0.0% | 46.0% | 8.6% | 0.2% |
| zep_style | 446 | 2.0% | 9.0% | 2.2% | 0.2% |

Definitions:
- F1: token level F1 after lowercasing, article removal, and punctuation removal.
- EM: exact match after the same normalization.
- Evidence recall@5: fraction of questions where at least one retrieved memory carries a gold evidence id.
- Tokens per query: whitespace and punctuation token count of the exact prompt sent to a model.
- Latency: wall clock milliseconds per query, including retrieval and extraction.
- Category 5 has no gold answer in the release, so refusal accuracy is the paper metric and distractor F1 is a diagnostic.
- Distractor F1 and EM score the extracted answer against the adversarial distractor, so lower is better.
