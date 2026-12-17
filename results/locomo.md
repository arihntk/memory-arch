# LoCoMo Evaluation

Command: `python -m memory_arch eval-locomo`

Answers are extracted from retrieved turns by a deterministic span picker; no language model is used. The only memory system is raw retrieval: every turn is stored, ranking uses the lexical scorer, and there is no consolidation, decay, or graph. Category 5 adversarial items are reported separately and are excluded from the main average. A lexical extractor is weak on this benchmark by construction, so read the figures as retrieval quality, not as generation quality.

Main average covers categories 1 to 4 with top k = 5.

| System | Questions | F1 | EM | Evidence recall@5 | Tokens per query | Latency (ms per query) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw_retrieval | 1540 | 15.9% | 3.4% | 53.6% | 270.0 | 29.2 |
| xmemory | 1540 | 14.9% | 3.1% | 42.4% | 159.1 | 12.4 |

| System | Single hop F1 | Multi hop F1 | Temporal F1 | Open domain F1 |
| --- | ---: | ---: | ---: | ---: |
| raw_retrieval | 9.7% | 4.5% | 45.5% | 4.4% |
| xmemory | 8.7% | 3.8% | 44.3% | 3.8% |

| System | Questions | Refusal accuracy | Evidence recall@5 | Distractor F1 | Distractor EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw_retrieval | 446 | 0.0% | 58.1% | 9.2% | 0.7% |
| xmemory | 446 | 0.0% | 49.3% | 8.5% | 0.4% |

Definitions:
- F1: token level F1 after lowercasing, article removal, and punctuation removal.
- EM: exact match after the same normalization.
- Evidence recall@5: fraction of questions where at least one retrieved memory carries a gold evidence id.
- Tokens per query: whitespace and punctuation token count of the exact prompt sent to a model.
- Latency: wall clock milliseconds per query, including retrieval and extraction.
- Category 5 has no gold answer in the release, so refusal accuracy is the paper metric and distractor F1 is a diagnostic.
- Distractor F1 and EM score the extracted answer against the adversarial distractor, so lower is better.
