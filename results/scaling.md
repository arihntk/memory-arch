# Accuracy vs Store Size Curve

Command: `python3 -m memory_arch eval-scaling`

Note: All measurements below come from a synthetic issue-tracking corpus and the built-in deterministic lexical scorer, not from LongMemEval and not from an LLM. These are not benchmark figures from the paper.

Budget capacity fixed at 80 active episodes; target probe set is 16 early items (12 high-importance canonical tickets plus 4 low-salience detail notes).

| Mode | Loaded Turns | Active After Consolidation | Load / Budget | Degradation Level | Mean Returned | Top-1 Accuracy | Top-3 Accuracy | Latency |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| graceful_on | 44 | 18 | 0.23x | L1 | 5.0 | 100.0% | 100.0% | 1.23 ms |
| graceful_on | 79 | 29 | 0.36x | L1 | 5.0 | 100.0% | 100.0% | 1.86 ms |
| graceful_on | 124 | 44 | 0.55x | L1 | 5.0 | 100.0% | 100.0% | 2.54 ms |
| graceful_on | 184 | 64 | 0.80x | L2 | 4.0 | 100.0% | 100.0% | 3.62 ms |
| graceful_on | 214 | 74 | 0.93x | L3 | 3.0 | 100.0% | 100.0% | 4.04 ms |
| graceful_on | 264 | 91 | 1.14x | L4 | 3.0 | 75.0% | 75.0% | 4.75 ms |
| graceful_on | 364 | 124 | 1.55x | L5 | 1.5 | 75.0% | 75.0% | 4.32 ms |
| graceful_on | 484 | 164 | 2.05x | L6 | 1.5 | 75.0% | 75.0% | 3.28 ms |
| graceful_off | 44 | 18 | 0.23x | L1 | 5.0 | 100.0% | 100.0% | 1.21 ms |
| graceful_off | 79 | 29 | 0.36x | L1 | 5.0 | 100.0% | 100.0% | 1.81 ms |
| graceful_off | 124 | 44 | 0.55x | L1 | 5.0 | 100.0% | 100.0% | 2.54 ms |
| graceful_off | 184 | 64 | 0.80x | L1 | 5.0 | 100.0% | 100.0% | 3.64 ms |
| graceful_off | 214 | 74 | 0.93x | L1 | 5.0 | 100.0% | 100.0% | 4.04 ms |
| graceful_off | 264 | 91 | 1.14x | L1 | 5.0 | 31.2% | 31.2% | 4.77 ms |
| graceful_off | 364 | 124 | 1.55x | L1 | 5.0 | 0.0% | 0.0% | 5.70 ms |
| graceful_off | 484 | 164 | 2.05x | L1 | 5.0 | 0.0% | 0.0% | 6.19 ms |
