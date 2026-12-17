# Forgetting Curve and Interference Suppression

Command: `python3 -m memory_arch eval-forgetting`

Note: All measurements below come from a synthetic issue-tracking corpus and the built-in deterministic lexical scorer, not from LongMemEval and not from an LLM. These are not benchmark figures from the paper.

## Part 1: Memory Strength Over Time (Sigmoid Maturation vs Young vs Linear Decay)

| Day | Matured Strength (access=6) | Matured Maturation | Young Strength (access=1) | Young Maturation | Linear Decay Strength |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0000 | 0.810 | 1.0000 | 0.013 | 1.0000 |
| 1 | 0.9772 | 0.846 | 0.9152 | 0.017 | 0.9550 |
| 3 | 0.9395 | 0.900 | 0.7674 | 0.028 | 0.8650 |
| 7 | 0.8835 | 0.961 | 0.5444 | 0.072 | 0.6850 |
| 14 | 0.8116 | 0.993 | 0.3215 | 0.310 | 0.3700 |
| 21 | 0.7513 | 0.999 | 0.2319 | 0.721 | 0.0550 |
| 30 | 0.6815 | 1.000 | 0.1939 | 0.961 | 0.0200 |
| 45 | 0.5796 | 1.000 | 0.1631 | 0.999 | 0.0200 |
| 60 | 0.4929 | 1.000 | 0.1387 | 1.000 | 0.0200 |

## Part 2: Interference-Based Suppression and Ranking Shift

Competing cue: initial `ENG-610` hypothesis assigned to Bob vs updated resolution fixed by Alice in `v4.1.2`. Notice the suppressed loser remains in SQLite (`status = active`) with reduced strength rather than being deleted.

| Mode | Competing Loser Strength (Before -> After) | Loser Rank (Score) | Winner Strength | Winner Rank (Score) |
| --- | --- | --- | ---: | --- |
| interference_on | 1.000 -> 0.635 (active) | #2 (0.678) | 1.000 | #1 (0.856) |
| interference_off | 1.000 -> 1.000 (active) | #1 (0.889) | 1.000 | #2 (0.856) |
