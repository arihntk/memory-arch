# memory-arch

Six memory mechanisms for LLM agents, over SQLite and the standard library: consolidation, interference forgetting, engram maturation, reconsolidation, an entity graph, and retrieval over several cues.

## Run

```bash
uv sync
uv run python -m memory_arch demo
uv run python -m memory_arch eval-all
uv run python -m memory_arch eval-locomo
```

## Results

`results/` holds `ablation.md`, `consolidation.md`, `forgetting.md`, `scaling.md` and `locomo.md`. The synthetic ones are generated from the issue corpus and say so at the top. `locomo.md` is LoCoMo10 scored by token F1 with an extractive answerer, so it measures retrieval and not generation. Token F1 cannot see implicit constraints such as user state, goals or values, so this is a measure of factual recall only; LoCoMo Plus (arXiv 2602.10715) sets out what that misses. Evidence recall at 5 is the primary number in that table because it is what moves when the memory changes, while F1 is capped by a reader that has no model behind it. Recall at 5 credits a hit only when a retrieved memory carries the original turn id, so a system that returns derived units is measured against the raw turns it compressed. Attaching every source turn to a consolidated fact did not change that in our measurements, which says the benchmark rewards keeping the original turns rather than the metric being unfair to compaction.

A generated answer table can be produced on a GPU with `notebooks/locomo_generated.ipynb`, which runs the same retrieval and scores the same way but answers with a small instruct model instead of a span picker, writing `results/locomo_generated.md`. That path has not been executed here because this environment has no GPU, so the first run of that notebook is also its test. The number that matters in that table is the gap between the two rows on the same questions, not the absolute F1 against the published papers, since those were produced with much larger models and different answer protocols.

## Files

`storage.py` the three tiers. `mechanisms.py` scoring, decay, interference, maturation and reconsolidation. `pipeline.py` the write and read path. `evals.py` and `locomo.py` the evaluations. `cli.py` the commands.

## Paper

Human-Inspired Memory Architecture for LLM Agents. Kerestecioglu et al. 2026.
https://arxiv.org/abs/2605.08538
