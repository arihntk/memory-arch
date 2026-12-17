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

`results/` holds `ablation.md`, `consolidation.md`, `forgetting.md`, `scaling.md` and `locomo.md`. The synthetic ones are generated from the issue corpus and say so at the top. `locomo.md` is LoCoMo10 scored by token F1 with an extractive answerer, so it measures retrieval and not generation.

## Files

`storage.py` the three tiers. `mechanisms.py` scoring, decay, interference, maturation and reconsolidation. `pipeline.py` the write and read path. `evals.py` and `locomo.py` the evaluations. `cli.py` the commands.

## Paper

Human-Inspired Memory Architecture for LLM Agents. Kerestecioglu et al. 2026.
https://arxiv.org/abs/2605.08538
