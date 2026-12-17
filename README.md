# memory-arch

Paper: [Human-Inspired Memory Architecture for LLM Agents](https://arxiv.org/abs/2605.08538) by Doga Kerestecioglu, Alexei Robsky, Clemens Vasters, Anshul Sharma and Yitzhak Kesselman (2026).

The paper argues that agent memory fails in specific ways, and that six cognitive mechanisms each answer one of them: consolidation during idle time, interference based forgetting, engram maturation, reconsolidation on retrieval, an entity knowledge graph, and retrieval that combines several cues.

This repository builds those mechanisms in Python, over SQLite and the standard library.

So far it holds the three storage tiers, a hot cache, an episodic store and an entity graph, plus the importance and forgetting machinery. The pipeline, the calibration pass and the evaluation commands land next.

```bash
uv sync
```
