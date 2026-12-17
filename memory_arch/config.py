from dataclasses import dataclass, field


@dataclass
class ImportanceWeights:
    recency: float = 0.20
    frequency: float = 0.20
    centrality: float = 0.20
    salience: float = 0.20
    explicitness: float = 0.20

    def normalized(self) -> "ImportanceWeights":
        total = self.recency + self.frequency + self.centrality + self.salience + self.explicitness
        if total <= 0:
            return ImportanceWeights()
        return ImportanceWeights(
            recency=self.recency / total,
            frequency=self.frequency / total,
            centrality=self.centrality / total,
            salience=self.salience / total,
            explicitness=self.explicitness / total,
        )


@dataclass
class RetrievalWeights:
    episodic: float = 0.50
    graph: float = 0.30
    recency: float = 0.20

    def normalized(self) -> "RetrievalWeights":
        total = self.episodic + self.graph + self.recency
        if total <= 0:
            return RetrievalWeights()
        return RetrievalWeights(
            episodic=self.episodic / total,
            graph=self.graph / total,
            recency=self.recency / total,
        )

    def as_dict(self) -> dict[str, float]:
        w = self.normalized()
        return {
            "episodic": round(w.episodic, 4),
            "graph": round(w.graph, 4),
            "recency": round(w.recency, 4),
        }


@dataclass
class MemoryConfig:
    db_path: str = ":memory:"
    hot_cache_size: int = 8
    budget_capacity: int = 150
    default_top_k: int = 5
    importance_weights: ImportanceWeights = field(default_factory=ImportanceWeights)
    retrieval_weights: RetrievalWeights = field(default_factory=RetrievalWeights)

    enable_consolidation: bool = True
    importance_mode: str = "five_factor"
    enable_sigmoid_maturation: bool = True
    enable_interference_forgetting: bool = True
    enable_graceful_degradation: bool = True
    enable_reconsolidation: bool = True

    dedup_threshold: float = 0.78
    promotion_threshold: float = 0.52
    interference_threshold: float = 0.35
    min_strength_threshold: float = 0.20

    passive_decay_rate: float = 0.08
    linear_decay_rate: float = 0.05
    interference_strength: float = 0.28
    reconsolidation_boost: float = 0.16
    recency_half_life_days: float = 7.0
    sigmoid_time_midpoint: float = 8.0
    sigmoid_access_midpoint: float = 3.0
