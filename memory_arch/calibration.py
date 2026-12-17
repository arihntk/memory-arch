from dataclasses import dataclass
import math
import statistics
from typing import TYPE_CHECKING

from memory_arch.mechanisms import score_importance

if TYPE_CHECKING:
    from memory_arch.pipeline import MemorySystem


@dataclass
class CalibrationReport:
    episode_count: int
    entity_count: int
    dedup_threshold: float
    promotion_threshold: float
    interference_threshold: float
    min_strength_threshold: float
    budget_capacity: int
    stats: dict[str, float]


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def calibrate(memory: "MemorySystem", *, apply: bool = True, verbose: bool = True) -> CalibrationReport:
    episodes = memory.store.list_episodes(status="active")
    n = len(episodes)
    entity_count, _ = memory.store.graph_stats()

    if n < 3:
        report = CalibrationReport(
            episode_count=n,
            entity_count=entity_count,
            dedup_threshold=memory.config.dedup_threshold,
            promotion_threshold=memory.config.promotion_threshold,
            interference_threshold=memory.config.interference_threshold,
            min_strength_threshold=memory.config.min_strength_threshold,
            budget_capacity=memory.config.budget_capacity,
            stats={"sample_pairs": 0.0},
        )
        if verbose:
            _print_report(report)
        return report

    # Sample pairwise similarities deterministically across a bounded window to stay O(1) on large stores.
    step = max(1, n // 60)
    sample = episodes[::step][:60]
    pair_sims: list[float] = []
    shared_entity_sims: list[float] = []
    for i in range(len(sample)):
        ei = sample[i]
        ents_i = set(ei.entities)
        for j in range(i + 1, len(sample)):
            ej = sample[j]
            sim = memory._pair_similarity(ei, ej)
            pair_sims.append(sim)
            if ents_i & set(ej.entities):
                shared_entity_sims.append(sim)

    pair_sims.sort()
    sim_mean = statistics.fmean(pair_sims) if pair_sims else 0.1
    sim_std = statistics.pstdev(pair_sims) if len(pair_sims) > 1 else 0.1
    sim_q95 = _quantile(pair_sims, 0.95)
    dedup_th = max(0.65, min(0.92, max(sim_q95, sim_mean + 2.2 * sim_std)))

    if shared_entity_sims:
        shared_entity_sims.sort()
        interf_th = max(0.20, min(0.60, _quantile(shared_entity_sims, 0.50)))
    else:
        interf_th = max(0.20, min(0.60, _quantile(pair_sims, 0.75)))

    now = memory.current_time
    degrees = memory.store.entity_degrees()
    max_deg = max(degrees.values(), default=1)
    imps = sorted(score_importance(ep, now, degrees, max_deg, memory.config) for ep in episodes)
    imp_mean = statistics.fmean(imps)
    imp_std = statistics.pstdev(imps) if len(imps) > 1 else 0.1
    promo_th = max(0.38, min(0.82, max(_quantile(imps, 0.60), imp_mean + 0.35 * imp_std)))

    strengths = sorted(ep.strength for ep in episodes)
    min_strength_th = max(0.10, min(0.45, _quantile(strengths, 0.25) * 0.65))

    if memory.config.budget_capacity <= 0:
        structural = max(memory.config.hot_cache_size * 4, int(round(entity_count * 2.5)))
        derived_budget = max(20, structural)
    else:
        derived_budget = memory.config.budget_capacity

    if apply:
        memory.config.dedup_threshold = round(dedup_th, 4)
        memory.config.promotion_threshold = round(promo_th, 4)
        memory.config.interference_threshold = round(interf_th, 4)
        memory.config.min_strength_threshold = round(min_strength_th, 4)
        memory.config.budget_capacity = derived_budget

    report = CalibrationReport(
        episode_count=n,
        entity_count=entity_count,
        dedup_threshold=round(dedup_th, 4),
        promotion_threshold=round(promo_th, 4),
        interference_threshold=round(interf_th, 4),
        min_strength_threshold=round(min_strength_th, 4),
        budget_capacity=derived_budget,
        stats={
            "sample_pairs": float(len(pair_sims)),
            "sim_mean": round(sim_mean, 4),
            "sim_std": round(sim_std, 4),
            "sim_q95": round(sim_q95, 4),
            "imp_mean": round(imp_mean, 4),
            "imp_std": round(imp_std, 4),
            "strength_q25": round(_quantile(strengths, 0.25), 4),
        },
    )
    if verbose:
        _print_report(report)
    return report


def _print_report(report: CalibrationReport) -> None:
    print("Calibration derived from store statistics (no eval labels used):")
    print(f"  episodes={report.episode_count}, entities={report.entity_count}, sample_pairs={int(report.stats.get('sample_pairs', 0))}")
    print(f"  dedup_threshold={report.dedup_threshold:.4f}")
    print(f"  promotion_threshold={report.promotion_threshold:.4f}")
    print(f"  interference_threshold={report.interference_threshold:.4f}")
    print(f"  min_strength_threshold={report.min_strength_threshold:.4f}")
    print(f"  budget_capacity={report.budget_capacity}")
