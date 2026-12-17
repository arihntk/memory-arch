from pathlib import Path
import time

from memory_arch.calibration import calibrate
from memory_arch.config import MemoryConfig, RetrievalWeights
from memory_arch.corpus import build_ablation_scenario, generate_issue_corpus
from memory_arch.mechanisms import apply_passive_decay_to_episode, compute_maturation
from memory_arch.pipeline import MemorySystem


SYNTHETIC_NOTICE = (
    "Note: All measurements below come from a synthetic issue-tracking corpus and "
    "the built-in deterministic lexical scorer, not from LongMemEval and not from an LLM. "
    "These are not benchmark figures from the paper."
)


def _write_markdown(path: Path, command: str, title: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"# {title}\n\n"
        f"Command: `{command}`\n\n"
        f"{SYNTHETIC_NOTICE}\n\n"
        f"{body.strip()}\n"
    )
    path.write_text(content, encoding="utf-8")


def _matches_answer(texts: list[str], expected_tokens: list[str], forbidden_tokens: list[str]) -> bool:
    if not texts:
        return False
    combined = " ".join(texts).lower()
    if any(f.lower() in combined for f in forbidden_tokens):
        return False
    return all(tok.lower() in combined for tok in expected_tokens)


def run_demo() -> None:
    config = MemoryConfig(budget_capacity=12, hot_cache_size=4, default_top_k=4)
    mem = MemorySystem(config=config)
    try:
        turns, _ = generate_issue_corpus(seed=42, n_canonical=8, exact_dups_per_fact=1, near_dups_per_fact=1, noise_turns=4)
        print(f"Ingesting {len(turns)} synthetic turns into 3-tier memory...")
        for turn in turns:
            mem.ingest(turn.text, timestamp=turn.timestamp, salience=turn.salience)

        print(f"Hot cache size: {len(mem.hot_cache)}/{config.hot_cache_size}")
        print(f"Active episodic rows before consolidation: {mem.store.count_episodes('active')}")
        ents, rels = mem.store.graph_stats()
        print(f"Semantic graph before consolidation: entities={ents}, relations={rels}")
        print()

        calibrate(mem, apply=True, verbose=True)
        print()

        cstats = mem.consolidate()
        ents, rels = mem.store.graph_stats()
        print(
            f"Consolidation: active {cstats.before_active} -> {cstats.after_active} "
            f"(merged={cstats.merged_duplicates}, promoted_episodes={cstats.promoted_episodes}, "
            f"promoted_relations={cstats.promoted_relations})"
        )
        print(f"Semantic graph after consolidation: entities={ents}, relations={rels}")
        print()

        q = "Who fixed ENG-101 on billing-worker?"
        out_before = mem.retrieve(q, k=3)
        top_ep_id = out_before.items[0].episode_id if out_before.items else None
        print(f"Query: {q}")
        print(f"Degradation: level={out_before.degradation_level} ({out_before.degradation_label}), weights={out_before.weights_used}")
        for idx, item in enumerate(out_before.items, 1):
            print(
                f"  [{idx}] ({item.source}) score={item.score:.4f} "
                f"[ep={item.episodic_score:.3f}, g={item.graph_score:.3f}, rec={item.recency_score:.3f}, s={item.strength:.3f}] "
                f"{item.content}"
            )

        if top_ep_id is not None:
            ep_row = mem.store.get_episode(top_ep_id)
            if ep_row is not None:
                print(
                    f"\nReconsolidation check in SQLite for episode #{ep_row.id}: "
                    f"access_count={ep_row.access_count}, strength={ep_row.strength:.4f}, "
                    f"last_accessed={ep_row.last_accessed:.4f}"
                )

        # Demonstrate graceful degradation under tight budget.
        mem.config.budget_capacity = 4
        out_degraded = mem.retrieve(q, k=4)
        print(
            f"\nUnder tight budget (budget=4, active={mem.store.count_episodes('active')}): "
            f"level={out_degraded.degradation_level} ({out_degraded.degradation_label}), "
            f"returned={len(out_degraded.items)}"
        )
        for idx, item in enumerate(out_degraded.items, 1):
            print(f"  [{idx}] ({item.source}) score={item.score:.4f} {item.content}")
    finally:
        mem.close()


def eval_consolidation(output_path: Path = Path("results/consolidation.md")) -> dict[str, dict[str, float]]:
    turns, facts = generate_issue_corpus(
        seed=42,
        n_canonical=36,
        exact_dups_per_fact=1,
        near_dups_per_fact=1,
        noise_turns=14,
    )
    results: dict[str, dict[str, float]] = {}

    for label, enabled in (("consolidation_enabled", True), ("consolidation_disabled", False)):
        cfg = MemoryConfig(enable_consolidation=enabled, budget_capacity=200)
        mem = MemorySystem(config=cfg)
        try:
            for turn in turns:
                mem.ingest(turn.text, timestamp=turn.timestamp, salience=turn.salience)

            cal = calibrate(mem, apply=True, verbose=False)
            stats = mem.consolidate()
            active = mem.store.list_episodes(status="active")

            # Count how many canonical facts are represented in surviving active memories.
            survived_facts = 0
            for f in facts:
                t_low = f.ticket.lower()
                v_low = f.version.lower()
                e_low = f.engineer.lower()
                if any(t_low in ep.content.lower() and v_low in ep.content.lower() and e_low in ep.content.lower() for ep in active):
                    survived_facts += 1

            # Retention precision: unique canonical facts preserved per active episode.
            represented_unique: set[str] = set()
            for ep in active:
                low = ep.content.lower()
                for f in facts:
                    if f.ticket.lower() in low and f.version.lower() in low:
                        represented_unique.add(f.fact_id)
                        break

            fact_recall = survived_facts / len(facts)
            retention_precision = len(represented_unique) / max(1, len(active))
            store_reduction = (stats.before_active - stats.after_active) / max(1, stats.before_active)
            ents, rels = mem.store.graph_stats()

            results[label] = {
                "before_active": float(stats.before_active),
                "after_active": float(stats.after_active),
                "merged_duplicates": float(stats.merged_duplicates),
                "store_reduction": store_reduction,
                "canonical_fact_recall": fact_recall,
                "retention_precision": retention_precision,
                "promoted_episodes": float(stats.promoted_episodes),
                "semantic_relations": float(rels),
                "dedup_threshold": cal.dedup_threshold,
            }
        finally:
            mem.close()

    rows = []
    for label, m in results.items():
        rows.append(
            f"| {label} | {int(m['before_active'])} | {int(m['after_active'])} | "
            f"{int(m['merged_duplicates'])} | {m['store_reduction']*100:.1f}% | "
            f"{m['canonical_fact_recall']*100:.1f}% | {m['retention_precision']*100:.1f}% | "
            f"{int(m['promoted_episodes'])} | {int(m['semantic_relations'])} |"
        )

    body = (
        f"Corpus: {len(facts)} canonical issue facts, 1 exact duplicate and 1 near-duplicate per fact, "
        f"plus 14 low-salience noise turns ({len(turns)} total turns).\n\n"
        f"Calibrated deduplication threshold: {results['consolidation_enabled']['dedup_threshold']:.4f}\n\n"
        "| Configuration | Before | After | Merged | Store Reduction | Canonical Fact Recall | Retention Precision | Promoted Episodes | Semantic Relations |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(rows)
        + "\n\nDefinitions:\n"
        "- Store Reduction: `(before_active - after_active) / before_active`.\n"
        "- Canonical Fact Recall: fraction of the 36 ground-truth ticket facts still present in active episodes.\n"
        "- Retention Precision: `distinct_canonical_facts_retained / after_active` (measures non-redundant density of the surviving store).\n"
    )
    _write_markdown(
        output_path,
        "python3 -m memory_arch eval-consolidation",
        "Consolidation Quality Evaluation",
        body,
    )
    return results


def _run_ablation_config(scenario: dict, overrides: dict[str, object]) -> dict[str, float]:
    cfg = MemoryConfig(
        budget_capacity=102,
        hot_cache_size=6,
        default_top_k=3,
        promotion_threshold=0.52,
        min_strength_threshold=0.28,
        passive_decay_rate=0.09,
        linear_decay_rate=0.045,
        interference_strength=0.45,
        reconsolidation_boost=0.25,
        **overrides,
    )
    mem = MemorySystem(config=cfg)
    try:
        t = 0.0
        for ticket, comp, eng, ver, text in scenario["foundational"]:
            mem.ingest(text, timestamp=t)
            t += 0.1

        # Reinforce foundational facts at t=2.0 so maturation and reconsolidation differentiate them.
        t = 2.0
        mem.current_time = t
        for repeat in range(3):
            for ticket, comp, _, _, _ in scenario["foundational"]:
                mem.retrieve(f"{ticket} {comp}", k=1, now=t + repeat * 0.2)
        t = 3.0
        mem.current_time = t

        for ticket, eng, turns_list in scenario["dup_facts"]:
            for txt in turns_list:
                mem.ingest(txt, timestamp=t)
                t += 0.05

        # Age foundational and duplicate-crowded memories by 16 days before newer updates arrive.
        mem.advance_time(16.0)
        t = mem.current_time

        for ticket, old_txt, new_txt, _, _ in scenario["superseded"]:
            mem.ingest(old_txt, timestamp=t)
            t += 0.1
            if cfg.enable_reconsolidation:
                mem.retrieve(f"{ticket} owner", k=1, now=t)
            t += 0.1
            mem.ingest(new_txt, timestamp=t)
            t += 0.1

        for ticket, explicit, vague, _ in scenario["salience_pairs"]:
            mem.ingest(vague, timestamp=t)
            t += 0.05
            mem.ingest(explicit, timestamp=t)
            t += 0.05

        mem.advance_time(4.0)

        for txt in scenario["filler"]:
            mem.ingest(txt, timestamp=mem.current_time + 0.02)

        mem.consolidate(now=mem.current_time)

        questions = scenario["questions"]
        cat_total: dict[str, int] = {}
        cat_hits_top1: dict[str, int] = {}
        cat_hits_top3: dict[str, int] = {}

        for q in questions:
            out = mem.retrieve(q.query, k=3, now=mem.current_time)
            top1_texts = [out.items[0].content] if out.items else []
            top3_texts = [it.content for it in out.items]

            hit1 = _matches_answer(top1_texts, q.expected_tokens, q.forbidden_tokens)
            hit3 = any(_matches_answer([txt], q.expected_tokens, q.forbidden_tokens) for txt in top3_texts)
            cat_total[q.category] = cat_total.get(q.category, 0) + 1
            cat_hits_top1[q.category] = cat_hits_top1.get(q.category, 0) + (1 if hit1 else 0)
            cat_hits_top3[q.category] = cat_hits_top3.get(q.category, 0) + (1 if hit3 else 0)

        total = len(questions)
        metrics: dict[str, float] = {
            "top1_accuracy": sum(cat_hits_top1.values()) / total,
            "top3_accuracy": sum(cat_hits_top3.values()) / total,
        }
        for cat, cnt in cat_total.items():
            metrics[f"cat_{cat}"] = cat_hits_top1.get(cat, 0) / cnt
        return metrics
    finally:
        mem.close()


def eval_ablation(output_path: Path = Path("results/ablation.md")) -> list[tuple[str, dict[str, float]]]:
    scenario = build_ablation_scenario(seed=7)
    configs: list[tuple[str, dict[str, object]]] = [
        ("all_enabled", {}),
        ("no_consolidation", {"enable_consolidation": False}),
        ("importance_recency_only", {"importance_mode": "recency"}),
        ("importance_frequency_only", {"importance_mode": "frequency"}),
        ("no_sigmoid_maturation", {"enable_sigmoid_maturation": False}),
        ("no_interference_forgetting", {"enable_interference_forgetting": False}),
        ("no_graceful_degradation", {"enable_graceful_degradation": False}),
        ("no_reconsolidation", {"enable_reconsolidation": False}),
    ]

    rows_data: list[tuple[str, dict[str, float]]] = []
    for name, overrides in configs:
        rows_data.append((name, _run_ablation_config(scenario, overrides)))

    table_rows = []
    for name, m in rows_data:
        table_rows.append(
            f"| {name} | {m['top1_accuracy']*100:.1f}% | {m['top3_accuracy']*100:.1f}% | "
            f"{m['cat_foundational_over_budget']*100:.1f}% | "
            f"{m['cat_duplicate_consolidation']*100:.1f}% | "
            f"{m['cat_interference_update']*100:.1f}% | "
            f"{m['cat_salience_importance']*100:.1f}% |"
        )

    body = (
        f"Question set: {len(scenario['questions'])} fixed synthetic issue-tracking questions across 4 categories "
        "(8 foundational over-budget queries, 8 duplicate-crowded queries, 8 superseded-update queries, 8 salience-vs-chatter queries).\n\n"
        "| Configuration | Top-1 Accuracy | Top-3 Accuracy | Foundational (Over-Budget) | Duplicate Consolidation | Interference Update | Salience Filtering |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(table_rows)
        + "\n"
    )
    _write_markdown(
        output_path,
        "python3 -m memory_arch eval-ablation",
        "Six-Mechanism Ablation Matrix",
        body,
    )
    return rows_data


def eval_scaling(output_path: Path = Path("results/scaling.md")) -> list[dict]:
    sizes = [40, 75, 120, 180, 210, 260, 360, 480]
    budget = 80
    turns_pool, facts_pool = generate_issue_corpus(
        seed=99,
        n_canonical=160,
        exact_dups_per_fact=1,
        near_dups_per_fact=1,
        noise_turns=60,
    )
    # 12 high-importance promoted probes + 4 lower-importance unpromoted detail probes.
    probes_main = facts_pool[:12]
    detail_probes = [
        ("DET-1", "query-planner latency trace note #1094 checked by Farid.", "1094"),
        ("DET-2", "session-store cache key format note #2048 checked by Grace.", "2048"),
        ("DET-3", "rate-limiter burst window note #3072 checked by Hector.", "3072"),
        ("DET-4", "ingest-pipeline batch retry note #4096 checked by Diana.", "4096"),
    ]

    records: list[dict] = []
    for graceful in (True, False):
        mode = "graceful_on" if graceful else "graceful_off"
        for size in sizes:
            cfg = MemoryConfig(
                budget_capacity=budget,
                default_top_k=5,
                enable_graceful_degradation=graceful,
                enable_consolidation=True,
                promotion_threshold=0.58,
            )
            mem = MemorySystem(config=cfg)
            try:
                for tag, txt, _ in detail_probes:
                    mem.ingest(f"Note {tag}: {txt}", timestamp=0.0, salience=0.10, explicitness=0.15)
                subset = turns_pool[:size]
                for tr in subset:
                    mem.ingest(tr.text, timestamp=tr.timestamp + 0.1, salience=tr.salience)
                mem.consolidate()
                active_n = mem.store.count_episodes("active")

                hits1 = 0
                hits3 = 0
                levels: list[int] = []
                returned_counts: list[int] = []
                total_probes = len(probes_main) + len(detail_probes)
                t0 = time.perf_counter()
                for f in probes_main:
                    q = f"What version fixed {f.ticket} on {f.component} and who owns it?"
                    out = mem.retrieve(q, k=5)
                    levels.append(out.degradation_level)
                    returned_counts.append(len(out.items))
                    if out.items and _matches_answer([out.items[0].content], [f.ticket, f.version], []):
                        hits1 += 1
                    if any(_matches_answer([it.content], [f.ticket, f.version], []) for it in out.items[:3]):
                        hits3 += 1
                for tag, txt, ans in detail_probes:
                    q = f"What note number was checked for {tag}?"
                    out = mem.retrieve(q, k=5)
                    levels.append(out.degradation_level)
                    returned_counts.append(len(out.items))
                    if out.items and _matches_answer([out.items[0].content], [ans], []):
                        hits1 += 1
                    if any(_matches_answer([it.content], [ans], []) for it in out.items[:3]):
                        hits3 += 1
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 / total_probes

                records.append({
                    "mode": mode,
                    "loaded": len(subset) + len(detail_probes),
                    "active": active_n,
                    "ratio": active_n / budget,
                    "level": levels[0] if levels else 1,
                    "mean_returned": sum(returned_counts) / len(returned_counts),
                    "top1_acc": hits1 / total_probes,
                    "top3_acc": hits3 / total_probes,
                    "ms_per_query": elapsed_ms,
                })
            finally:
                mem.close()

    rows = []
    for r in records:
        rows.append(
            f"| {r['mode']} | {r['loaded']} | {r['active']} | {r['ratio']:.2f}x | "
            f"L{r['level']} | {r['mean_returned']:.1f} | {r['top1_acc']*100:.1f}% | "
            f"{r['top3_acc']*100:.1f}% | {r['ms_per_query']:.2f} ms |"
        )

    body = (
        f"Budget capacity fixed at {budget} active episodes; target probe set is 16 early items "
        "(12 high-importance canonical tickets plus 4 low-salience detail notes).\n\n"
        "| Mode | Loaded Turns | Active After Consolidation | Load / Budget | Degradation Level | Mean Returned | Top-1 Accuracy | Top-3 Accuracy | Latency |\n"
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(rows)
        + "\n"
    )
    _write_markdown(
        output_path,
        "python3 -m memory_arch eval-scaling",
        "Accuracy vs Store Size Curve",
        body,
    )
    return records


def eval_forgetting(output_path: Path = Path("results/forgetting.md")) -> dict:
    days_grid = [0, 1, 3, 7, 14, 21, 30, 45, 60]

    # Part 1: Matured vs young vs linear decay trajectory.
    cfg_sig = MemoryConfig(enable_sigmoid_maturation=True, passive_decay_rate=0.09)
    cfg_lin = MemoryConfig(enable_sigmoid_maturation=False, linear_decay_rate=0.045)

    mem_sig = MemorySystem(config=cfg_sig)
    mem_lin = MemorySystem(config=cfg_lin)
    curve_rows: list[dict[str, float]] = []
    try:
        ep_young = mem_sig.ingest("Ticket ENG-501: cache-proxy latency spike noted by Bob.", timestamp=0.0)
        ep_matured = mem_sig.ingest("Ticket ENG-502: critical auth-gateway deadlock fixed in v3.0.1 by Alice.", timestamp=0.0)
        # Reinforce matured memory via 5 retrievals so access_count=6.
        for i in range(5):
            mem_sig.retrieve("ENG-502 auth-gateway Alice", k=1, now=0.1 * (i + 1))

        ep_lin = mem_lin.ingest("Ticket ENG-503: billing-worker retry queue baseline.", timestamp=0.0)

        prev_day = 0
        for d in days_grid:
            if d > prev_day:
                mem_sig.advance_time(float(d - prev_day))
                mem_lin.advance_time(float(d - prev_day))
                prev_day = d

            y_now = mem_sig.store.get_episode(ep_young.id)
            m_now = mem_sig.store.get_episode(ep_matured.id)
            l_now = mem_lin.store.get_episode(ep_lin.id)
            assert y_now and m_now and l_now

            curve_rows.append({
                "day": float(d),
                "matured_strength": m_now.strength,
                "matured_maturation": compute_maturation(float(d), m_now.access_count, cfg_sig),
                "young_strength": y_now.strength,
                "young_maturation": compute_maturation(float(d), y_now.access_count, cfg_sig),
                "linear_strength": l_now.strength,
            })
    finally:
        mem_sig.close()
        mem_lin.close()

    # Part 2: Interference-based ranking shift on competing cue memories.
    interference_rows: list[str] = []
    for interf_on in (True, False):
        cfg_i = MemoryConfig(
            enable_interference_forgetting=interf_on,
            interference_strength=0.45,
            enable_reconsolidation=False,
        )
        mem_i = MemorySystem(config=cfg_i)
        try:
            old_ep = mem_i.ingest(
                "Ticket ENG-610: rate-limiter timeout in redis-pool, assigned to Bob, status investigating.",
                timestamp=1.0,
            )
            mem_i.retrieve("ENG-610 rate-limiter timeout redis-pool owner", k=2, now=1.1)
            old_before = mem_i.store.get_episode(old_ep.id)

            new_ep = mem_i.ingest(
                "Ticket ENG-610: critical rate-limiter timeout in redis-pool fixed in v4.1.2, reassigned to Alice, status resolved!",
                timestamp=2.0,
            )
            after_out = mem_i.retrieve("ENG-610 rate-limiter timeout redis-pool owner", k=3, now=2.1)
            old_after = mem_i.store.get_episode(old_ep.id)
            new_after = mem_i.store.get_episode(new_ep.id)
            assert old_before and old_after and new_after

            rank_map = {item.episode_id: (idx + 1, item.score) for idx, item in enumerate(after_out.items)}
            old_rank, old_score = rank_map.get(old_ep.id, (99, 0.0))
            new_rank, new_score = rank_map.get(new_ep.id, (99, 0.0))
            label = "interference_on" if interf_on else "interference_off"
            interference_rows.append(
                f"| {label} | {old_before.strength:.3f} -> {old_after.strength:.3f} ({old_after.status}) | "
                f"#{old_rank} ({old_score:.3f}) | {new_after.strength:.3f} | #{new_rank} ({new_score:.3f}) |"
            )
        finally:
            mem_i.close()

    curve_md = "\n".join(
        f"| {int(r['day'])} | {r['matured_strength']:.4f} | {r['matured_maturation']:.3f} | "
        f"{r['young_strength']:.4f} | {r['young_maturation']:.3f} | {r['linear_strength']:.4f} |"
        for r in curve_rows
    )

    body = (
        "## Part 1: Memory Strength Over Time (Sigmoid Maturation vs Young vs Linear Decay)\n\n"
        "| Day | Matured Strength (access=6) | Matured Maturation | Young Strength (access=1) | Young Maturation | Linear Decay Strength |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + curve_md
        + "\n\n## Part 2: Interference-Based Suppression and Ranking Shift\n\n"
        "Competing cue: initial `ENG-610` hypothesis assigned to Bob vs updated resolution fixed by Alice in `v4.1.2`. "
        "Notice the suppressed loser remains in SQLite (`status = active`) with reduced strength rather than being deleted.\n\n"
        "| Mode | Competing Loser Strength (Before -> After) | Loser Rank (Score) | Winner Strength | Winner Rank (Score) |\n"
        "| --- | --- | --- | ---: | --- |\n"
        + "\n".join(interference_rows)
        + "\n"
    )
    _write_markdown(
        output_path,
        "python3 -m memory_arch eval-forgetting",
        "Forgetting Curve and Interference Suppression",
        body,
    )
    return {"curve": curve_rows}


def eval_all(results_dir: Path = Path("results")) -> None:
    eval_consolidation(results_dir / "consolidation.md")
    eval_ablation(results_dir / "ablation.md")
    eval_scaling(results_dir / "scaling.md")
    eval_forgetting(results_dir / "forgetting.md")
