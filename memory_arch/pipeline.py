from dataclasses import dataclass, field
import time

from memory_arch.config import MemoryConfig, RetrievalWeights
from memory_arch.lexical import EmbeddingBackend, LexicalScorer, cosine_similarity, extract_identifiers, tokenize
from memory_arch.mechanisms import (
    DegradationPlan,
    apply_passive_decay_to_episode,
    compute_recency_score,
    determine_degradation_plan,
    estimate_explicitness,
    estimate_salience,
    extract_entities_and_relations,
    refresh_all_importances,
    score_importance,
)
from memory_arch.storage import Episode, HotCache, SQLiteStore


@dataclass
class ConsolidationStats:
    before_active: int
    after_active: int
    merged_duplicates: int
    promoted_episodes: int
    promoted_relations: int


@dataclass
class RetrievedItem:
    episode_id: int | None
    content: str
    score: float
    episodic_score: float
    graph_score: float
    recency_score: float
    strength: float
    source: str
    entities: list[str] = field(default_factory=list)


@dataclass
class RetrievalOutput:
    query: str
    items: list[RetrievedItem]
    degradation_level: int
    degradation_label: str
    weights_used: dict[str, float]
    candidate_count: int


class MemorySystem:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        embedder: EmbeddingBackend | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.config = config or MemoryConfig()
        self.embedder = embedder
        self.lexical = LexicalScorer()
        self.hot_cache = HotCache(self.config.hot_cache_size)
        self.store = SQLiteStore(self.config.db_path)
        self.current_time = start_time

    def close(self) -> None:
        self.store.close()

    def _compute_embedding(self, text: str) -> list[float] | None:
        if self.embedder is None:
            return None
        return self.embedder.embed(text)

    def _pair_similarity(self, a: Episode, b: Episode) -> float:
        if self.embedder is not None and a.embedding is not None and b.embedding is not None:
            return cosine_similarity(a.embedding, b.embedding)
        return self.lexical.similarity(a.content, b.content)

    def ingest(
        self,
        content: str,
        timestamp: float | None = None,
        salience: float | None = None,
        explicitness: float | None = None,
        metadata: dict | None = None,
    ) -> Episode:
        ts = self.current_time if timestamp is None else float(timestamp)
        if ts > self.current_time:
            self.current_time = ts

        extracted = extract_entities_and_relations(content)
        ent_names = [name for name, _ in extracted.entities]
        sal = estimate_salience(content, salience)
        exp = estimate_explicitness(content, ent_names) if explicitness is None else max(0.0, min(1.0, explicitness))
        emb = self._compute_embedding(content)

        for name, kind in extracted.entities:
            self.store.upsert_entity(name, kind, ts, importance=0.5 * (sal + exp), commit=False)

        ep = self.store.insert_episode(
            content=content,
            timestamp=ts,
            salience=sal,
            explicitness=exp,
            importance=0.5,
            entities=ent_names,
            strength=1.0,
            embedding=emb,
            metadata=metadata,
        )

        degrees = self.store.entity_degrees()
        max_deg = max(degrees.values(), default=1)
        imp = score_importance(ep, self.current_time, degrees, max_deg, self.config)
        self.store.update_episode_fields(ep.id, importance=imp, commit=True)
        ep.importance = imp

        if not self.config.enable_consolidation:
            # Keep minimal unpromoted relations absent when consolidation is off so promotion impact is measurable.
            pass

        self.hot_cache.push(ep)

        if self.config.enable_interference_forgetting:
            self.apply_interference_for_episode(ep, ts)

        return self.store.get_episode(ep.id) or ep

    def apply_interference_for_episode(self, cue_ep: Episode, now: float | None = None) -> list[tuple[int, float]]:
        if not self.config.enable_interference_forgetting:
            return []
        t = self.current_time if now is None else now
        cue_ents = set(cue_ep.entities)
        candidates: list[Episode] = []
        if cue_ents:
            linked_ids = self.store.episodes_for_entities(list(cue_ents), status="active")
            for eid in linked_ids:
                if eid != cue_ep.id:
                    ep = self.store.get_episode(eid)
                    if ep is not None:
                        candidates.append(ep)
        else:
            candidates = [e for e in self.store.list_episodes("active")[-30:] if e.id != cue_ep.id]

        suppressed: list[tuple[int, float]] = []
        cue_rec = compute_recency_score(cue_ep.last_accessed, t, self.config.recency_half_life_days)
        cue_power = 0.45 * cue_ep.strength + 0.30 * cue_ep.importance + 0.25 * cue_rec
        cue_tickets = {m.lower() for m in extract_identifiers(cue_ep.content) if "-" in m}

        for other in candidates:
            other_tickets = {m.lower() for m in extract_identifiers(other.content) if "-" in m}
            # Disjoint ticket IDs identify distinct issues rather than competing updates for the same cue.
            if cue_tickets and other_tickets and not (cue_tickets & other_tickets):
                continue
            shared = cue_ents & set(other.entities)
            lex_sim = self._pair_similarity(cue_ep, other)
            if not shared and lex_sim < self.config.interference_threshold:
                continue
            overlap_ratio = len(shared) / max(1, len(cue_ents | set(other.entities))) if shared else 0.0
            comp_sim = max(lex_sim, 0.55 * overlap_ratio + 0.45 * lex_sim)
            if comp_sim < self.config.interference_threshold and not (cue_tickets & other_tickets):
                continue

            other_rec = compute_recency_score(other.last_accessed, t, self.config.recency_half_life_days)
            other_power = 0.45 * other.strength + 0.30 * other.importance + 0.25 * other_rec

            if cue_power >= other_power:
                loser = other
                winner = cue_ep
            else:
                loser = cue_ep
                winner = other

            penalty = self.config.interference_strength * (0.45 + 0.55 * comp_sim)
            new_strength = max(0.02, loser.strength * (1.0 - penalty))
            if new_strength < loser.strength:
                self.store.update_episode_fields(loser.id, strength=new_strength, commit=False)
                loser.strength = new_strength
                self.hot_cache.update(loser)
                suppressed.append((loser.id, new_strength))
            if winner.id == cue_ep.id:
                cue_ep.strength = winner.strength

        if suppressed:
            self.store.commit()
        return suppressed

    def advance_time(self, days: float) -> None:
        if days <= 0:
            return
        remaining = float(days)
        active = self.store.list_episodes(status="active")
        # Integrate in <= 1.0 day sub-steps so single jumps match daily decay trajectories.
        while remaining > 1e-9:
            step = min(1.0, remaining)
            self.current_time += step
            remaining -= step
            for ep in active:
                new_s = apply_passive_decay_to_episode(ep, step, self.current_time, self.config)
                ep.strength = new_s
        for ep in active:
            self.store.update_episode_fields(ep.id, strength=ep.strength, commit=False)
            self.hot_cache.update(ep)
        self.store.commit()

    def consolidate(self, now: float | None = None) -> ConsolidationStats:
        t = self.current_time if now is None else now
        active = self.store.list_episodes(status="active")
        before_active = len(active)
        if not self.config.enable_consolidation:
            return ConsolidationStats(
                before_active=before_active,
                after_active=before_active,
                merged_duplicates=0,
                promoted_episodes=0,
                promoted_relations=0,
            )

        refresh_all_importances(self.store, t, self.config)
        active = self.store.list_episodes(status="active")

        merged_ids: set[int] = set()
        # Group by primary entity plus fallback scan on remaining active episodes to merge paraphrases.
        by_entity: dict[str, list[Episode]] = {}
        for ep in active:
            for ent in ep.entities[:2]:
                by_entity.setdefault(ent, []).append(ep)

        checked_pairs: set[tuple[int, int]] = set()
        clusters: list[tuple[Episode, Episode]] = []

        def check_pair(a: Episode, b: Episode) -> None:
            if a.id == b.id or a.id in merged_ids or b.id in merged_ids:
                return
            key = (min(a.id, b.id), max(a.id, b.id))
            if key in checked_pairs:
                return
            checked_pairs.add(key)
            sim = self._pair_similarity(a, b)
            if sim >= self.config.dedup_threshold:
                clusters.append((a, b))

        for group in by_entity.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    check_pair(group[i], group[j])

        # Also compare episodes without strong entity hits against recent active window.
        if len(active) <= 300:
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    check_pair(active[i], active[j])

        merged_count = 0
        for ep_a, ep_b in clusters:
            cur_a = self.store.get_episode(ep_a.id)
            cur_b = self.store.get_episode(ep_b.id)
            if not cur_a or not cur_b or cur_a.status != "active" or cur_b.status != "active":
                continue
            score_a = cur_a.explicitness + 0.5 * cur_a.salience + 0.25 * cur_a.strength
            score_b = cur_b.explicitness + 0.5 * cur_b.salience + 0.25 * cur_b.strength
            canon, dup = (cur_a, cur_b) if score_a >= score_b else (cur_b, cur_a)

            combined_entities = list(dict.fromkeys([*canon.entities, *dup.entities]))
            new_access = canon.access_count + dup.access_count
            new_strength = min(1.0, max(canon.strength, dup.strength) + 0.05)
            new_last = max(canon.last_accessed, dup.last_accessed)

            self.store.update_episode_fields(
                canon.id,
                access_count=new_access,
                strength=new_strength,
                last_accessed=new_last,
                salience=max(canon.salience, dup.salience),
                explicitness=max(canon.explicitness, dup.explicitness),
                entities=combined_entities,
                commit=False,
            )
            self.store.update_episode_fields(
                dup.id,
                status="merged",
                consolidated_into=canon.id,
                commit=False,
            )
            merged_ids.add(dup.id)
            merged_count += 1

        self.store.commit()
        self.hot_cache.remove_ids(merged_ids)

        refresh_all_importances(self.store, t, self.config)
        surviving = self.store.list_episodes(status="active")

        promoted_episodes = 0
        promoted_relations = 0
        for ep in surviving:
            if ep.importance >= self.config.promotion_threshold:
                extracted = extract_entities_and_relations(ep.content)
                for src, rel, dst in extracted.relations:
                    self.store.upsert_relation(
                        src=src,
                        rel=rel,
                        dst=dst,
                        weight=1.0,
                        confidence=ep.importance,
                        source_episode_id=ep.id,
                        timestamp=t,
                        commit=False,
                    )
                    promoted_relations += 1
                if not ep.promoted:
                    self.store.update_episode_fields(ep.id, promoted=True, commit=False)
                promoted_episodes += 1

        self.store.commit()
        for ep in surviving:
            self.hot_cache.update(ep)

        return ConsolidationStats(
            before_active=before_active,
            after_active=len(surviving),
            merged_duplicates=merged_count,
            promoted_episodes=promoted_episodes,
            promoted_relations=promoted_relations,
        )

    def _query_entities(self, query: str) -> list[str]:
        extracted = extract_entities_and_relations(query)
        seeds = [name for name, _ in extracted.entities]
        for tok in tokenize(query):
            if tok not in seeds:
                row = self.store.conn.execute("SELECT name FROM entities WHERE name = ?", (tok,)).fetchone()
                if row is not None:
                    seeds.append(tok)
        return seeds

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        now: float | None = None,
        weights: RetrievalWeights | None = None,
    ) -> RetrievalOutput:
        t = self.current_time if now is None else now
        req_k = self.config.default_top_k if k is None else max(1, k)
        w = (weights or self.config.retrieval_weights).normalized()
        weights_dict = w.as_dict()

        all_active = self.store.list_episodes(status="active")
        active_count = len(all_active)
        plan: DegradationPlan = determine_degradation_plan(active_count, req_k, self.config)

        if not self.config.enable_graceful_degradation and active_count > self.config.budget_capacity:
            # Naive budget overflow: silently keep only the newest budget_capacity episodes.
            all_active = all_active[-self.config.budget_capacity:]

        query_seeds = self._query_entities(query)
        graph_scores = self.store.graph_neighbors(query_seeds, hops=2)

        if plan.graph_only:
            items = self._retrieve_semantic_only(query, query_seeds, graph_scores, plan.k, t, w)
            return RetrievalOutput(
                query=query,
                items=items,
                degradation_level=plan.level,
                degradation_label=plan.label,
                weights_used=weights_dict,
                candidate_count=len(items),
            )

        candidates = self._select_candidates(all_active, plan, graph_scores)
        if not candidates:
            return RetrievalOutput(
                query=query,
                items=[],
                degradation_level=plan.level,
                degradation_label=plan.label,
                weights_used=weights_dict,
                candidate_count=0,
            )

        if self.embedder is not None:
            q_vec = self.embedder.embed(query)
            ep_sims = [
                cosine_similarity(q_vec, ep.embedding if ep.embedding is not None else self.embedder.embed(ep.content))
                for ep in candidates
            ]
        else:
            ep_sims = self.lexical.score_batch(query, [ep.content for ep in candidates])

        hot_ids = {e.id for e in self.hot_cache.items()}
        scored: list[tuple[float, Episode, float, float, float]] = []
        degrees = self.store.entity_degrees()
        max_deg = max(degrees.values(), default=1)

        for ep, ep_sim in zip(candidates, ep_sims):
            if graph_scores and ep.entities:
                g_hits = [
                    graph_scores[ent] * (0.4 + 0.6 / max(1.0, (degrees.get(ent, 1) ** 0.4)))
                    for ent in ep.entities
                    if ent in graph_scores
                ]
                if g_hits:
                    seed_cov = len(set(query_seeds) & set(ep.entities)) / max(1, len(query_seeds))
                    g_score = min(1.0, 0.6 * max(g_hits) + 0.4 * seed_cov)
                else:
                    g_score = 0.0
            else:
                g_score = 0.0

            rec_score = compute_recency_score(ep.last_accessed, t, self.config.recency_half_life_days)
            raw_combined = w.episodic * ep_sim + w.graph * g_score + w.recency * rec_score
            # Strength modulates retrieval ranking so suppressed/decayed memories fall behind active ones.
            final_score = raw_combined * (0.35 + 0.65 * ep.strength)
            scored.append((final_score, ep, ep_sim, g_score, rec_score))

        scored.sort(key=lambda row: row[1].id)
        scored.sort(key=lambda row: row[0], reverse=True)
        top = scored[:plan.k]

        results: list[RetrievedItem] = []

        for final_score, ep, ep_sim, g_score, rec_score in top:
            source = "hot_cache" if ep.id in hot_ids else "episodic"
            if self.config.enable_reconsolidation:
                new_access = ep.access_count + 1
                new_strength = min(1.0, ep.strength + self.config.reconsolidation_boost * (1.0 - 0.5 * ep.strength))
                ep.access_count = new_access
                ep.last_accessed = t
                ep.strength = new_strength
                ep.importance = score_importance(ep, t, degrees, max_deg, self.config)
                self.store.update_episode_fields(
                    ep.id,
                    strength=new_strength,
                    last_accessed=t,
                    access_count=new_access,
                    importance=ep.importance,
                    commit=False,
                )
                self.hot_cache.update(ep)

            results.append(
                RetrievedItem(
                    episode_id=ep.id,
                    content=ep.content,
                    score=round(final_score, 6),
                    episodic_score=round(ep_sim, 6),
                    graph_score=round(g_score, 6),
                    recency_score=round(rec_score, 6),
                    strength=round(ep.strength, 6),
                    source=source,
                    entities=list(ep.entities),
                )
            )

        if self.config.enable_reconsolidation and top:
            self.store.commit()

        return RetrievalOutput(
            query=query,
            items=results,
            degradation_level=plan.level,
            degradation_label=plan.label,
            weights_used=weights_dict,
            candidate_count=len(candidates),
        )

    def _select_candidates(
        self,
        all_active: list[Episode],
        plan: DegradationPlan,
        graph_scores: dict[str, float],
    ) -> list[Episode]:
        if plan.candidate_mode == "all":
            if plan.min_strength <= 0.0:
                return all_active
            return [ep for ep in all_active if ep.strength >= plan.min_strength]

        if plan.candidate_mode == "promoted_or_recent":
            recent_cutoff = max(0, len(all_active) - max(10, self.config.budget_capacity // 2))
            recent_ids = {ep.id for ep in all_active[recent_cutoff:]}
            return [
                ep for ep in all_active
                if (ep.promoted or ep.id in recent_ids) and ep.strength >= plan.min_strength
            ]

        if plan.candidate_mode == "graph_linked":
            if not graph_scores:
                return []
            linked = self.store.episodes_for_entities(list(graph_scores.keys()), status="active")
            recent_cutoff = max(0, len(all_active) - max(10, self.config.budget_capacity // 2))
            recent_ids = {ep.id for ep in all_active[recent_cutoff:]}
            return [
                ep for ep in all_active
                if ep.id in linked and (ep.promoted or ep.id in recent_ids) and ep.strength >= plan.min_strength
            ]

        return all_active

    def _retrieve_semantic_only(
        self,
        query: str,
        query_seeds: list[str],
        graph_scores: dict[str, float],
        k: int,
        now: float,
        w: RetrievalWeights,
    ) -> list[RetrievedItem]:
        entities = list(graph_scores.keys()) if graph_scores else query_seeds
        # Fetch relations directly touching query seeds first so hub neighbors cannot crowd them out.
        seed_rels = self.store.relations_for_entities(query_seeds, limit=max(100, k * 25))
        other_ents = [e for e in entities if e not in set(query_seeds)]
        rels = seed_rels if seed_rels else self.store.relations_for_entities(other_ents, limit=max(100, k * 25))
        if not rels:
            return []

        grouped: dict[str, list] = {}
        for r in rels:
            grouped.setdefault(r.src, []).append(r)

        docs: list[tuple[str, list, list[str], float, float]] = []
        for src, src_rels in grouped.items():
            clauses = [f"{r.rel.replace('_', ' ')} {r.dst}" for r in src_rels]
            text = f"{src}: " + "; ".join(clauses)
            ents = list(dict.fromkeys([src, *[r.dst for r in src_rels]]))
            conf = max(r.confidence for r in src_rels)
            updated = max(r.updated_at for r in src_rels)
            docs.append((text, src_rels, ents, conf, updated))

        lex_scores = self.lexical.score_batch(query, [d[0] for d in docs])
        ranked: list[tuple[float, str, float, float, float, float, list[str]]] = []

        for (text, _, ents, conf, updated), lex_s in zip(docs, lex_scores):
            g_s = max((graph_scores.get(e, 0.0) for e in ents), default=0.0)
            rec_s = compute_recency_score(updated, now, self.config.recency_half_life_days)
            comb = (w.episodic * lex_s + w.graph * g_s + w.recency * rec_s) * (0.4 + 0.6 * conf)
            ranked.append((comb, text, lex_s, g_s, rec_s, conf, ents))

        ranked.sort(key=lambda row: row[1])
        ranked.sort(key=lambda row: row[0], reverse=True)
        return [
            RetrievedItem(
                episode_id=None,
                content=text,
                score=round(comb, 6),
                episodic_score=round(lex_s, 6),
                graph_score=round(g_s, 6),
                recency_score=round(rec_s, 6),
                strength=round(conf, 6),
                source="semantic_graph",
                entities=ents,
            )
            for comb, text, lex_s, g_s, rec_s, conf, ents in ranked[:k]
        ]
