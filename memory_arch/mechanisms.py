from dataclasses import dataclass
import math
import re

from memory_arch.config import ImportanceWeights, MemoryConfig
from memory_arch.lexical import extract_identifiers, tokenize
from memory_arch.storage import Episode, SQLiteStore


TICKET_RE = re.compile(r"\b[A-Z]{2,6}-\d+\b")
VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)+\b")
ERROR_RE = re.compile(r"\b(?:ERR[-_A-Z0-9]+|OOM|50[0-9]|40[0-9]|timeout|deadlock|crash|panic)\b", re.IGNORECASE)
COMPONENT_RE = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")
PERSON_RE = re.compile(r"(?<![A-Z0-9-])\b[A-Z][a-z]{2,14}\b")

PERSON_STOP = frozenset({
    "Ticket", "Update", "Issue", "Bug", "Alert", "Incident", "Error", "Status",
    "Note", "Summary", "Release", "Deploy", "Fix", "Fixed", "Resolved", "Closed",
    "Reopened", "Blocked", "Pending", "Root", "Cause", "Assigned", "Owner",
    "Moved", "Merged", "Opened", "Verified", "Check", "Checking", "Today",
    "Yesterday", "Tomorrow", "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Team", "Service", "System", "Client", "Server", "Database",
    "Queue", "Cache", "Memory", "Latency", "Timeout", "Critical", "Urgent",
    "High", "Medium", "Low", "Still", "Also", "Just", "Maybe", "Probably",
})

STATUS_WORDS = frozenset({
    "resolved", "fixed", "closed", "reopened", "blocked", "mitigated",
    "investigating", "verified", "open", "rolled_back", "deployed",
})

HIGH_SALIENCE_TERMS = frozenset({
    "critical", "outage", "urgent", "incident", "sev1", "sev0", "p0", "p1",
    "regression", "crash", "oom", "deadlock", "breach", "corrupt", "broken",
    "blocker", "escalated", "failover", "rollback",
})

LOW_SALIENCE_TERMS = frozenset({
    "maybe", "probably", "guess", "coffee", "lunch", "chat", "fyi", "ping",
    "later", "soon", "idle", "chatter", "standup", "random",
})

EXPLICIT_MARKERS = (
    "fixed in", "resolved in", "assigned to", "owned by", "root cause",
    "caused by", "blocks", "depends on", "status:", "status is", "merged in",
    "deployed to", "rolled back", "reassigned to", "verified by",
)


@dataclass
class ExtractedEntities:
    entities: list[tuple[str, str]]
    relations: list[tuple[str, str, str]]


@dataclass
class DegradationPlan:
    level: int
    label: str
    k: int
    min_strength: float
    candidate_mode: str
    graph_only: bool


def extract_entities_and_relations(text: str) -> ExtractedEntities:
    entities: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_ent(name: str, kind: str) -> None:
        key = name.strip().lower()
        if not key or key in seen:
            return
        seen.add(key)
        entities.append((key, kind))

    tickets = [m.group(0).lower() for m in TICKET_RE.finditer(text)]
    for t in tickets:
        add_ent(t, "ticket")

    components = [m.group(0).lower() for m in COMPONENT_RE.finditer(text) if not TICKET_RE.fullmatch(m.group(0).upper())]
    for c in components:
        add_ent(c, "component")

    versions = [m.group(0).lower() for m in VERSION_RE.finditer(text)]
    for v in versions:
        add_ent(v, "version")

    errors = [m.group(0).lower() for m in ERROR_RE.finditer(text)]
    for e in errors:
        add_ent(e, "error")

    persons: list[str] = []
    for m in PERSON_RE.finditer(text):
        word = m.group(0)
        if word in PERSON_STOP:
            continue
        persons.append(word.lower())
        add_ent(word.lower(), "person")

    lower = text.lower()
    statuses: list[str] = []
    for st in STATUS_WORDS:
        if re.search(rf"\b{re.escape(st)}\b", lower):
            statuses.append(st)

    if not entities:
        for tok in tokenize(text)[:4]:
            add_ent(tok, "concept")

    relations: list[tuple[str, str, str]] = []
    primary = tickets[0] if tickets else (components[0] if components else None)
    if primary:
        for comp in components:
            if comp != primary:
                relations.append((primary, "affects", comp))
        for p in persons:
            if "assigned to " + p in lower or "owned by " + p in lower or p + " fixed" in lower or p + " resolved" in lower or p + " owns" in lower:
                relations.append((primary, "owned_by", p))
            else:
                relations.append((primary, "mentions_person", p))
        for v in versions:
            relations.append((primary, "in_version", v))
        for err in errors:
            relations.append((primary, "caused_by", err))
        for st in statuses:
            relations.append((primary, "status_is", st))
    if len(components) >= 2:
        relations.append((components[0], "related_to", components[1]))

    return ExtractedEntities(entities=entities, relations=relations)


def estimate_salience(text: str, explicit_salience: float | None = None) -> float:
    if explicit_salience is not None:
        return max(0.0, min(1.0, explicit_salience))
    lower = text.lower()
    score = 0.42
    for term in HIGH_SALIENCE_TERMS:
        if term in lower:
            score += 0.14
    for term in LOW_SALIENCE_TERMS:
        if term in lower:
            score -= 0.12
    if "!" in text:
        score += 0.10
    return max(0.05, min(1.0, score))


def estimate_explicitness(text: str, entities: list[str]) -> float:
    lower = text.lower()
    score = 0.25
    if extract_identifiers(text):
        score += 0.28
    if any(m in lower for m in EXPLICIT_MARKERS):
        score += 0.25
    if len(entities) >= 2:
        score += 0.15
    if any(ch.isdigit() for ch in text):
        score += 0.08
    if any(w in lower for w in ("maybe", "probably", "might", "unsure", "guess")):
        score -= 0.22
    return max(0.05, min(1.0, score))


def sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def compute_maturation(age_days: float, access_count: int, config: MemoryConfig) -> float:
    z = (
        0.25 * (max(0.0, age_days) - config.sigmoid_time_midpoint)
        + 1.15 * (max(1, access_count) - config.sigmoid_access_midpoint)
    )
    return sigmoid(z)


def compute_recency_score(timestamp: float, now: float, half_life_days: float) -> float:
    age = max(0.0, now - timestamp)
    hl = max(0.1, half_life_days)
    return math.exp(-math.log(2.0) * age / hl)


def compute_importance_factors(
    episode: Episode,
    now: float,
    degrees: dict[str, int],
    max_degree: int,
    config: MemoryConfig,
) -> dict[str, float]:
    recency = compute_recency_score(episode.last_accessed, now, config.recency_half_life_days)
    frequency = min(1.0, math.log1p(episode.access_count) / math.log1p(10.0))
    if episode.entities and max_degree > 0:
        ep_deg = max(degrees.get(e, 0) for e in episode.entities)
        centrality = min(1.0, ep_deg / max_degree)
    else:
        centrality = 0.0
    return {
        "recency": recency,
        "frequency": frequency,
        "centrality": centrality,
        "salience": episode.salience,
        "explicitness": episode.explicitness,
    }


def score_importance(
    episode: Episode,
    now: float,
    degrees: dict[str, int],
    max_degree: int,
    config: MemoryConfig,
) -> float:
    mode = config.importance_mode
    factors = compute_importance_factors(episode, now, degrees, max_degree, config)
    if mode == "recency":
        return max(0.0, min(1.0, factors["recency"]))
    if mode == "frequency":
        return max(0.0, min(1.0, factors["frequency"]))
    if mode == "uniform":
        return 0.5
    w: ImportanceWeights = config.importance_weights.normalized()
    return max(
        0.0,
        min(
            1.0,
            w.recency * factors["recency"]
            + w.frequency * factors["frequency"]
            + w.centrality * factors["centrality"]
            + w.salience * factors["salience"]
            + w.explicitness * factors["explicitness"],
        ),
    )


def apply_passive_decay_to_episode(
    episode: Episode,
    elapsed_days: float,
    now: float,
    config: MemoryConfig,
) -> float:
    if elapsed_days <= 0.0:
        return episode.strength
    if config.enable_sigmoid_maturation:
        age_days = max(0.0, now - episode.timestamp)
        maturation = compute_maturation(age_days, episode.access_count, config)
        # Matured engrams retain up to ~90% decay resistance; young ones decay steeply.
        eff_rate = config.passive_decay_rate * (1.0 - 0.88 * maturation)
        new_strength = episode.strength * math.exp(-eff_rate * elapsed_days)
        return max(0.02, min(1.0, new_strength))
    new_strength = episode.strength - config.linear_decay_rate * elapsed_days
    return max(0.02, min(1.0, new_strength))


def determine_degradation_plan(
    active_count: int,
    requested_k: int,
    config: MemoryConfig,
) -> DegradationPlan:
    if not config.enable_graceful_degradation:
        return DegradationPlan(
            level=1,
            label="disabled",
            k=max(1, requested_k),
            min_strength=0.0,
            candidate_mode="all",
            graph_only=False,
        )

    budget = max(1, config.budget_capacity)
    ratio = active_count / budget
    base_k = max(1, requested_k)
    min_s = config.min_strength_threshold

    if ratio <= 0.60:
        return DegradationPlan(1, "full", base_k, 0.0, "all", False)
    if ratio <= 0.85:
        return DegradationPlan(2, "fewer_results", max(1, math.ceil(base_k * 0.8)), 0.0, "all", False)
    if ratio <= 1.05:
        return DegradationPlan(3, "strength_pruned", max(1, math.ceil(base_k * 0.6)), min_s, "all", False)
    if ratio <= 1.40:
        return DegradationPlan(4, "coarser_recall", max(1, math.ceil(base_k * 0.5)), min_s * 1.25, "promoted_or_recent", False)
    if ratio <= 1.85:
        return DegradationPlan(5, "graph_linked_only", max(1, math.ceil(base_k * 0.4)), min_s, "graph_linked", False)
    return DegradationPlan(6, "semantic_graph_only", max(1, math.ceil(base_k * 0.25)), 0.0, "semantic_only", True)


def refresh_all_importances(store: SQLiteStore, now: float, config: MemoryConfig) -> None:
    degrees = store.entity_degrees()
    max_deg = max(degrees.values(), default=1)
    for ep in store.list_episodes(status="active"):
        imp = score_importance(ep, now, degrees, max_deg, config)
        store.update_episode_fields(ep.id, importance=imp, commit=False)
    store.commit()
