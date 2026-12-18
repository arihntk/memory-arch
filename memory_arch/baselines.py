from dataclasses import dataclass, field
import re

from memory_arch.lexical import LexicalScorer, extract_identifiers, tokenize
from memory_arch.locomo import MemoryBackend, RetrievedMemory, Turn

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
NAME_RE = re.compile(r"\b[A-Z][a-z]{2,15}(?:\s+[A-Z][a-z]{2,15})?\b")
VERB_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|lives?|lived|works?|worked|likes?|loves?|wants?|"
    r"plans?|went|goes|moved|bought|got|started|joined|studies|studied|adopted|adopts|"
    r"visited|met|said|told|feels?|felt|needs?|needed|runs?|ran)\b",
    re.I,
)
NEGATION_RE = re.compile(r"\b(not|never|no longer|isn't|wasn't|aren't|weren't|doesn't|didn't|don't)\b", re.I)
STOP_ENTITY = frozenset(
    "the a an and but or so if then this that these those my your his her their our its me us them him we "
    "you they he she there here what when where who why how because about from with for to in on at by as "
    "of not can could would should will may might must do does did is are was were have has had i "
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july "
    "august september october november december oh wow yeah yes no ok okay well sure thanks thank good "
    "great really just like maybe probably actually also still now".split()
)


@dataclass
class Fact:
    id: int
    text: str
    subject: str
    dia_ids: tuple[str, ...]
    session_date: str
    speaker: str
    timestamp: float
    status: str = "active"
    superseded_by: int | None = None
    sources: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Edge:
    id: int
    src: str
    relation: str
    dst: str
    dia_ids: tuple[str, ...]
    session_date: str
    valid_from: float
    valid_to: float | None = None
    text: str = ""


def _facts_from_turn(turn: Turn) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for sentence in SENTENCE_RE.split(turn.text):
        sentence = sentence.strip(" ,")
        if len(sentence) < 18 or sentence.endswith("?"):
            continue
        names = [n for n in NAME_RE.findall(sentence) if n.lower() not in STOP_ENTITY]
        subject = names[0].lower() if names else turn.speaker.lower()
        out.append((subject, sentence))
    return out


class Mem0StyleSystem:
    name = "mem0_style"

    def __init__(self, noop_above: float = 0.8, update_above: float = 0.45, recency_weight: float = 0.25) -> None:
        self.scorer = LexicalScorer()
        self.noop_above = noop_above
        self.update_above = update_above
        self.recency_weight = recency_weight
        self.facts: list[Fact] = []
        self._index: dict[str, set[int]] = {}

    def ingest(self, turn: Turn) -> None:
        for subject, sentence in _facts_from_turn(turn):
            best: Fact | None = None
            best_score = 0.0
            candidates: set[int] = set()
            for term in set(tokenize(sentence)):
                candidates |= self._index.get(term, set())
            for fact_id in sorted(candidates)[:200]:
                fact = self.facts[fact_id]
                if fact.status != "active":
                    continue
                score = self.scorer.similarity(fact.text, sentence)
                if score > best_score:
                    best_score = score
                    best = fact
            if best is not None and best_score >= self.noop_above:
                self._absorb(best, turn)
                continue
            if best is not None and best_score >= self.update_above and best.subject == subject:
                contradiction = bool(NEGATION_RE.search(best.text)) != bool(NEGATION_RE.search(sentence))
                if contradiction:
                    best.status = "superseded"
                    best.superseded_by = len(self.facts)
                else:
                    best.text = sentence
                    best.session_date = turn.session_date
                    best.timestamp = turn.timestamp
                    self._absorb(best, turn)
                    continue
            fact_id = len(self.facts)
            self.facts.append(
                Fact(
                    id=fact_id,
                    text=sentence,
                    subject=subject,
                    dia_ids=(turn.dia_id,) if turn.dia_id else (),
                    session_date=turn.session_date,
                    speaker=turn.speaker,
                    timestamp=turn.timestamp,
                    sources=[(turn.dia_id, turn.text)] if turn.dia_id else [],
                )
            )
            for term in set(tokenize(sentence)):
                self._index.setdefault(term, set()).add(fact_id)

    def _absorb(self, fact: Fact, turn: Turn) -> None:
        if turn.dia_id and all(dia != turn.dia_id for dia, _text in fact.sources):
            fact.sources.append((turn.dia_id, turn.text))
        fact.dia_ids = tuple(dict.fromkeys(dia for dia, _text in fact.sources))

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]:
        active = [fact for fact in self.facts if fact.status == "active"]
        if not active:
            return []
        texts = [fact.text for fact in active]
        scores = self.scorer.score_batch(question, texts)
        span = (max(f.timestamp for f in active) - min(f.timestamp for f in active)) or 1.0
        ranked = []
        for fact, score in zip(active, scores):
            recency = (fact.timestamp - min(f.timestamp for f in active)) / span
            ranked.append((score + self.recency_weight * recency, fact.id, fact, score))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        return [
            RetrievedMemory(
                text=fact.text,
                dia_ids=fact.dia_ids,
                session_date=fact.session_date,
                speaker=fact.speaker,
                score=round(score, 6),
            )
            for _total, _id, fact, score in ranked[: max(1, k)]
        ]

    def close(self) -> None:
        self.facts = []
        self._index = {}


class ZepStyleSystem:
    name = "zep_style"

    def __init__(self) -> None:
        self.scorer = LexicalScorer()
        self.edges: list[Edge] = []

    def ingest(self, turn: Turn) -> None:
        for sentence in SENTENCE_RE.split(turn.text):
            sentence = sentence.strip(" ,")
            if len(sentence) < 18 or sentence.endswith("?"):
                continue
            names = [n for n in NAME_RE.findall(sentence) if n.lower() not in STOP_ENTITY]
            verb = VERB_RE.search(sentence)
            if not names or not verb:
                continue
            src = names[0]
            dst = names[1] if len(names) > 1 else sentence[verb.end():].strip(" ,.")[:60]
            if not dst:
                continue
            relation = verb.group(0).lower()
            for edge in self.edges:
                if edge.valid_to is None and edge.src.lower() == src.lower() and edge.relation == relation and edge.dst.lower() != dst.lower():
                    edge.valid_to = turn.timestamp
            self.edges.append(
                Edge(
                    id=len(self.edges),
                    src=src,
                    relation=relation,
                    dst=dst,
                    dia_ids=(turn.dia_id,) if turn.dia_id else (),
                    session_date=turn.session_date,
                    valid_from=turn.timestamp,
                    text=f"{src} {relation} {dst}",
                )
            )

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]:
        if not self.edges:
            return []
        question_entities = {e.lower() for e in extract_identifiers(question)}
        question_entities |= {w.lower() for w in tokenize(question) if w not in STOP_ENTITY}
        texts = [edge.text for edge in self.edges]
        scores = self.scorer.score_batch(question, texts)
        ranked = []
        for edge, score in zip(self.edges, scores):
            touch = 0.0
            if edge.src.lower() in question_entities:
                touch += 1.0
            if edge.dst.lower() in question_entities:
                touch += 0.5
            current = 1.0 if edge.valid_to is None else 0.6
            ranked.append((score + 0.4 * touch, current, edge.id, edge, score))
        ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
        return [
            RetrievedMemory(
                text=edge.text,
                dia_ids=edge.dia_ids,
                session_date=edge.session_date,
                score=round(score, 6),
            )
            for _total, _cur, _id, edge, score in ranked[: max(1, k)]
        ]

    def close(self) -> None:
        self.edges = []
