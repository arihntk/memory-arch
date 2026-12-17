from dataclasses import dataclass, field
import re
from typing import Sequence

from memory_arch.lexical import LexicalScorer, tokenize
from memory_arch.locomo import SPAN_STOP
from memory_arch.locomo import MemoryBackend, RetrievedMemory, Turn


@dataclass
class Segment:
    id: int
    session: int
    session_date: str
    turns: list[Turn] = field(default_factory=list)

    @property
    def dia_ids(self) -> tuple[str, ...]:
        return tuple(turn.dia_id for turn in self.turns if turn.dia_id)

    @property
    def speakers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(turn.speaker for turn in self.turns if turn.speaker))

    def text(self) -> str:
        lines = []
        for turn in self.turns:
            line = f"{turn.speaker}: {turn.text}"
            if turn.caption:
                line += f" Image: {turn.caption}"
            lines.append(line)
        return " ".join(lines)


class Segmenter:
    def __init__(self, max_turns: int = 8, min_similarity: float = 0.0) -> None:
        self.max_turns = max(1, max_turns)
        self.min_similarity = min_similarity
        self._scorer = LexicalScorer()

    def segment(self, turns: Sequence[Turn]) -> list[Segment]:
        segments: list[Segment] = []
        current: Segment | None = None
        for turn in turns:
            if current is None:
                current = Segment(id=len(segments), session=turn.session, session_date=turn.session_date)
            elif turn.session != current.session or len(current.turns) >= self.max_turns:
                segments.append(current)
                current = Segment(id=len(segments), session=turn.session, session_date=turn.session_date)
            elif current.turns:
                similarity = self._scorer.similarity(current.turns[-1].text, turn.text)
                if similarity < self.min_similarity:
                    segments.append(current)
                    current = Segment(id=len(segments), session=turn.session, session_date=turn.session_date)
            current.turns.append(turn)
        if current is not None and current.turns:
            segments.append(current)
        return segments


class XMemorySystem:
    name = "xmemory"

    def __init__(self, max_turns: int = 8, min_similarity: float = 0.0) -> None:
        self.segmenter = Segmenter(max_turns=max_turns, min_similarity=min_similarity)
        self.scorer = LexicalScorer()
        self.decoupler = Decoupler()
        self.turns: list[Turn] = []
        self.segments: list[Segment] = []
        self.units: list[EvidenceUnit] = []
        self.hierarchy = Hierarchy()
        self.themes: list[Theme] = []
        self._built = False

    def ingest(self, turn: Turn) -> None:
        self.turns.append(turn)
        self._built = False

    def _build(self) -> None:
        if self._built:
            return
        self.segments = self.segmenter.segment(self.turns)
        self.units = self.decoupler.decouple(self.segments)
        self.themes = self.hierarchy.build(self.units)
        self._built = True

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]:
        self._build()
        if not self.units:
            return []
        texts = [unit.text for unit in self.units]
        scores = self.scorer.score_batch(question, texts)
        order = sorted(range(len(self.units)), key=lambda i: (-scores[i], self.units[i].id))
        results: list[RetrievedMemory] = []
        for index in order[: max(1, k)]:
            unit = self.units[index]
            results.append(
                RetrievedMemory(
                    text=unit.text,
                    dia_ids=unit.dia_ids,
                    session_date=unit.session_date,
                    speaker=unit.speaker,
                    score=round(scores[index], 6),
                )
            )
        return results

    def close(self) -> None:
        self.turns = []
        self.segments = []
        self._built = False


@dataclass
class EvidenceUnit:
    id: int
    segment_id: int
    text: str
    speaker: str
    session_date: str
    dia_ids: tuple[str, ...]
    context: str


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
ACK_RE = re.compile(r"^(?:yeah|yes|no|ok|okay|oh|wow|haha|lol|thanks|thank you|sure|right|cool|nice|great|exactly|true|indeed|absolutely)\b", re.I)


class Decoupler:
    def __init__(self, min_chars: int = 24, max_chars: int = 400) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars

    def decouple(self, segments: Sequence[Segment]) -> list[EvidenceUnit]:
        units: list[EvidenceUnit] = []
        for segment in segments:
            context = segment.text()
            for turn in segment.turns:
                for sentence in SENTENCE_RE.split(turn.text):
                    text = sentence.strip(" ,")
                    if len(text) < self.min_chars or len(text) > self.max_chars:
                        continue
                    if text.endswith("?"):
                        continue
                    if ACK_RE.match(text):
                        continue
                    units.append(
                        EvidenceUnit(
                            id=len(units),
                            segment_id=segment.id,
                            text=text,
                            speaker=turn.speaker,
                            session_date=turn.session_date,
                            dia_ids=(turn.dia_id,) if turn.dia_id else (),
                            context=context,
                        )
                    )
        return units


@dataclass
class Theme:
    id: int
    label: str
    unit_ids: list[int] = field(default_factory=list)


KEY_RE = re.compile(r"\b[A-Z]{2,6}-\d+\b|\b[A-Z][a-z]{2,15}\b")


class Hierarchy:
    def __init__(self, min_units: int = 2) -> None:
        self.min_units = min_units

    def build(self, units: Sequence[EvidenceUnit]) -> list[Theme]:
        buckets: dict[str, list[int]] = {}
        leftovers: dict[int, list[int]] = {}
        for unit in units:
            keys = [k for k in KEY_RE.findall(unit.text[1:]) if k.lower() not in SPAN_STOP and len(k) > 2]
            if keys:
                buckets.setdefault(keys[0].lower(), []).append(unit.id)
            else:
                leftovers.setdefault(unit.segment_id, []).append(unit.id)
        themes: list[Theme] = []
        for label in sorted(buckets):
            members = buckets[label]
            if len(members) < self.min_units:
                leftovers.setdefault(-1, []).extend(members)
                continue
            themes.append(Theme(id=len(themes), label=label, unit_ids=sorted(members)))
        for segment_id in sorted(leftovers):
            themes.append(Theme(id=len(themes), label=f"misc {segment_id}", unit_ids=sorted(leftovers[segment_id])))
        return themes
