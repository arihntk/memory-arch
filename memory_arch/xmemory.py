from dataclasses import dataclass, field
from typing import Sequence

from memory_arch.lexical import LexicalScorer, tokenize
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
        self.turns: list[Turn] = []
        self.segments: list[Segment] = []
        self._built = False

    def ingest(self, turn: Turn) -> None:
        self.turns.append(turn)
        self._built = False

    def _build(self) -> None:
        if self._built:
            return
        self.segments = self.segmenter.segment(self.turns)
        self._built = True

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]:
        self._build()
        if not self.segments:
            return []
        texts = [segment.text() for segment in self.segments]
        scores = self.scorer.score_batch(question, texts)
        order = sorted(range(len(self.segments)), key=lambda i: (-scores[i], self.segments[i].id))
        results: list[RetrievedMemory] = []
        for index in order[: max(1, k)]:
            segment = self.segments[index]
            results.append(
                RetrievedMemory(
                    text=texts[index],
                    dia_ids=segment.dia_ids,
                    session_date=segment.session_date,
                    speaker=", ".join(segment.speakers),
                    score=round(scores[index], 6),
                )
            )
        return results

    def close(self) -> None:
        self.turns = []
        self.segments = []
        self._built = False
