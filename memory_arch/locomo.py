from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import string
import time
from typing import Protocol

from memory_arch.config import MemoryConfig, RetrievalWeights
from memory_arch.lexical import tokenize
from memory_arch.pipeline import MemorySystem


DEFAULT_DATA = Path("data/locomo10.json")
DEFAULT_OUTPUT = Path("results/locomo.md")
DEFAULT_K = 5
REFUSAL = "no information available"

CATEGORY_NAMES = {
    1: "Multi hop",
    2: "Temporal",
    3: "Open domain",
    4: "Single hop",
    5: "Adversarial",
}

MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
WEEKDAYS = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"

DATE_PATTERNS = (
    re.compile(
        rf"\b(?:the\s+)?(?:{WEEKDAYS}\s+)?(?:week|day|month|year)?\s*(?:before|after)\s+"
        rf"\d{{1,2}}\s+{MONTHS}(?:\s+\d{{4}})?\b",
        re.I,
    ),
    re.compile(rf"\b\d{{1,2}}\s+{MONTHS}(?:,?\s+\d{{4}})?\b", re.I),
    re.compile(rf"\b{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.I),
    re.compile(rf"\b{MONTHS}\s+\d{{4}}\b", re.I),
    re.compile(r"\b(?:19|20)\d{2}\b"),
)
RELATIVE_DATE_RE = re.compile(
    r"\b(?:yesterday|today|tomorrow|"
    r"(?:last|next|this)\s+(?:weekend|week|month|year|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
    re.I,
)
NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:st|nd|rd|th)?(?:\s+(?:years?|months?|weeks?|days?|hours?|"
    r"minutes?|times?|kids?|children|people|dollars?|miles?|books?|sessions?))?\b",
    re.I,
)
NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9'’+.-]*(?:\s+[A-Z][A-Za-z0-9'’+.-]*)*\b")
CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|\s+[—–-]\s+|\s+(?=(?:and|but|so|because|which|who|when|while|if)\b)",
    re.I,
)
FILLER_RE = re.compile(
    r"^(?:(?:i'm|i've|i'd|i'll|i|we're|we've|we|you're|you|he|she|it|they|"
    r"my|our|your|their|his|her|its|the|a|an|and|but|or|so|well|oh|yeah|yes|no|"
    r"actually|really|just|like|maybe|probably|also|still|then|now|there|here|"
    r"this|that|these|those|to|of|for|with|about)\b[\s,]*)+",
    re.I,
)
VERB_RE = re.compile(
    r"^(?:(?:researching|studying|pursuing|working|planning|going|thinking|considering|"
    r"interested\s+in|keen\s+on|dream(?:ing)?\s+of|hop(?:e|ing)|want(?:ing)?|love|enjoy|"
    r"started|signed\s+up\s+for|went|visited|met|had|have|has|is|are|was|were|do|does|did|"
    r"can|could|would|will|should|might|may|must|needs|need|likes|like|reading|read|"
    r"moved|move|comes?\s+from|gift\s+from)\b[\s,]*)+",
    re.I,
)
TOKEN_COUNT_RE = re.compile(r"\w+|[^\w\s]")
COMMON_CAPS = frozenset(
    {
        "i", "i'm", "i've", "i'd", "i'll", "we", "we're", "we've", "you", "you're",
        "he", "she", "it", "they", "the", "a", "an", "and", "but", "or", "so", "if",
        "then", "than", "that", "this", "these", "those", "my", "your", "his", "her",
        "their", "our", "its", "me", "us", "them", "him", "hey", "hi", "hello", "oh",
        "wow", "yeah", "yes", "no", "ok", "okay", "well", "sure", "thanks", "thank",
        "good", "great", "really", "just", "like", "maybe", "probably", "actually",
        "also", "still", "now", "there", "here", "what", "when", "where", "who", "why",
        "how", "because", "about", "from", "with", "for", "to", "in", "on", "at", "by",
        "as", "of", "not", "can", "could", "would", "should", "will", "may", "might",
        "must", "do", "does", "did", "is", "are", "was", "were", "have", "has", "had",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    }
)


@dataclass
class Turn:
    dia_id: str
    speaker: str
    text: str
    session: int
    session_date: str
    timestamp: float
    caption: str = ""


@dataclass
class QAItem:
    question: str
    answer: str | None
    evidence: tuple[str, ...]
    category: int
    adversarial_answer: str | None = None


@dataclass
class Conversation:
    sample_id: str
    speakers: tuple[str, str]
    turns: list[Turn]
    qa: list[QAItem]


@dataclass
class RetrievedMemory:
    text: str
    dia_ids: tuple[str, ...] = ()
    session_date: str = ""
    speaker: str = ""
    caption: str = ""
    score: float = 0.0
    episode_id: int | None = None


@dataclass
class QueryScore:
    category: int
    f1: float
    em: float
    recall: float | None
    refusal: float
    distractor_f1: float
    distractor_em: float
    tokens: int
    latency_ms: float


@dataclass
class SystemScore:
    name: str
    queries: int
    main_queries: int
    f1: float
    em: float
    recall: float
    tokens_per_query: float
    ms_per_query: float
    by_category: dict[int, dict[str, float]]
    adversarial: dict[str, float]


class MemoryBackend(Protocol):
    name: str

    def ingest(self, turn: Turn) -> None: ...

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]: ...

    def close(self) -> None: ...


def parse_evidence_ids(values: Sequence[object]) -> tuple[str, ...]:
    # Some evidence fields pack several ids or use a malformed D:11:26 form.
    found: list[str] = []
    for value in values:
        text = str(value)
        for match in re.finditer(r"D(\d+):(\d+)", text, re.I):
            found.append(f"D{int(match.group(1))}:{int(match.group(2))}")
        for match in re.finditer(r"D:(\d+):(\d+)", text, re.I):
            found.append(f"D{int(match.group(1))}:{int(match.group(2))}")
    return tuple(dict.fromkeys(found))


def normalize_dia_id(value: object) -> str:
    ids = parse_evidence_ids([value])
    return ids[0] if ids else str(value).strip()


def _parse_session_date(value: str) -> datetime:
    text = str(value).strip()
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y", "%H:%M on %d %B, %Y"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    return datetime(1970, 1, 1)


def load_locomo(path: str | Path = DEFAULT_DATA) -> Iterator[Conversation]:
    with open(path, encoding="utf-8") as handle:
        samples = json.load(handle)
    for sample in samples:
        raw_conversation = sample.get("conversation", {})
        session_keys = sorted(
            (key for key in raw_conversation if re.fullmatch(r"session_\d+", key)),
            key=lambda key: int(key.split("_")[1]),
        )
        turns: list[Turn] = []
        for key in session_keys:
            session_number = int(key.split("_")[1])
            date_text = str(raw_conversation.get(f"{key}_date_time", ""))
            parsed_date = _parse_session_date(date_text).replace(tzinfo=timezone.utc)
            for raw_turn in raw_conversation.get(key, []):
                turns.append(
                    Turn(
                        dia_id=normalize_dia_id(raw_turn.get("dia_id", "")),
                        speaker=str(raw_turn.get("speaker", "")),
                        text=str(raw_turn.get("text", "")),
                        session=session_number,
                        session_date=date_text,
                        timestamp=parsed_date.timestamp(),
                        caption=str(raw_turn.get("blip_caption", "") or ""),
                    )
                )
        qa: list[QAItem] = []
        for raw_item in sample.get("qa", []):
            answer = raw_item.get("answer")
            adversarial = raw_item.get("adversarial_answer")
            qa.append(
                QAItem(
                    question=str(raw_item.get("question", "")),
                    answer=str(answer) if answer is not None else None,
                    evidence=parse_evidence_ids(raw_item.get("evidence", []) or []),
                    category=int(raw_item.get("category", 0)),
                    adversarial_answer=str(adversarial) if adversarial is not None else None,
                )
            )
        yield Conversation(
            sample_id=str(sample.get("sample_id", "")),
            speakers=(
                str(raw_conversation.get("speaker_a", "")),
                str(raw_conversation.get("speaker_b", "")),
            ),
            turns=turns,
            qa=qa,
        )


class RawRetrievalSystem:
    name = "raw_retrieval"

    def __init__(self) -> None:
        config = MemoryConfig(
            db_path=":memory:",
            budget_capacity=1_000_000,
            default_top_k=DEFAULT_K,
            enable_consolidation=False,
            enable_reconsolidation=False,
            enable_interference_forgetting=False,
            enable_graceful_degradation=False,
            retrieval_weights=RetrievalWeights(episodic=1.0, graph=0.0, recency=0.0),
        )
        self.memory = MemorySystem(config=config)
        self._turns: dict[int, Turn] = {}

    def ingest(self, turn: Turn) -> None:
        content = f"[{turn.dia_id}] {turn.speaker} ({turn.session_date}): {turn.text}"
        if turn.caption:
            content += f" Image: {turn.caption}"
        episode = self.memory.ingest(content, timestamp=turn.timestamp)
        self._turns[episode.id] = turn

    def retrieve(self, question: str, k: int) -> list[RetrievedMemory]:
        output = self.memory.retrieve(question, k=k)
        memories: list[RetrievedMemory] = []
        for item in output.items:
            turn = self._turns.get(item.episode_id) if item.episode_id is not None else None
            if turn is not None:
                memories.append(
                    RetrievedMemory(
                        text=turn.text,
                        dia_ids=(turn.dia_id,),
                        session_date=turn.session_date,
                        speaker=turn.speaker,
                        caption=turn.caption,
                        score=item.score,
                        episode_id=item.episode_id,
                    )
                )
            else:
                memories.append(
                    RetrievedMemory(
                        text=item.content,
                        dia_ids=parse_evidence_ids([item.content]),
                        score=item.score,
                        episode_id=item.episode_id,
                    )
                )
        return memories

    def close(self) -> None:
        self.memory.close()


SYSTEMS: dict[str, type] = {
    "raw_retrieval": RawRetrievalSystem,
}

SYSTEM_NAMES: tuple[str, ...] = ("raw_retrieval", "xmemory", "mem0_style", "zep_style")


def build_system(name: str) -> MemoryBackend:
    if name == "xmemory":
        from memory_arch.xmemory import XMemorySystem

        return XMemorySystem()
    if name in ("mem0_style", "zep_style"):
        from memory_arch.baselines import Mem0StyleSystem, ZepStyleSystem

        return Mem0StyleSystem() if name == "mem0_style" else ZepStyleSystem()
    if name not in SYSTEMS:
        raise ValueError(f"unknown memory system: {name}")
    return SYSTEMS[name]()


def normalize_answer(text: object) -> str:
    value = str(text).lower().replace(",", "")
    value = re.sub(r"\b(a|an|the|and)\b", " ", value)
    value = value.translate(str.maketrans("", "", string.punctuation))
    return " ".join(value.split())


def token_f1(prediction: object, ground_truth: object) -> float:
    predicted = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    if not predicted or not gold:
        return 0.0
    common = Counter(predicted) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(predicted)
    recall = same / len(gold)
    return 2.0 * precision * recall / (precision + recall)


def exact_match(prediction: object, ground_truth: object) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def evidence_recall(
    memories: Sequence[RetrievedMemory],
    evidence: Sequence[str],
    k: int | None = None,
) -> float | None:
    gold = set(evidence)
    if not gold:
        return None
    for memory in list(memories)[:k]:
        if set(memory.dia_ids) & gold:
            return 1.0
        if set(parse_evidence_ids([memory.text])) & gold:
            return 1.0
    return 0.0


def count_tokens(text: str) -> int:
    return len(TOKEN_COUNT_RE.findall(text))


def build_prompt(question: str, memories: Sequence[RetrievedMemory]) -> str:
    lines = [
        "Answer the question using only the memories below.",
        "Reply with a short answer.",
        "",
        "Memories:",
    ]
    for index, memory in enumerate(memories, 1):
        line = f"{index}. [{memory.session_date}] {memory.speaker}: {memory.text}"
        if memory.caption:
            line += f" Image: {memory.caption}"
        lines.append(line)
    lines.extend(["", f"Question: {question}", "Answer:"])
    return "\n".join(lines)


def _coerce_memory(value: RetrievedMemory | str) -> RetrievedMemory:
    if isinstance(value, RetrievedMemory):
        return value
    return RetrievedMemory(text=str(value))


def _clean(value: str) -> str:
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value.strip(" \t\n,.;:!?()[]{}\"'")


def _session_date_text(value: str) -> str:
    if not value:
        return ""
    parsed = _parse_session_date(value)
    if parsed.year == 1970:
        return ""
    return f"{parsed.day} {parsed.strftime('%B')} {parsed.year}"


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def _resolve_relative_date(phrase: str, base: datetime) -> str:
    session_text = f"{base.day} {base.strftime('%B')} {base.year}"
    if phrase == "yesterday":
        target = base - timedelta(days=1)
        return f"{target.day} {target.strftime('%B')} {target.year}"
    if phrase == "today":
        return session_text
    if phrase == "tomorrow":
        target = base + timedelta(days=1)
        return f"{target.day} {target.strftime('%B')} {target.year}"
    if phrase == "last weekend":
        return f"The weekend before {session_text}"
    if phrase == "last week":
        return f"The week before {session_text}"
    if phrase == "next week":
        return f"The week after {session_text}"
    if phrase == "this week":
        return session_text
    if phrase in ("last month", "next month", "this month"):
        delta = -1 if phrase == "last month" else (1 if phrase == "next month" else 0)
        year, month = _shift_month(base.year, base.month, delta)
        return f"{datetime(year, month, 1).strftime('%B')} {year}"
    if phrase == "last year":
        return str(base.year - 1)
    if phrase == "next year":
        return str(base.year + 1)
    if phrase == "this year":
        return str(base.year)
    match = re.fullmatch(r"(last|next|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", phrase)
    if match:
        direction = {"last": "before", "next": "after", "this": "of"}[match.group(1)]
        weekday = match.group(2).capitalize()
        return f"The {weekday} {direction} {session_text}"
    return ""


def _date_candidates(text: str, session_date: str) -> list[str]:
    candidates: list[str] = []
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            candidates.append(match.group(0))
    parsed_session = _parse_session_date(session_date) if session_date else None
    resolved_any = False
    if parsed_session is not None and parsed_session.year != 1970:
        for match in RELATIVE_DATE_RE.finditer(text):
            resolved = _resolve_relative_date(match.group(0).lower(), parsed_session)
            if resolved:
                candidates.append(resolved)
                resolved_any = True
    session_text = _session_date_text(session_date)
    if session_text:
        candidates.append(session_text)
    if not resolved_any:
        for match in RELATIVE_DATE_RE.finditer(text):
            candidates.append(match.group(0))
    seen: set[str] = set()
    output: list[str] = []
    for candidate in candidates:
        cleaned = _clean(candidate)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output


def _number_candidates(text: str) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for match in NUMBER_RE.finditer(text):
        cleaned = _clean(match.group(0))
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output


def _name_candidates(text: str) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for match in NAME_RE.finditer(text):
        cleaned = _clean(match.group(0))
        words = cleaned.split()
        while len(words) > 1 and words[0].lower() in COMMON_CAPS:
            words = words[1:]
        cleaned = " ".join(words)
        key = cleaned.lower()
        if len(cleaned) <= 1 or key in COMMON_CAPS or key in seen:
            continue
        seen.add(key)
        output.append(cleaned)
    return output


def _strip_lead(text: str) -> str:
    previous = ""
    while previous != text:
        previous = text
        text = FILLER_RE.sub("", text)
        text = VERB_RE.sub("", text)
    return text.strip()


def _short_phrase(text: str, question_terms: set[str]) -> str:
    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(text) if clause.strip()]
    if not clauses:
        return ""
    best = clauses[0]
    best_score = -1
    for clause in clauses:
        score = len(question_terms & set(tokenize(clause)))
        if score > best_score:
            best = clause
            best_score = score
    phrase = _strip_lead(best)
    phrase = re.split(
        r"\s+(?:and|but|so|because|which|who|when|while|if)\s+",
        phrase,
        maxsplit=1,
        flags=re.I,
    )[0]
    words = phrase.split()
    if len(words) > 12:
        phrase = " ".join(words[:10])
    phrase = _clean(phrase)
    if phrase:
        return phrase
    return _clean(" ".join(text.split()[:8]))


def _because_phrase(text: str, question_terms: set[str]) -> str:
    match = re.search(r"\b(?:because|since|as|cause|'cause)\s+(.+)", text, re.I)
    if not match:
        return ""
    return _short_phrase(match.group(1), question_terms)


def _wants_date(question: str) -> bool:
    return (
        question.startswith("when")
        or "what date" in question
        or "what year" in question
        or "what day" in question
    )


def _wants_number(question: str) -> bool:
    return bool(re.search(r"\bhow\s+(?:many|much|long|old|often|far)\b", question))


def _wants_person(question: str) -> bool:
    return question.startswith("who") or "whose" in question


def _wants_place(question: str) -> bool:
    return question.startswith("where")


def _wants_reason(question: str) -> bool:
    return question.startswith("why")


def _wants_yesno(question: str) -> bool:
    return bool(
        re.match(
            r"^(?:would|could|is|are|was|were|does|do|did|can|will|should|has|have|had)\b",
            question,
        )
    )


def _yesno_answer(text: str) -> str:
    if re.search(
        r"\b(?:no|not|never|wouldn't|don't|doesn't|didn't|can't|couldn't|won't|"
        r"isn't|aren't|wasn't|weren't)\b",
        text,
        re.I,
    ):
        return "No"
    if re.search(r"\b(?:yes|yeah|definitely|absolutely|sure|of course)\b", text, re.I):
        return "Yes"
    return ""


def extractive_answer(
    question: str,
    memories: Sequence[RetrievedMemory | str],
    k: int = DEFAULT_K,
) -> str:
    items = [_coerce_memory(value) for value in list(memories)[: max(1, k)]]
    if not items:
        return REFUSAL
    question_terms = set(tokenize(question))
    best = items[0]
    if question_terms:
        best_score = -1
        for memory in items:
            terms = set(tokenize(f"{memory.speaker} {memory.text} {memory.caption}"))
            score = len(question_terms & terms)
            if score > best_score:
                best = memory
                best_score = score
        if best_score <= 0:
            return REFUSAL
    text = f"{best.text} {best.caption}".strip()
    normalized_question = question.lower()
    if _wants_yesno(normalized_question):
        answer = _yesno_answer(text)
        if answer:
            return answer
    dates = _date_candidates(text, best.session_date)
    numbers = _number_candidates(text)
    names = _name_candidates(text)
    phrase = _short_phrase(text, question_terms)
    reason = _because_phrase(text, question_terms)
    if _wants_date(normalized_question):
        groups = [dates, numbers, names, [phrase]]
    elif _wants_number(normalized_question):
        groups = [numbers, dates, names, [phrase]]
    elif _wants_person(normalized_question) or _wants_place(normalized_question):
        groups = [names, [phrase], numbers, dates]
    elif _wants_reason(normalized_question):
        groups = [[reason], [phrase], names, numbers, dates]
    else:
        groups = [[phrase], names, numbers, dates]
    for group in groups:
        for candidate in group:
            cleaned = _clean(candidate)
            if cleaned:
                return cleaned
    return REFUSAL


class IdfTable:
    def __init__(self, texts: Sequence[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        total = max(1, len(texts))
        self._idf = {t: math.log((total + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    def __call__(self, term: str) -> float:
        return self._idf.get(term, 1.0)


SPAN_STOP = frozenset(
    "the a an and but or so if then this that these those my your his her their our its me us them "
    "him we you they he she there here what when where who why how because about from with for to in "
    "on at by as of not can could would should will may might must do does did is are was were have has "
    "had i".split()
)
SPAN_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\s+(?=and\b|but\b|so\b|because\b)")
SPAN_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")


def _span_answer(question: str, memories: Sequence[RetrievedMemory], k: int, idf: IdfTable) -> str:
    terms = [t for t in tokenize(question) if t not in SPAN_STOP]
    if not terms:
        return ""
    best = ""
    best_score = float("-inf")
    for rank, memory in enumerate(memories[: max(1, k)]):
        for sentence in SPAN_SPLIT_RE.split(memory.text):
            tokens = SPAN_TOKEN_RE.findall(sentence)
            if not tokens:
                continue
            present = {t.lower() for t in tokens}
            sentence_overlap = sum(idf(t) for t in terms if t in present)
            if sentence_overlap <= 0.0:
                continue
            for start in range(len(tokens)):
                for end in range(start + 1, min(start + 8, len(tokens)) + 1):
                    span = tokens[start:end]
                    lowered = [t.lower() for t in span]
                    if lowered[0] in SPAN_STOP or lowered[-1] in SPAN_STOP:
                        continue
                    covered = sum(idf(t) for t in terms if t in set(lowered))
                    if covered <= 0.0:
                        continue
                    score = covered
                    score += 0.25 * sum(idf(t) for t in set(lowered) if t not in SPAN_STOP and t not in terms)
                    score -= 0.35 * len(span)
                    score += 0.5 * sentence_overlap
                    score -= 0.6 * rank
                    if score > best_score:
                        best_score = score
                        best = " ".join(span).strip(" ,.")
    return best


def answer_question(question: str, memories: Sequence[RetrievedMemory | str], k: int, idf: IdfTable) -> str:
    items = [_coerce_memory(value) for value in list(memories)[: max(1, k)]]
    if not items:
        return REFUSAL
    kind = _question_kind(question)
    if kind in ("date", "number"):
        return extractive_answer(question, items, k)
    span = _span_answer(question, items, k, idf)
    return span or extractive_answer(question, items, k)


def _question_kind(question: str) -> str:
    q = question.lower()
    if re.search(r"\bhow many\b|\bhow much\b|\bhow old\b", q):
        return "number"
    if re.search(r"\bwhen\b|\bwhat (day|year|month|date)\b|\bhow long ago\b", q):
        return "date"
    return "other"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _recall_mean(scores: Sequence[QueryScore]) -> float:
    values = [score.recall for score in scores if score.recall is not None]
    return _mean(values)


def _score_conversation(
    system: MemoryBackend,
    conversation: Conversation,
    k: int,
) -> list[QueryScore]:
    for turn in conversation.turns:
        system.ingest(turn)
    idf_table = IdfTable([turn.text for turn in conversation.turns])
    scores: list[QueryScore] = []
    for item in conversation.qa:
        started = time.perf_counter()
        memories = system.retrieve(item.question, k)
        answer = answer_question(item.question, memories, k, idf_table)
        prompt = build_prompt(item.question, memories)
        tokens = count_tokens(prompt)
        latency_ms = (time.perf_counter() - started) * 1000.0
        recall = evidence_recall(memories, item.evidence, k)
        if item.category in (1, 2, 3, 4):
            gold = item.answer or ""
            scores.append(
                QueryScore(
                    category=item.category,
                    f1=token_f1(answer, gold),
                    em=exact_match(answer, gold),
                    recall=recall,
                    refusal=0.0,
                    distractor_f1=0.0,
                    distractor_em=0.0,
                    tokens=tokens,
                    latency_ms=latency_ms,
                )
            )
        else:
            distractor = item.adversarial_answer or ""
            scores.append(
                QueryScore(
                    category=item.category,
                    f1=0.0,
                    em=0.0,
                    recall=recall,
                    refusal=1.0 if REFUSAL in answer.lower() else 0.0,
                    distractor_f1=token_f1(answer, distractor),
                    distractor_em=exact_match(answer, distractor),
                    tokens=tokens,
                    latency_ms=latency_ms,
                )
            )
    return scores


def _aggregate(name: str, scores: Sequence[QueryScore]) -> SystemScore:
    main = [score for score in scores if score.category in (1, 2, 3, 4)]
    adversarial = [score for score in scores if score.category == 5]
    by_category: dict[int, dict[str, float]] = {}
    for category in (1, 2, 3, 4):
        rows = [score for score in scores if score.category == category]
        by_category[category] = {
            "count": float(len(rows)),
            "f1": _mean([score.f1 for score in rows]),
            "em": _mean([score.em for score in rows]),
            "recall": _recall_mean(rows),
        }
    return SystemScore(
        name=name,
        queries=len(scores),
        main_queries=len(main),
        f1=_mean([score.f1 for score in main]),
        em=_mean([score.em for score in main]),
        recall=_recall_mean(main),
        tokens_per_query=_mean([score.tokens for score in scores]),
        ms_per_query=_mean([score.latency_ms for score in scores]),
        by_category=by_category,
        adversarial={
            "count": float(len(adversarial)),
            "refusal": _mean([score.refusal for score in adversarial]),
            "recall": _recall_mean(adversarial),
            "distractor_f1": _mean([score.distractor_f1 for score in adversarial]),
            "distractor_em": _mean([score.distractor_em for score in adversarial]),
        },
    )


def _percent(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _write_report(
    path: Path,
    command: str,
    results: Sequence[SystemScore],
    k: int,
) -> None:
    main_rows = []
    category_rows = []
    adversarial_rows = []
    for result in results:
        main_rows.append(
            f"| {result.name} | {result.main_queries} | {_percent(result.recall)} | "
            f"{_percent(result.f1)} | {_percent(result.em)} | "
            f"{result.tokens_per_query:.1f} | {result.ms_per_query:.1f} |"
        )
        categories = result.by_category
        category_rows.append(
            f"| {result.name} | {_percent(categories[4]['f1'])} | "
            f"{_percent(categories[1]['f1'])} | {_percent(categories[2]['f1'])} | "
            f"{_percent(categories[3]['f1'])} |"
        )
        adversarial = result.adversarial
        adversarial_rows.append(
            f"| {result.name} | {int(adversarial['count'])} | "
            f"{_percent(adversarial['refusal'])} | {_percent(adversarial['recall'])} | "
            f"{_percent(adversarial['distractor_f1'])} | "
            f"{_percent(adversarial['distractor_em'])} |"
        )
    body = (
        f"Answers are extracted from retrieved turns by a deterministic span picker; "
        f"no language model is used. The only memory system is raw retrieval: every turn "
        f"is stored, ranking uses the lexical scorer, and there is no consolidation, decay, "
        f"or graph. Category 5 adversarial items are reported separately and are excluded "
        f"from the main average. A lexical extractor is weak on this benchmark by construction, "
        f"so read the figures as retrieval quality, not as generation quality.\n\n"
        f"Main average covers categories 1 to 4 with top k = {k}. Evidence recall is the primary number, "
        f"because it is the one that moves when the memory changes; F1 is secondary and is capped by the reader.\n\n"
        f"| System | Questions | Evidence recall@{k} | F1 | EM | Tokens per query | Latency (ms per query) |\n"
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(main_rows)
        + "\n\n"
        f"| System | Single hop F1 | Multi hop F1 | Temporal F1 | Open domain F1 |\n"
        f"| --- | ---: | ---: | ---: | ---: |\n"
        + "\n".join(category_rows)
        + "\n\n"
        f"| System | Questions | Refusal accuracy | Evidence recall@{k} | Distractor F1 | Distractor EM |\n"
        f"| --- | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(adversarial_rows)
        + "\n\n"
        "Definitions:\n"
        "- F1: token level F1 after lowercasing, article removal, and punctuation removal.\n"
        "- EM: exact match after the same normalization.\n"
        f"- Evidence recall@{k}: fraction of questions where at least one retrieved memory carries a gold evidence id.\n"
        "- Tokens per query: whitespace and punctuation token count of the exact prompt sent to a model.\n"
        "- Latency: wall clock milliseconds per query, including retrieval and extraction.\n"
        "- Category 5 has no gold answer in the release, so refusal accuracy is the paper metric and distractor F1 is a diagnostic.\n"
        "- Distractor F1 and EM score the extracted answer against the adversarial distractor, so lower is better.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# LoCoMo Evaluation\n\n"
        f"Command: `{command}`\n\n"
        f"{body.strip()}\n"
    )
    path.write_text(content, encoding="utf-8")


def eval_locomo(
    output_path: str | Path = DEFAULT_OUTPUT,
    data_path: str | Path = DEFAULT_DATA,
    k: int = DEFAULT_K,
    systems: Sequence[str] | None = None,
) -> list[SystemScore]:
    conversations = list(load_locomo(data_path))
    names = list(systems) if systems else list(SYSTEM_NAMES)
    results: list[SystemScore] = []
    for name in names:
        scores: list[QueryScore] = []
        for conversation in conversations:
            system = build_system(name)
            try:
                scores.extend(_score_conversation(system, conversation, k))
            finally:
                system.close()
        results.append(_aggregate(name, scores))
    _write_report(
        Path(output_path),
        "python -m memory_arch eval-locomo",
        results,
        k,
    )
    return results
