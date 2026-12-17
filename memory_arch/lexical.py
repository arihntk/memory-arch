from collections import Counter
import hashlib
import math
import re
from typing import Protocol


STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "will", "with", "we", "you", "they", "he", "she",
    "not", "but", "about", "into", "over", "after", "before", "under", "what",
    "which", "who", "when", "where", "how", "why", "did", "do", "does",
})

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
ID_RE = re.compile(r"\b(?:[A-Z]{2,6}-\d+|v\d+(?:\.\d+)+|ERR[-_A-Z0-9]+)\b")


class EmbeddingBackend(Protocol):
    def embed(self, text: str) -> list[float]: ...


def tokenize(text: str) -> list[str]:
    raw = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        out.append(tok)
        if "-" in tok or "_" in tok or "." in tok:
            for part in re.split(r"[-_.]", tok):
                if part and part not in STOPWORDS and len(part) > 1:
                    out.append(part)
    return out


def extract_identifiers(text: str) -> set[str]:
    return {m.group(0).lower() for m in ID_RE.finditer(text)}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class LexicalScorer:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        counts: Counter[str] = Counter()
        for tok in tokens:
            counts[f"w:{tok}"] += 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    counts[f"c:{tok[i:i+3]}"] += 0.35
        for ident in extract_identifiers(text):
            counts[f"id:{ident}"] += 2.5
        return counts

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        feats = self._features(text)
        for feat, weight in feats.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def similarity(self, a: str, b: str) -> float:
        ta = tokenize(a)
        tb = tokenize(b)
        if not ta or not tb:
            return 0.0
        ca = Counter(ta)
        cb = Counter(tb)
        inter = sum(min(ca[k], cb[k]) for k in sorted(ca.keys() & cb.keys()))
        na = math.sqrt(sum(v * v for v in ca.values()))
        nb = math.sqrt(sum(v * v for v in cb.values()))
        tok_cos = inter / (na * nb) if na > 0 and nb > 0 else 0.0

        ia = extract_identifiers(a)
        ib = extract_identifiers(b)
        if ia and ib:
            id_jaccard = len(ia & ib) / len(ia | ib)
            return min(1.0, 0.75 * tok_cos + 0.25 * id_jaccard)
        return min(1.0, tok_cos)

    def score_batch(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(docs)
        q_counts = Counter(q_tokens)
        q_ids = extract_identifiers(query)

        doc_tokens_list = [tokenize(d) for d in docs]
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for toks in doc_tokens_list:
            for t in set(toks):
                df[t] += 1

        idf = {
            t: math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0
            for t in q_counts
        }

        q_vec = {t: (1.0 + math.log(c)) * idf[t] for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm <= 0.0:
            return [0.0] * len(docs)

        scores: list[float] = []
        for doc_text, d_toks in zip(docs, doc_tokens_list):
            if not d_toks:
                scores.append(0.0)
                continue
            d_counts = Counter(d_toks)
            dot = 0.0
            d_norm_sq = 0.0
            for t, c in d_counts.items():
                w_d = (1.0 + math.log(c)) * (math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0)
                d_norm_sq += w_d * w_d
                if t in q_vec:
                    dot += q_vec[t] * w_d
            d_norm = math.sqrt(d_norm_sq)
            cos = dot / (q_norm * d_norm) if d_norm > 0.0 else 0.0

            d_ids = extract_identifiers(doc_text)
            id_bonus = 0.0
            if q_ids and d_ids:
                overlap = len(q_ids & d_ids)
                if overlap > 0:
                    id_bonus = 0.25 * (overlap / len(q_ids))
            elif q_ids and not d_ids:
                cos *= 0.85

            scores.append(min(1.0, cos + id_bonus))
        return scores
