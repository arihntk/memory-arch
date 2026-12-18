from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import shlex
import time

from memory_arch.locomo import (
    DEFAULT_DATA,
    DEFAULT_K,
    REFUSAL,
    QueryScore,
    SystemScore,
    _aggregate,
    _score_conversation,
    build_prompt,
    build_system,
    count_tokens,
    evidence_recall,
    exact_match,
    load_locomo,
    token_f1,
)

DEFAULT_OUTPUT = Path("results/locomo_generated.md")
SYSTEM_PROMPT = (
    "You answer questions about a long conversation between two people. "
    "Use only the memories given. Reply with a short answer, a few words at most, and no explanation."
)

ModelFn = Callable[[str], str]


def clean_generation(text: str) -> str:
    first = text.strip().splitlines()[0] if text.strip() else ""
    first = first.strip().strip('"').strip("'")
    for prefix in ("Answer:", "answer:", "A:"):
        if first.startswith(prefix):
            first = first[len(prefix):].strip()
    if not first:
        return REFUSAL
    return first[:120]


def score_generated(
    model: ModelFn,
    data_path: str | Path = DEFAULT_DATA,
    k: int = DEFAULT_K,
    limit: int | None = None,
) -> list[QueryScore]:
    scores: list[QueryScore] = []
    seen = 0
    for conversation in load_locomo(data_path):
        system = build_system("raw_retrieval")
        try:
            for turn in conversation.turns:
                system.ingest(turn)
            for item in conversation.qa:
                if limit is not None and seen >= limit:
                    return scores
                seen += 1
                started = time.perf_counter()
                memories = system.retrieve(item.question, k)
                prompt = f"{SYSTEM_PROMPT}\n\n{build_prompt(item.question, memories)}"
                reply = model(prompt)
                answer = clean_generation(reply)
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
                            tokens=count_tokens(prompt),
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
                            tokens=count_tokens(prompt),
                            latency_ms=latency_ms,
                        )
                    )
        finally:
            system.close()
    return scores


def baseline_scores(data_path: str | Path = DEFAULT_DATA, k: int = DEFAULT_K, limit: int | None = None) -> list[QueryScore]:
    scores: list[QueryScore] = []
    seen = 0
    for conversation in load_locomo(data_path):
        if limit is not None and seen >= limit:
            break
        system = build_system("raw_retrieval")
        try:
            conversation_scores = _score_conversation(system, conversation, k)
        finally:
            system.close()
        if limit is not None:
            conversation_scores = conversation_scores[: max(0, limit - seen)]
        seen += len(conversation_scores)
        scores.extend(conversation_scores)
    return scores


def render(model_name: str, command: str, prompt_text: str, rows: Sequence[SystemScore], k: int) -> str:
    lines = [
        "# LoCoMo with a generated answer",
        "",
        f"Command: `{command}`",
        "",
        f"Model: `{model_name}`",
        "",
        "The same retrieval, the same questions and the same F1 scoring as the model free table, with one column "
        "answering by extracting a span and the other answering with a language model. No judge is involved; F1 against "
        "the gold answer is LoCoMo's own metric.",
        "",
        "Prompt sent to the model, after the retrieved memories:",
        "",
        "```",
        prompt_text,
        "```",
        "",
        f"| System | Questions | Evidence recall@{k} | F1 | EM | Tokens per query | Latency (ms per query) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.main_queries} | {row.recall * 100:.1f}% | {row.f1 * 100:.1f}% | "
            f"{row.em * 100:.1f}% | {row.tokens_per_query:.1f} | {row.ms_per_query:.1f} |"
        )
    lines.extend(
        [
            "",
            "Evidence recall counts a hit only when a retrieved memory carries the original turn id, so it is the same "
            "number for both rows; only the answerer differs.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score LoCoMo answers generated by a local instruct model.")
    parser.add_argument("--model", default="", help="Model name passed to the loader, for the report only")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N questions")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args(argv)

    raise SystemExit(
        "eval-generated needs a model runner. Use notebooks/locomo_generated.ipynb, which loads the model and calls "
        "score_generated directly, or import score_generated from this module in your own runner."
    )


if __name__ == "__main__":
    raise SystemExit(main())
