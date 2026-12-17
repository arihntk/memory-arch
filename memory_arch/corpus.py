from dataclasses import dataclass
import random


COMPONENTS = [
    "auth-gateway",
    "billing-worker",
    "cache-proxy",
    "query-planner",
    "ingest-pipeline",
    "notifier-svc",
    "session-store",
    "rate-limiter",
]

ENGINEERS = [
    "Alice",
    "Bob",
    "Carlos",
    "Diana",
    "Elena",
    "Farid",
    "Grace",
    "Hector",
]

ERRORS = [
    "ERR_TIMEOUT",
    "OOM",
    "ERR_DEADLOCK",
    "ERR_503",
    "ERR_POOL_EXHAUSTED",
    "ERR_TLS_HANDSHAKE",
]

NOISE_TEMPLATES = [
    "Standup ping: maybe checking {comp} logs later after coffee.",
    "FYI chat: {eng} stepped out for lunch, will look at alerts soon.",
    "Random note: probably nothing urgent on {comp} right now.",
    "Chatter: unsure if the staging cluster needs a restart later.",
    "Idle update: {eng} mentioned standup ran five minutes long today.",
]


@dataclass
class CorpusTurn:
    text: str
    timestamp: float
    kind: str  # canonical, exact_dup, near_dup, noise, stale, update
    fact_id: str | None
    salience: float | None = None


@dataclass
class CanonicalFact:
    fact_id: str
    ticket: str
    component: str
    engineer: str
    error: str
    version: str
    text: str
    timestamp: float


@dataclass
class BenchmarkQuestion:
    qid: str
    category: str
    query: str
    expected_tokens: list[str]
    forbidden_tokens: list[str]
    target_fact_id: str | None = None


def generate_issue_corpus(
    seed: int = 42,
    n_canonical: int = 36,
    exact_dups_per_fact: int = 1,
    near_dups_per_fact: int = 1,
    noise_turns: int = 14,
) -> tuple[list[CorpusTurn], list[CanonicalFact]]:
    rng = random.Random(seed)
    turns: list[CorpusTurn] = []
    facts: list[CanonicalFact] = []
    t = 0.0

    for i in range(n_canonical):
        ticket = f"ENG-{100 + i}"
        comp = COMPONENTS[i % len(COMPONENTS)]
        eng = ENGINEERS[(i * 3 + rng.randint(0, 2)) % len(ENGINEERS)]
        err = ERRORS[(i * 5 + rng.randint(0, 1)) % len(ERRORS)]
        ver = f"v2.{i % 7}.{(i * 3) % 9}"
        fact_id = ticket

        canon_text = (
            f"Ticket {ticket}: critical {err} in {comp} fixed in {ver}, "
            f"assigned to {eng}, status resolved."
        )
        facts.append(
            CanonicalFact(
                fact_id=fact_id,
                ticket=ticket,
                component=comp,
                engineer=eng,
                error=err,
                version=ver,
                text=canon_text,
                timestamp=t,
            )
        )
        turns.append(CorpusTurn(text=canon_text, timestamp=t, kind="canonical", fact_id=fact_id))
        t += 0.15

        for _ in range(exact_dups_per_fact):
            turns.append(CorpusTurn(text=canon_text, timestamp=t, kind="exact_dup", fact_id=fact_id))
            t += 0.05

        for d in range(near_dups_per_fact):
            if d % 2 == 0:
                near_text = (
                    f"Update on {ticket}: {eng} resolved {err} on {comp} in release {ver}, status resolved."
                )
            else:
                near_text = (
                    f"Ticket {ticket} resolved: {comp} {err} fixed in {ver} by {eng}."
                )
            turns.append(CorpusTurn(text=near_text, timestamp=t, kind="near_dup", fact_id=fact_id))
            t += 0.05

    for n in range(noise_turns):
        comp = COMPONENTS[n % len(COMPONENTS)]
        eng = ENGINEERS[n % len(ENGINEERS)]
        tmpl = NOISE_TEMPLATES[n % len(NOISE_TEMPLATES)]
        turns.append(
            CorpusTurn(
                text=tmpl.format(comp=comp, eng=eng),
                timestamp=t,
                kind="noise",
                fact_id=None,
                salience=0.20,
            )
        )
        t += 0.10

    return turns, facts


def build_ablation_scenario(seed: int = 7) -> dict:
    rng = random.Random(seed)
    questions: list[BenchmarkQuestion] = []

    # Phase 1 (t=0..2): foundational facts that will be reinforced & later tested past budget.
    foundational: list[tuple[str, str, str, str, str]] = []
    for i in range(8):
        ticket = f"CORE-{10 + i}"
        comp = COMPONENTS[i % len(COMPONENTS)]
        eng = ENGINEERS[i % len(ENGINEERS)]
        ver = f"v1.{i}.0"
        err = ERRORS[i % len(ERRORS)]
        text = f"Ticket {ticket}: critical {err} on {comp} fixed in {ver}, owned by {eng}, status resolved."
        foundational.append((ticket, comp, eng, ver, text))

    # Phase 2: duplicate-crowded + distractor noise tickets.
    dup_facts: list[tuple[str, str, list[str]]] = []
    for i in range(8):
        ticket = f"DUP-{20 + i}"
        comp = COMPONENTS[(i + 2) % len(COMPONENTS)]
        eng = ENGINEERS[(i + 3) % len(ENGINEERS)]
        ver = f"v2.{i}.4"
        text = f"Ticket {ticket}: outage on {comp} resolved in {ver}, assigned to {eng}, status resolved."
        near1 = f"Update on {ticket}: {eng} fixed {comp} outage in release {ver}, status resolved."
        near2 = f"Ticket {ticket} resolved: {comp} outage fixed in {ver} by {eng}."
        noise = f"Maybe {comp} alert pinged during standup coffee chat, unsure about {ticket}."
        dup_facts.append((ticket, eng, [text, text, text, near1, near2, text, near1, noise]))

    # Phase 3: competing/superseded ticket updates (tests interference forgetting).
    superseded: list[tuple[str, str, str, str, str]] = []
    for i in range(8):
        ticket = f"UPD-{30 + i}"
        comp = COMPONENTS[(i + 4) % len(COMPONENTS)]
        old_eng = ENGINEERS[i % len(ENGINEERS)]
        new_eng = ENGINEERS[(i + 4) % len(ENGINEERS)]
        old_ver = f"v3.{i}.0"
        new_ver = f"v3.{i}.9"
        old_txt = (
            f"Ticket {ticket}: {comp} issue assigned to {old_eng} target {old_ver}, status investigating."
        )
        new_txt = (
            f"Ticket {ticket}: critical {comp} root cause fixed in {new_ver}, "
            f"reassigned to {new_eng}, status resolved!"
        )
        superseded.append((ticket, old_txt, new_txt, new_eng.lower(), new_ver.lower()))

    # Phase 4: explicit high-salience facts paired with vague high-overlap chatter (tests 5-factor importance).
    salience_pairs: list[tuple[str, str, str, str]] = []
    for i in range(8):
        ticket = f"SAL-{40 + i}"
        comp = COMPONENTS[(i + 1) % len(COMPONENTS)]
        eng = ENGINEERS[(i + 5) % len(ENGINEERS)]
        ver = f"v4.{i}.2"
        explicit = f"Ticket {ticket}: critical P0 regression in {comp} fixed in {ver}, assigned to {eng}, status resolved!"
        vague = f"Chatter: maybe {comp} has something later, probably ping {ticket} after lunch."
        salience_pairs.append((ticket, explicit, vague, ver.lower()))

    # Phase 5: background filler traffic to push active store well past budget_capacity=75.
    filler: list[str] = []
    for i in range(95):
        ticket = f"BG-{100 + i}"
        comp = COMPONENTS[rng.randrange(len(COMPONENTS))]
        eng = ENGINEERS[rng.randrange(len(ENGINEERS))]
        err = ERRORS[rng.randrange(len(ERRORS))]
        ver = f"v5.{i % 10}.{i % 4}"
        filler.append(
            f"Ticket {ticket}: minor {err} check in {comp} assigned to {eng} for {ver}, status open."
        )

    for ticket, comp, eng, ver, _ in foundational:
        questions.append(
            BenchmarkQuestion(
                qid=f"q_{ticket}",
                category="foundational_over_budget",
                query=f"Which version and owner fixed {ticket} on {comp}?",
                expected_tokens=[ver.lower(), eng.lower()],
                forbidden_tokens=[],
                target_fact_id=ticket,
            )
        )

    for ticket, eng, _ in dup_facts:
        questions.append(
            BenchmarkQuestion(
                qid=f"q_{ticket}",
                category="duplicate_consolidation",
                query=f"Who resolved {ticket}?",
                expected_tokens=[ticket.lower(), eng.lower()],
                forbidden_tokens=["coffee", "standup"],
                target_fact_id=ticket,
            )
        )

    for ticket, _, _, new_eng, new_ver in superseded:
        questions.append(
            BenchmarkQuestion(
                qid=f"q_{ticket}",
                category="interference_update",
                query=f"What is the latest owner and fix version for {ticket}?",
                expected_tokens=[new_eng, new_ver],
                forbidden_tokens=[],
                target_fact_id=ticket,
            )
        )

    for ticket, _, _, ver in salience_pairs:
        questions.append(
            BenchmarkQuestion(
                qid=f"q_{ticket}",
                category="salience_importance",
                query=f"What version fixed the critical regression in {ticket}?",
                expected_tokens=[ticket.lower(), ver],
                forbidden_tokens=["lunch", "coffee"],
                target_fact_id=ticket,
            )
        )

    return {
        "foundational": foundational,
        "dup_facts": dup_facts,
        "superseded": superseded,
        "salience_pairs": salience_pairs,
        "filler": filler,
        "questions": questions,
    }
