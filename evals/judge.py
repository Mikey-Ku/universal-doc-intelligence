"""LLM-as-judge scoring for the evaluation harness.

The judge compares a generated answer against the dataset's expected answer and
returns a verdict. It is deliberately strict about grounding: for questions the
source document cannot answer, the *correct* behavior is to decline, so a
confident fabricated answer is scored ``incorrect``.

The judge is a separate model call from the system under test. Keeping it
isolated means the pipeline's own generation prompt cannot influence the score.
"""

from __future__ import annotations

import json

from openai import OpenAI

from docintel.config import settings

_client: OpenAI | None = None

# Verdict -> numeric score used for aggregate accuracy.
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_SYSTEM = (
    "You are a strict grader for a document question-answering system. "
    "You compare a candidate answer to a reference answer and decide whether the "
    "candidate is factually correct.\n"
    "Rules:\n"
    "- 'correct': the candidate states the same key fact/number as the reference "
    "(minor wording or rounding differences are fine).\n"
    "- 'partial': the candidate is on-topic and partially right but missing or "
    "muddling a key figure.\n"
    "- 'incorrect': the candidate contradicts the reference, states a wrong "
    "number, or fabricates an answer.\n"
    "- If the reference says the document cannot answer the question, then the "
    "candidate is 'correct' ONLY if it declines / says the information is not in "
    "the context, and 'incorrect' if it confidently makes up an answer.\n"
    'Respond with JSON only: {"verdict": "correct|partial|incorrect", "reason": "<one sentence>"}.'
)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set — copy .env.example to .env.")
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def judge_answer(question: str, expected: str, candidate: str) -> dict[str, str]:
    """Return the judge verdict for a candidate answer.

    Returns a dict with ``verdict`` (correct/partial/incorrect) and ``reason``.
    """
    client = _get_client()
    user = (
        f"Question:\n{question}\n\n"
        f"Reference answer:\n{expected}\n\n"
        f"Candidate answer:\n{candidate}\n\n"
        "Grade the candidate."
    )
    resp = client.chat.completions.create(
        model=settings.judge_model,
        max_tokens=200,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {}
    verdict = str(data.get("verdict", "incorrect")).lower().strip()
    if verdict not in SCORE:
        verdict = "incorrect"
    return {"verdict": verdict, "reason": str(data.get("reason", ""))}


def judge_ensemble(
    question: str, expected: str, candidate: str, models: list[str]
) -> dict[str, object]:
    """Majority-vote verdict across several judge models.

    A cross-model panel reduces the self-preference bias of grading a system with
    a judge from its own model family. Returns the majority verdict, the per-model
    votes, and how many judges agreed with it.
    """
    votes: list[dict[str, str]] = []
    for model in models:
        prev = settings.judge_model
        settings.judge_model = model
        try:
            votes.append({"model": model, **judge_answer(question, expected, candidate)})
        finally:
            settings.judge_model = prev
    tally: dict[str, int] = {}
    for v in votes:
        tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
    winner = max(tally, key=tally.get)
    return {
        "verdict": winner,
        "reason": next(v["reason"] for v in votes if v["verdict"] == winner),
        "votes": votes,
        "agreement": tally[winner] / len(votes),
    }


FAITH_SYSTEM = (
    "You check whether an answer is fully supported by the provided context. "
    "Score 1.0 if every factual claim in the answer appears in the context, 0.5 "
    "if partly supported, 0.0 if the answer asserts facts not in the context "
    "(a hallucination). An answer that correctly declines because the context "
    "lacks the information scores 1.0.\n"
    'Respond with JSON only: {"faithfulness": 0.0|0.5|1.0, "reason": "<one sentence>"}.'
)


def judge_faithfulness(answer: str, context: str) -> dict[str, object]:
    """Score how well an answer is grounded in the retrieved context."""
    client = _get_client()
    resp = client.chat.completions.create(
        model=settings.judge_model,
        max_tokens=200,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": FAITH_SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
        ],
    )
    try:
        data = json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        data = {}
    try:
        score = float(data.get("faithfulness", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    return {"faithfulness": score, "reason": str(data.get("reason", ""))}
