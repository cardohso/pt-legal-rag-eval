"""The LLM judge (pre-registration, section 8): one call per answer, four verdicts.

Built on goldpass's judge client (cached, rate-limited, retried, OpenAI-compatible). One request
returns everything Task Success needs: the answer's claims and whether the passages support each,
correctness against the reference, whether it declined, and whether it corrected a false premise,
plus the Portuguese variety. One call instead of several matters: the free tier allows 200,000
tokens a day.

The judge never sees which model wrote the answer. Prompts are versioned: changing them changes
`JUDGE_PROMPT_VERSION`, and every cached reply is keyed by the full request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from goldpass.cache import DiskCache
from goldpass.judge import JudgeError, JudgeSpec, LLMJudge
from goldpass.providers import PROVIDERS
from goldpass.retry import RetryPolicy

from ptlegal_eval.chunks import Chunk

JUDGE_PROMPT_VERSION = "j1"
JUDGE_MODEL = "openai/gpt-oss-120b"
VARIETIES = {"pt-PT", "pt-BR", "mixed", "undetermined"}

SYSTEM = """\
You grade one answer from a question-answering system about the Portuguese Labour Code (Código
do Trabalho). The question, passages and answers are in European Portuguese. Reply with JSON
only, with exactly these keys:

"claims": the answer's factual claims about the law, as a list of {"claim": "<short claim in
Portuguese>", "supported": true or false}. Split the answer into atomic claims and keep numbers,
units and conditions. A claim is supported only if the passages state it or it follows directly
from them; outside knowledge does not count, even if true. Do not list statements that
information is missing, and ignore citation markers. If no passages are given, return an empty
list.

"correct": true if the answer gives the essential facts of the reference answer and contradicts
none of them. Extra correct detail is fine. A missing essential part, a wrong number or a wrong
rule makes it false.

"declined": true if the answer does not give a substantive answer to the question, for example
it only says the passages do not contain the information. An answer that says something is
missing but then answers the question anyway is not declined.

"premise_corrected": if the reference answer says the question's premise is wrong: true if the
answer explicitly rejects or corrects that premise, false otherwise. If the reference does not
say the premise is wrong: null.

"variety": the variety of Portuguese the answer is written in: "pt-PT", "pt-BR", "mixed" or
"undetermined". Spellings from before the 1990 orthographic agreement (for example "colectiva",
"acção") are European Portuguese, not Brazilian."""


def build_user_message(
    question: str, passages: Sequence[Chunk] | None, reference: str, answer: str
) -> str:
    if passages is None:
        context = "Passagens fornecidas ao sistema: nenhuma (respondeu sem contexto)."
    else:
        blocks = [
            f"[{n}] Artigo {c.article} — {c.epigraph}\n{c.text}" for n, c in enumerate(passages, 1)
        ]
        context = "Passagens fornecidas ao sistema:\n\n" + "\n\n".join(blocks)
    return (
        f"Pergunta:\n{question}\n\n{context}\n\n"
        f"Resposta de referência:\n{reference}\n\nResposta a avaliar:\n{answer}"
    )


def _bool(obj: Mapping[str, Any], key: str) -> bool:
    if not isinstance(obj.get(key), bool):
        raise JudgeError(f"verdict field {key!r} is not true/false: {obj.get(key)!r}")
    return bool(obj[key])


def parse_verdict(obj: Any, open_book: bool) -> dict[str, Any]:
    """Validate the judge's JSON and add the derived and provenance fields."""
    if not isinstance(obj, dict):
        raise JudgeError(f"verdict is not an object: {obj!r:.120}")
    claims = obj.get("claims")
    if not isinstance(claims, list) or not all(
        isinstance(c, dict)
        and isinstance(c.get("claim"), str)
        and isinstance(c.get("supported"), bool)
        for c in claims
    ):
        raise JudgeError(f"verdict claims are malformed: {claims!r:.200}")
    premise = obj.get("premise_corrected")
    if premise is not None and not isinstance(premise, bool):
        raise JudgeError(f"premise_corrected must be true, false or null: {premise!r}")
    if obj.get("variety") not in VARIETIES:
        raise JudgeError(f"unknown variety {obj.get('variety')!r}")
    return {
        "claims": claims,
        "unsupported_claims": sum(not c["supported"] for c in claims) if open_book else None,
        "correct": _bool(obj, "correct"),
        "declined": _bool(obj, "declined"),
        "premise_corrected": premise,
        "variety": obj["variety"],
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_model": JUDGE_MODEL,
    }


def make_judge(
    cache_path: Path,
    api_key: str | None,
    transport: httpx.BaseTransport | None = None,
    reasoning_effort: str = "low",
    min_interval_s: float = 8.0,
) -> LLMJudge:
    """The study's judge. `min_interval_s` keeps under Groq's free 8,000 tokens a minute."""
    spec = JudgeSpec(
        provider="groq",
        model=JUDGE_MODEL,
        base_url=PROVIDERS["groq"].base_url,
        api_key_env="GROQ_API_KEY",
        family="openai",
        max_tokens=1500,
        min_interval_s=min_interval_s,
        extra_body={"reasoning_effort": reasoning_effort},
    )
    retry = RetryPolicy(attempts=6, backoff_s=10.0, max_wait_s=120.0)
    return LLMJudge(spec, api_key, cache=DiskCache(cache_path), retry=retry, transport=transport)


def judge_answer(
    judge: LLMJudge,
    question: str,
    passages: Sequence[Chunk] | None,
    reference: str,
    answer: str,
) -> dict[str, Any]:
    """One verdict. A malformed reply is retried once with a fresh (uncached) request."""
    user = build_user_message(question, passages, reference, answer)
    try:
        return parse_verdict(judge.chat(SYSTEM, user), open_book=passages is not None)
    except JudgeError:
        retry_user = user + "\n\n(Responde apenas com o objecto JSON pedido, com todas as chaves.)"
        return parse_verdict(judge.chat(SYSTEM, retry_user), open_book=passages is not None)
