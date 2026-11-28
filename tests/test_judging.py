import json

import httpx
import pytest
from goldpass.judge import JudgeError

from ptlegal_eval.chunks import Chunk
from ptlegal_eval.judging import (
    JUDGE_MODEL,
    JUDGE_PROMPT_VERSION,
    build_user_message,
    judge_answer,
    make_judge,
    parse_verdict,
)

PASSAGES = [
    Chunk(
        "CT-238",
        "238.º",
        "Duração do período de férias",
        "S",
        "1 - O período anual de férias tem a duração mínima de 22 dias úteis.",
    )
]
GOOD = {
    "claims": [
        {"claim": "As férias duram no mínimo 22 dias úteis.", "supported": True},
        {"claim": "São 25 dias.", "supported": False},
    ],
    "correct": True,
    "declined": False,
    "premise_corrected": None,
    "variety": "pt-PT",
}


def test_user_message_numbers_passages_and_holds_reference_and_answer() -> None:
    msg = build_user_message("Quantos dias?", PASSAGES, "22 dias úteis.", "22 dias (art. 238.º).")
    assert "[1] Artigo 238.º — Duração do período de férias\n1 - O período anual" in msg
    assert (
        msg.index("Pergunta")
        < msg.index("[1]")
        < msg.index("22 dias úteis.")
        < msg.index("22 dias (art. 238.º).")
    )


def test_closed_book_message_says_there_are_no_passages() -> None:
    msg = build_user_message("Quantos dias?", None, "22.", "22.")
    assert "nenhuma" in msg and "[1]" not in msg


def test_parse_counts_unsupported_claims_and_keeps_the_fields() -> None:
    v = parse_verdict(GOOD, open_book=True)
    assert v["unsupported_claims"] == 1 and v["correct"] is True and v["variety"] == "pt-PT"
    assert v["judge_prompt_version"] == JUDGE_PROMPT_VERSION and v["judge_model"] == JUDGE_MODEL


def test_closed_book_verdict_has_no_faithfulness() -> None:
    assert parse_verdict({**GOOD, "claims": []}, open_book=False)["unsupported_claims"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {k: v for k, v in GOOD.items() if k != "correct"},
        {**GOOD, "declined": "no"},
        {**GOOD, "variety": "Brazilian"},
        {**GOOD, "claims": [{"claim": "x"}]},
        {**GOOD, "premise_corrected": "yes"},
        ["not", "an", "object"],
    ],
)
def test_malformed_verdicts_are_rejected(bad) -> None:
    with pytest.raises(JudgeError):
        parse_verdict(bad, open_book=True)


def transport_returning(*replies, seen=None):
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        content = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return httpx.MockTransport(handler)


def test_end_to_end_request_is_deterministic_blind_and_cached(tmp_path) -> None:
    seen: list = []
    judge = make_judge(
        tmp_path / "judge.sqlite",
        "test-key",
        transport=transport_returning(json.dumps(GOOD), seen=seen),
    )
    v1 = judge_answer(judge, "Quantos dias?", PASSAGES, "22 dias úteis.", "22 dias (art. 238.º).")
    v2 = judge_answer(judge, "Quantos dias?", PASSAGES, "22 dias úteis.", "22 dias (art. 238.º).")
    assert v1 == v2 and len(seen) == 1  # the second answer came from the cache
    body = seen[0]
    assert body["model"] == JUDGE_MODEL and body["temperature"] == 0
    assert body["reasoning_effort"] == "low" and body["response_format"] == {"type": "json_object"}
    text = json.dumps(body, ensure_ascii=False).lower()
    assert not any(
        name in text for name in ("amalia", "eurollm", "gemma", "qwen")
    )  # judge is blind


def test_a_malformed_reply_is_retried_once_with_a_fresh_request(tmp_path) -> None:
    seen: list = []
    t = transport_returning(json.dumps({"correct": True}), json.dumps(GOOD), seen=seen)
    judge = make_judge(tmp_path / "judge.sqlite", "test-key", transport=t)
    v = judge_answer(judge, "Q?", PASSAGES, "R.", "A.")
    assert v["correct"] is True and len(seen) == 2


def test_a_reply_that_stays_malformed_raises(tmp_path) -> None:
    judge = make_judge(
        tmp_path / "judge.sqlite", "test-key", transport=transport_returning(json.dumps({"x": 1}))
    )
    with pytest.raises(JudgeError):
        judge_answer(judge, "Q?", PASSAGES, "R.", "A.")
