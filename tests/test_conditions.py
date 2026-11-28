import pytest

from ptlegal_eval.chunks import Chunk
from ptlegal_eval.conditions import B_TOP_K, condition_contexts

CHUNKS = [
    Chunk("CT-1", "1.º", "Um", "S", "a" * 300),
    Chunk("CT-2", "2.º", "Dois", "S", "b" * 300),
    Chunk("CT-3", "3.º", "Três", "S", "c" * 300),
    Chunk("CT-4", "4.º", "Quatro", "S", "d" * 300),
    Chunk("CT-5", "5.º", "Cinco", "S", "e" * 300),
    Chunk("CT-6", "6.º", "Seis", "S", "f" * 300),
]
ANSWER = {"id": "g1", "question": "Q1?", "gold_passage_ids": ["CT-3", "CT-1"]}
REFUSE = {"id": "g2", "question": "Q2?", "gold_passage_ids": []}
RETRIEVED = {
    "g1": ["CT-6", "CT-2", "CT-5", "CT-4", "CT-3", "CT-1"],
    "g2": ["CT-5", "CT-4", "CT-3", "CT-2", "CT-1", "CT-6"],
}


def ids(ctx):
    return {k: None if v is None else [c.id for c in v] for k, v in ctx.items()}


def test_condition_a_gives_gold_in_article_order_and_retrieval_when_there_is_no_gold() -> None:
    got = ids(condition_contexts([ANSWER, REFUSE], CHUNKS, RETRIEVED, "A"))
    assert got == {"g1": ["CT-1", "CT-3"], "g2": ["CT-5", "CT-4", "CT-3", "CT-2", "CT-1"]}


def test_condition_b_is_the_top_five_in_rank_order_for_every_item() -> None:
    got = ids(condition_contexts([ANSWER, REFUSE], CHUNKS, RETRIEVED, "B"))
    assert B_TOP_K == 5
    assert got["g1"] == ["CT-6", "CT-2", "CT-5", "CT-4", "CT-3"]
    assert got["g2"] == RETRIEVED["g2"][:5]


def test_condition_c_is_closed_book() -> None:
    assert ids(condition_contexts([ANSWER, REFUSE], CHUNKS, {}, "C")) == {"g1": None, "g2": None}


def test_retrieved_passages_are_cut_to_the_budget_lowest_rank_first() -> None:
    got = ids(condition_contexts([ANSWER], CHUNKS, RETRIEVED, "B", budget=700))
    assert got["g1"] == ["CT-6", "CT-2"]


def test_gold_over_the_budget_is_an_error_not_a_silent_cut() -> None:
    with pytest.raises(ValueError, match="g1"):
        condition_contexts([ANSWER], CHUNKS, RETRIEVED, "A", budget=500)


def test_missing_retrieval_and_unknown_condition_are_errors() -> None:
    with pytest.raises(KeyError, match="g2"):
        condition_contexts([REFUSE], CHUNKS, {}, "A")
    with pytest.raises(ValueError, match="D"):
        condition_contexts([ANSWER], CHUNKS, RETRIEVED, "D")
