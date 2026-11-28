"""What each condition puts in the prompt (pre-registration, section 6).

- A (primary): the gold articles in article-number order. Items with no gold article (the
  unanswerable ones) get the condition B passages instead, identical for every model.
- B: the hybrid retriever's top 5, in rank order, cut to the budget lowest rank first.
- C: closed book, no context.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ptlegal_eval.chunks import Chunk, fit_budget
from ptlegal_eval.contexts import gold_context
from ptlegal_eval.golden_check import CONTEXT_BUDGET

CONDITIONS = ("A", "B", "C")
B_TOP_K = 5


def _retrieved(
    item: Mapping[str, Any],
    by_id: Mapping[str, Chunk],
    retrieved: Mapping[str, Sequence[str]],
    budget: int,
) -> list[Chunk]:
    if item["id"] not in retrieved:
        raise KeyError(f"no retrieval output for item {item['id']}")
    return fit_budget([by_id[c] for c in retrieved[item["id"]][:B_TOP_K]], budget)


def condition_contexts(
    items: Sequence[Mapping[str, Any]],
    chunks: Sequence[Chunk],
    retrieved: Mapping[str, Sequence[str]],
    condition: str,
    budget: int = CONTEXT_BUDGET,
) -> dict[str, list[Chunk] | None]:
    """Context per item id; None means closed book."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    by_id = {c.id: c for c in chunks}
    out: dict[str, list[Chunk] | None] = {}
    for item in items:
        if condition == "C":
            out[item["id"]] = None
        elif condition == "B" or not item.get("gold_passage_ids"):
            out[item["id"]] = _retrieved(item, by_id, retrieved, budget)
        else:
            gold = gold_context(item, chunks)
            size = sum(len(c.text) for c in gold)
            if size > budget:
                raise ValueError(
                    f"{item['id']}: gold context is {size} characters, over the {budget} budget"
                )
            out[item["id"]] = gold
    return out
