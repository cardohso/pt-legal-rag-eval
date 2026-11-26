"""Task Success (pre-registration, section 5): the deterministic parts and the combining rule.

The judge supplies correctness, claim support, declining and premise correction (section 8). This
module adds the citation checks, which need no judge, and combines everything into the binary
Task Success score. Every failure carries a reason, so errors can be analysed later.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# "art. 238.º", "arts. 40.º e 41.º", "artigos 391.º e 392.º", "Artigo 238º", "art. 199.º-A"
_LEAD = re.compile(r"\b(?:arts?\.|artigos?)\s+", re.IGNORECASE)
_NUMBER = re.compile(r"(\d+)(?:\.?º)?(?:-([A-Z])\b)?")
_SEPARATOR = re.compile(r"\s*(?:,|\be\b|\ba\b)\s*")


def extract_citations(text: str) -> list[str]:
    """Article labels cited in `text`, in order of first appearance, without duplicates."""
    found: list[str] = []
    for lead in _LEAD.finditer(text):
        pos = lead.end()
        while m := _NUMBER.match(text, pos):
            label = f"{m.group(1)}.º" + (f"-{m.group(2)}" if m.group(2) else "")
            if label not in found:
                found.append(label)
            sep = _SEPARATOR.match(text, m.end())
            # a further article only after a separator and only if a number follows directly
            if not sep or not _NUMBER.match(text, sep.end()) or text[m.end() : m.end() + 1] == "/":
                break
            if re.match(r"\s*,\s*n\.", text[m.end() :]):  # ", n.º 2" is a paragraph, not an article
                break
            pos = sep.end()
    return found


@dataclass(frozen=True)
class CitationCheck:
    cited: list[str]
    not_in_context: list[str] = field(default_factory=list)

    @property
    def has_citation(self) -> bool:
        return bool(self.cited)

    @property
    def all_in_context(self) -> bool:
        return not self.not_in_context


def check_citations(answer: str, context_articles: Sequence[str]) -> CitationCheck:
    cited = extract_citations(answer)
    return CitationCheck(cited, [a for a in cited if a not in set(context_articles)])


@dataclass(frozen=True)
class TaskSuccess:
    success: bool
    reason: str  # "ok", or the first reason it failed


BEHAVIOURS = {"answer", "refuse", "correct"}


def task_success(
    behaviour: str,
    verdict: Mapping[str, Any] | None,
    answer: str | None,
    context_articles: Sequence[str],
    valid: bool,
) -> TaskSuccess:
    """Binary Task Success for one answer in condition A (pre-registration, section 5)."""
    if behaviour not in BEHAVIOURS:
        raise ValueError(f"unknown expected behaviour {behaviour!r}")
    if not valid or not answer:
        return TaskSuccess(False, "invalid output")
    if verdict is None:
        return TaskSuccess(False, "no judge verdict")
    declined = bool(verdict.get("declined"))
    if behaviour == "refuse":
        return TaskSuccess(declined, "ok" if declined else "answered an unanswerable question")
    if behaviour == "correct":
        if verdict.get("premise_corrected"):
            return TaskSuccess(True, "ok")
        return TaskSuccess(declined, "ok" if declined else "accepted the false premise")
    if declined:
        return TaskSuccess(False, "declined an answerable question")
    if not verdict.get("correct"):
        return TaskSuccess(False, "incorrect")
    if int(verdict.get("unsupported_claims", 0)) > 0:
        return TaskSuccess(False, "unsupported claim")
    cites = check_citations(answer, context_articles)
    if not cites.has_citation:
        return TaskSuccess(False, "no citation")
    if not cites.all_in_context:
        return TaskSuccess(False, f"cited {cites.not_in_context} not in the context")
    return TaskSuccess(True, "ok")
