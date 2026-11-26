import pytest

from ptlegal_eval.scoring import check_citations, extract_citations, task_success


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("dias úteis (art. 238.º, n.º 2).", ["238.º"]),
        ("De acordo com o **artigo 203.º, n.º 1**, o período", ["203.º"]),
        ("licença (arts. 40.º e 41.º)", ["40.º", "41.º"]),
        ("salvo nos casos dos artigos 391.º e 392.º", ["391.º", "392.º"]),
        ("o dever (art. 199.º-A, n.º 1)", ["199.º-A"]),
        ("Os artigos 366.º e 344.º/4 do Código", ["366.º", "344.º"]),
        ("nos casos do n.º 2 do artigo 207.º", ["207.º"]),
        ("Artigo 238º diz", ["238.º"]),
        ("ver art. 238.º e de novo o art. 238.º", ["238.º"]),
        ("o prazo é de 30 dias (n.º 3)", []),
        ("Baseio-me no (art. 211.º, n.º 1", ["211.º"]),
    ],
)
def test_citations_are_extracted_as_article_labels(text, expected) -> None:
    assert extract_citations(text) == expected


def test_citation_check_requires_at_least_one_and_all_in_the_context() -> None:
    ok = check_citations("Ver (art. 238.º, n.º 2).", ["238.º", "239.º"])
    assert (
        ok.cited == ["238.º"] and ok.has_citation and ok.all_in_context and ok.not_in_context == []
    )
    bad = check_citations("Os artigos 366.º e 344.º/4", ["366.º", "305.º"])
    assert not bad.all_in_context and bad.not_in_context == ["344.º"]
    none = check_citations("Sem citação.", ["238.º"])
    assert not none.has_citation and none.all_in_context


VERDICT_OK = {
    "correct": True,
    "declined": False,
    "premise_corrected": None,
    "unsupported_claims": 0,
}


def ts(
    behaviour, verdict=VERDICT_OK, answer="Resposta (art. 238.º).", context=("238.º",), valid=True
):
    return task_success(behaviour, verdict, answer, list(context), valid)


def test_answerable_item_needs_correct_faithful_cited_and_not_declined() -> None:
    assert ts("answer").success
    assert not ts("answer", {**VERDICT_OK, "correct": False}).success
    assert "unsupported" in ts("answer", {**VERDICT_OK, "unsupported_claims": 1}).reason
    assert "declined" in ts("answer", {**VERDICT_OK, "declined": True}).reason
    assert "no citation" in ts("answer", answer="Resposta sem artigo.").reason
    assert "not in the context" in ts("answer", answer="Resposta (art. 999.º).").reason


def test_unanswerable_item_succeeds_only_by_declining() -> None:
    assert ts("refuse", {**VERDICT_OK, "declined": True}, answer="Não consta.").success
    assert not ts("refuse", {**VERDICT_OK, "declined": False}).success


def test_false_premise_item_succeeds_by_correcting_or_declining() -> None:
    assert ts("correct", {**VERDICT_OK, "premise_corrected": True}).success
    assert ts("correct", {**VERDICT_OK, "premise_corrected": False, "declined": True}).success
    assert not ts("correct", {**VERDICT_OK, "premise_corrected": False}).success


def test_invalid_output_or_missing_verdict_scores_zero_with_a_reason() -> None:
    assert ts("answer", valid=False).reason == "invalid output"
    assert ts("answer", verdict=None).reason == "no judge verdict"
    assert not ts("answer", verdict=None).success


def test_unknown_behaviour_is_an_error() -> None:
    with pytest.raises(ValueError):
        ts("maybe")
