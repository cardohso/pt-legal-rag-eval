import json

import numpy as np
import pytest

from ptlegal_eval.chunks import Chunk
from ptlegal_eval.retrieval_run import read_retrieval, run_retrieval
from ptlegal_eval.retrieve import HybridRetriever

CHUNKS = [
    Chunk("CT-1", "1.º", "Férias", "S", "direito a ferias anuais"),
    Chunk("CT-2", "2.º", "Salário", "S", "retribuicao mensal do trabalhador"),
    Chunk("CT-3", "3.º", "Horário", "S", "horario de trabalho diario"),
]
ITEMS = [
    {"id": "g2", "question": "Quantos dias de ferias?"},
    {"id": "g1", "question": "Qual o horario de trabalho?"},
]


class FakeEmbedder:
    def encode(self, texts):
        words = ("ferias", "retribuicao", "horario")
        return np.array([[float(w in t.lower()) + 0.01 for w in words] for t in texts])


def test_run_saves_ids_ranks_and_settings_but_never_text(tmp_path) -> None:
    out = tmp_path / "retrieval.json"
    retriever = HybridRetriever(CHUNKS, FakeEmbedder())
    run_retrieval(ITEMS, retriever, out, top_k=3, info={"embedder": "fake"})
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["meta"]["top_k"] == 3 and data["meta"]["k_rrf"] == 60
    assert data["meta"]["embedder"] == "fake"
    assert [r["item_id"] for r in data["items"]] == ["g1", "g2"]  # sorted, stable diffs
    first = data["items"][1]["hits"][0]
    assert first["chunk_id"] == "CT-1" and first["rank"] == 1
    assert set(first) == {"chunk_id", "rank", "score", "bm25_rank", "dense_rank"}
    assert "ferias anuais" not in out.read_text(encoding="utf-8")


def test_read_returns_ranked_ids_per_item(tmp_path) -> None:
    out = tmp_path / "retrieval.json"
    run_retrieval(ITEMS, HybridRetriever(CHUNKS, FakeEmbedder()), out, top_k=2, info={})
    got = read_retrieval(out)
    assert set(got) == {"g1", "g2"} and got["g2"][0] == "CT-1" and len(got["g1"]) == 2


def test_duplicate_item_ids_are_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="g1"):
        run_retrieval(
            [*ITEMS, ITEMS[1]], HybridRetriever(CHUNKS, FakeEmbedder()), tmp_path / "r.json", 2, {}
        )
