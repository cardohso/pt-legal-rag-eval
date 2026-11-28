import json

import pytest

from ptlegal_eval import prompts
from ptlegal_eval.chunks import Chunk
from ptlegal_eval.devrun import format_report, run_dev
from ptlegal_eval.models import GenerationResult
from ptlegal_eval.smoke import Backend

CHUNKS = [
    Chunk("CT-1", "1.º", "Um", "S", "texto um"),
    Chunk("CT-2", "2.º", "Dois", "S", "texto dois"),
    Chunk("CT-3", "3.º", "Três", "S", "texto tres"),
]
ITEMS = [
    {
        "id": "g1",
        "question": "Q1?",
        "gold_passage_ids": ["CT-2"],
        "metadata": {"category": "single_article", "behaviour": "answer"},
    },
    {
        "id": "g2",
        "question": "Q2?",
        "gold_passage_ids": [],
        "metadata": {"category": "unanswerable", "behaviour": "refuse"},
    },
]


def write_retrieval(path):
    data = {
        "meta": {"embedder": "fake", "top_k": 10},
        "items": [
            {"item_id": i, "hits": [{"chunk_id": c, "rank": r} for r, c in enumerate(ids, 1)]}
            for i, ids in {"g1": ["CT-1", "CT-2"], "g2": ["CT-3", "CT-1"]}.items()
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def fake_backend(spec):
    return Backend(
        generate=lambda m: GenerationResult("Resposta (art. 2.º).", 300, 12, "stop"),
        render=lambda m: "",
        info={"loader_used": "causal_lm", "load_seconds": 1.0, "load_errors": []},
        peaks=lambda: {"cuda:0": 10.0},
        close=lambda: None,
    )


def run(tmp_path, **kw):
    args = {
        "model_keys": ["amalia", "qwen"],
        "chunks": CHUNKS,
        "items": ITEMS,
        "retrieval_path": write_retrieval(tmp_path / "retrieval.json"),
        "out_dir": tmp_path / "dev_v0",
        "prompt_version": "v0",
        "backend_factory": fake_backend,
        "log": lambda s: None,
    } | kw
    return run_dev(**args)


def test_every_model_answers_every_item_in_condition_a(tmp_path) -> None:
    meta = run(tmp_path)
    for key in ("amalia", "qwen"):
        lines = (tmp_path / "dev_v0" / f"{key}.jsonl").read_text(encoding="utf-8").splitlines()
        recs = {json.loads(x)["item_id"]: json.loads(x) for x in lines}
        assert recs["g1"]["context_ids"] == ["CT-2"]  # gold
        assert recs["g2"]["context_ids"] == ["CT-3", "CT-1"]  # retrieved, no gold
        assert {r["condition"] for r in recs.values()} == {"A"}
        assert {r["prompt_version"] for r in recs.values()} == {"v0"}
    assert meta["models"]["amalia"]["valid"] == 2
    assert meta["condition"] == "A" and meta["split"] == "dev"
    assert len(meta["retrieval_sha256"]) == 64


def test_a_folder_is_tied_to_one_prompt_version_and_one_retrieval_file(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setitem(prompts.PROMPTS, "v1", prompts.Prompt("Outro.", "Outro fechado."))
    run(tmp_path)
    with pytest.raises(ValueError, match="prompt"):
        run(tmp_path, prompt_version="v1")
    other = tmp_path / "other.json"
    data = json.loads(write_retrieval(other).read_text(encoding="utf-8"))
    data["items"][0]["hits"].reverse()
    other.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="retrieval"):
        run(tmp_path, retrieval_path=other)


def test_only_dev_items_can_be_run_during_tuning(tmp_path) -> None:
    with pytest.raises(ValueError, match="dev"):
        run(tmp_path, dev_ids={"g1"})


def test_report_lists_each_model(tmp_path) -> None:
    run(tmp_path)
    text = format_report(tmp_path / "dev_v0")
    assert "amalia" in text and "qwen" in text and "valid 2/2" in text
