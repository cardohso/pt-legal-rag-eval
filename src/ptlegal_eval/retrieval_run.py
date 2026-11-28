"""Run the hybrid retriever once over every golden question and save what it returned.

Only ids, ranks and scores are saved (never law text), so the file can be committed and every model
gets the same passages. `python -m ptlegal_eval.retrieval_run --chunks data/chunks.jsonl`.
Retrieval quality (recall@k, MRR) is computed from this file separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ptlegal_eval.retrieve import HybridRetriever

TOP_K = 10  # condition B uses the first 5; the rest are kept for recall@10


def run_retrieval(
    items: Sequence[Mapping[str, Any]],
    retriever: HybridRetriever,
    out_path: Path,
    top_k: int = TOP_K,
    info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ids = [i["id"] for i in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate item ids {dupes}")
    records = []
    for item in sorted(items, key=lambda i: i["id"]):
        hits = retriever.retrieve(item["question"], top_k)
        records.append(
            {
                "item_id": item["id"],
                "hits": [
                    {
                        "chunk_id": h.chunk_id,
                        "rank": r,
                        "score": round(h.score, 8),
                        "bm25_rank": h.bm25_rank,
                        "dense_rank": h.dense_rank,
                    }
                    for r, h in enumerate(hits, start=1)
                ],
            }
        )
    data = {
        "meta": {
            "top_k": top_k,
            "k_rrf": retriever.k_rrf,
            "candidates": retriever.candidates,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            **dict(info or {}),
        },
        "items": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return data


def read_retrieval(path: Path) -> dict[str, list[str]]:
    """Ranked chunk ids per item id."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["item_id"]: [h["chunk_id"] for h in r["hits"]] for r in data["items"]}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    from ptlegal_eval.chunks import read_chunks
    from ptlegal_eval.contexts import verify_chunks
    from ptlegal_eval.embedders import BGE_M3, BGE_M3_REVISION, BgeM3Embedder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/corpus_manifest.json"))
    p.add_argument(
        "--items",
        type=Path,
        nargs="+",
        default=[Path("data/golden/dev.jsonl"), Path("data/golden/test.jsonl")],
    )
    p.add_argument("--out", type=Path, default=Path("runs/retrieval/retrieval.json"))
    args = p.parse_args(argv)

    chunks = read_chunks(args.chunks)
    verify_chunks(chunks, json.loads(args.manifest.read_text(encoding="utf-8")))
    items: list[dict[str, Any]] = []
    for f in args.items:
        items += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"{len(chunks)} chunks verified; {len(items)} questions")
    retriever = HybridRetriever(chunks, BgeM3Embedder())
    info = {
        "embedder": BGE_M3,
        "embedder_revision": BGE_M3_REVISION,
        "manifest_sha256": file_sha256(args.manifest),
        "item_files": {str(f): file_sha256(f) for f in args.items},
    }
    data = run_retrieval(items, retriever, args.out, info=info)
    print(f"wrote {args.out}: {len(data['items'])} questions, top {data['meta']['top_k']}")


if __name__ == "__main__":
    main()
