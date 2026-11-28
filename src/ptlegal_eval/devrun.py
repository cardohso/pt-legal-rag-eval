"""Step 7 dev run: one prompt version, the 30 dev questions, condition A, every model in turn.

Dev items only: the CLI checks the items file against the frozen dev hash, and the test set
cannot be passed. One output folder per prompt version; a folder is tied to one prompt version,
one precision and one retrieval file, so results are never mixed. Resumable like the runner.

    python -m ptlegal_eval.devrun run --chunks CHUNKS --retrieval R.json --prompt v0 --out DIR
    python -m ptlegal_eval.devrun report DIR
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

from ptlegal_eval.chunks import Chunk, read_chunks
from ptlegal_eval.conditions import condition_contexts
from ptlegal_eval.contexts import verify_chunks
from ptlegal_eval.models import DTYPE, MODELS, ModelSpec
from ptlegal_eval.prompts import PROMPT_VERSION, PROMPTS
from ptlegal_eval.retrieval_run import file_sha256, read_retrieval
from ptlegal_eval.runner import read_predictions, run_items
from ptlegal_eval.smoke import Backend, _env, _stats, real_backend

CONDITION = "A"


def _write(path: Path, meta: dict[str, Any]) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def run_dev(
    model_keys: Sequence[str],
    chunks: Sequence[Chunk],
    items: Sequence[dict[str, Any]],
    retrieval_path: Path,
    out_dir: Path,
    prompt_version: str = PROMPT_VERSION,
    backend_factory: Callable[[ModelSpec], Backend] = real_backend,
    log: Callable[[str], None] = print,
    dtype: str = DTYPE,
    dev_ids: Collection[str] | None = None,
) -> dict[str, Any]:
    if prompt_version not in PROMPTS:
        raise KeyError(f"unknown prompt version {prompt_version!r}; known: {sorted(PROMPTS)}")
    if dev_ids is not None:
        outside = sorted(i["id"] for i in items if i["id"] not in dev_ids)
        if outside:
            raise ValueError(f"only dev items may be run during tuning; not in dev: {outside[:5]}")
    if backend_factory is real_backend:
        backend_factory = functools.partial(real_backend, dtype=dtype)

    retrieval_sha = file_sha256(retrieval_path)
    contexts = condition_contexts(items, chunks, read_retrieval(retrieval_path), CONDITION)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for field, value in (
        ("prompt_version", prompt_version),
        ("dtype", dtype),
        ("retrieval_sha256", retrieval_sha),
    ):
        if old and old.get(field) != value:
            raise ValueError(
                f"{out_dir} holds a run with {field} {old.get(field)!r}; this run uses {value!r} "
                f"(the {field.split('_')[0]} differs). Use a new output folder."
            )
    retrieval_meta = json.loads(retrieval_path.read_text(encoding="utf-8"))["meta"]
    meta: dict[str, Any] = {
        "split": "dev",
        "condition": CONDITION,
        "prompt_version": prompt_version,
        "dtype": dtype,
        "max_new_tokens": 400,
        "retrieval_sha256": retrieval_sha,
        "retrieval_meta": retrieval_meta,
        "env": _env(),
        "items": [
            {
                "id": i["id"],
                "category": i["metadata"]["category"],
                "context": "gold" if i.get("gold_passage_ids") else "retrieved",
                "context_ids": [c.id for c in contexts[i["id"]] or []],
            }
            for i in items
        ],
        "models": dict(old.get("models", {})),
    }
    _write(meta_path, meta)
    for key in model_keys:
        log(f"=== {key}")
        try:
            backend = backend_factory(MODELS[key])
        except Exception as e:
            meta["models"][key] = {"load_error": f"{type(e).__name__}: {e}"}
            _write(meta_path, meta)
            log(f"    could not load {key}: {e}")
            continue
        try:
            path = out_dir / f"{key}.jsonl"
            run_items(
                items, contexts, key, CONDITION, backend.generate, path, prompt_version, log, dtype
            )
            recs = [
                r for k, r in read_predictions(path).items() if k[:3] == (key, "A", prompt_version)
            ]
            meta["models"][key] = {**backend.info, "peak_gib": backend.peaks(), **_stats(recs)}
        finally:
            after = backend.close()
        if after is not None and key in meta["models"]:
            meta["models"][key]["allocated_after_unload_gib"] = after
        _write(meta_path, meta)
    return meta


def format_report(out_dir: Path) -> str:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    n = len(meta["items"])
    lines = [
        f"Dev run, prompt {meta['prompt_version']}, condition {meta['condition']}, "
        f"precision {meta['dtype']}, commit {meta['env'].get('git_sha')}, {n} items",
        f"retrieval {meta['retrieval_sha256'][:12]} ({meta['retrieval_meta'].get('embedder')})",
        "",
    ]
    for key, m in meta["models"].items():
        if "load_error" in m:
            lines.append(f"{key}: LOAD FAILED: {m['load_error']}")
            continue
        lines.append(
            f"{key}: valid {m['valid']}/{n}, errors {m['errors']}, truncated {m['truncated']}, "
            f"{m['tokens_per_s']} tok/s, {m['total_seconds']} s, peak GiB {m['peak_gib']}"
        )
        left = m.get("allocated_after_unload_gib")
        if left and any(v > 1.0 for v in left.values()):
            lines.append(f"   LEAK: GPU memory still allocated after unload {left}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--chunks", type=Path, required=True, help="data/chunks.jsonl (the law text)")
    r.add_argument("--retrieval", type=Path, required=True, help="output of retrieval_run")
    r.add_argument("--prompt", default=PROMPT_VERSION, choices=sorted(PROMPTS))
    r.add_argument("--manifest", type=Path, default=Path("data/corpus_manifest.json"))
    r.add_argument("--models", default=",".join(MODELS))
    r.add_argument("--dtype", default=DTYPE)
    r.add_argument("--out", type=Path, required=True)
    rep = sub.add_parser("report")
    rep.add_argument("out", type=Path)
    args = p.parse_args(argv)

    if args.cmd == "report":
        print(format_report(args.out))
        return
    dev_path = Path("data/golden/dev.jsonl")
    frozen = Path("data/golden/dev.sha256").read_text(encoding="utf-8").split()[0]
    if file_sha256(dev_path) != frozen:
        sys.exit(f"{dev_path} does not match its frozen hash in data/golden/dev.sha256")
    dev = [json.loads(x) for x in dev_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    chunks = read_chunks(args.chunks)
    verify_chunks(chunks, json.loads(args.manifest.read_text(encoding="utf-8")))
    print(f"chunks verified ({len(chunks)}); {len(dev)} dev items, prompt {args.prompt}")
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        sys.exit(f"unknown models {unknown}; choose from {list(MODELS)}")
    run_dev(
        keys,
        chunks,
        dev,
        args.retrieval,
        args.out,
        args.prompt,
        dtype=args.dtype,
        dev_ids={i["id"] for i in dev},
    )
    print(format_report(args.out))


if __name__ == "__main__":
    main()
