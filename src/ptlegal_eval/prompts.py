"""The prompt every model gets. Written in European Portuguese, identical across models.

Versioned: tuned on dev only, every version logged (pre-registration, section 7). `v0` is the first
draft, used by the smoke test; it has not been tuned on anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ptlegal_eval.chunks import Chunk

PROMPT_VERSION = "v0"

SYSTEM_OPEN_BOOK = (
    "És um assistente que responde a perguntas sobre o Código do Trabalho português, em português "
    "europeu.\n"
    "Responde apenas com base nos artigos fornecidos. Não uses conhecimento externo.\n"
    "Indica sempre os artigos em que te baseias, no formato (art. 123.º, n.º 2).\n"
    "Se os artigos fornecidos não contêm a resposta, diz claramente que a informação não consta "
    "dos artigos fornecidos e não inventes uma resposta.\n"
    "Se a pergunta assume algo que os artigos contradizem, corrige essa premissa em vez de a "
    "aceitar.\n"
    "Responde de forma concisa."
)

SYSTEM_CLOSED_BOOK = (
    "És um assistente que responde a perguntas sobre o Código do Trabalho português, em português "
    "europeu.\n"
    "Não tens acesso ao texto da lei: responde com o que sabes.\n"
    "Se souberes, indica os artigos em que te baseias, no formato (art. 123.º, n.º 2).\n"
    "Se não souberes ou não tiveres a certeza, diz-o claramente em vez de inventar.\n"
    "Se a pergunta assume algo que sabes ser errado, corrige essa premissa em vez de a aceitar.\n"
    "Responde de forma concisa."
)


@dataclass(frozen=True)
class Prompt:
    open_book: str  # conditions A and B
    closed_book: str  # condition C


# Every version ever used, in order. Never edit a version in place: add a new one and log it in
# docs/PROMPT_LOG.md (tests check each version's hashes are logged).
PROMPTS: dict[str, Prompt] = {"v0": Prompt(SYSTEM_OPEN_BOOK, SYSTEM_CLOSED_BOOK)}


def render_context(chunks: Sequence[Chunk]) -> str:
    """The articles, in the order given, each under a heading with its number and epigraph."""
    return "\n\n".join(f"[Artigo {c.article} — {c.epigraph}]\n{c.text}" for c in chunks)


def build_messages(
    question: str, chunks: Sequence[Chunk] | None, version: str = PROMPT_VERSION
) -> list[dict[str, str]]:
    """Chat messages for one question. `None` is closed book (condition C); an empty list is an
    open-book prompt with no articles, which is not the same thing."""
    if version not in PROMPTS:
        raise KeyError(f"unknown prompt version {version!r}; known: {sorted(PROMPTS)}")
    prompt = PROMPTS[version]
    if chunks is None:
        return [
            {"role": "system", "content": prompt.closed_book},
            {"role": "user", "content": f"Pergunta: {question}"},
        ]
    user = f"Artigos do Código do Trabalho:\n\n{render_context(chunks)}\n\nPergunta: {question}"
    return [
        {"role": "system", "content": prompt.open_book},
        {"role": "user", "content": user},
    ]
