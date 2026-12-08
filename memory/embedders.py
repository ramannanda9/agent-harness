"""
Text embedders — pluggable, with no vector-store dependency.

Importing this module needs nothing beyond the standard library; each embedder
imports its backend (sentence-transformers, openai) on first use. Any store can
use them: LanceDBEpisodicStore, or a plain SQLite table with a cosine scan.

  - LocalEmbedder:  sentence-transformers on this machine, no API cost
  - OpenAIEmbedder: OpenAI's API, costs money
  - MockEmbedder:   random vectors, for tests

Queries vs documents: some models (Qwen3-Embedding, E5, BGE) want an
instruction on the query only, e.g. "Instruct: <task>\\nQuery: ". Store text
with `embed` (documents) and search with `embed_query(embedder, texts)`, which
uses the embedder's own `embed_query` when it has one.
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# ── Embedding dimension constants ─────────────────────────────────────────────
DIM_MINI = 384  # all-MiniLM-L6-v2 — fast, good quality
DIM_LARGE = 768  # all-mpnet-base-v2 — slower, better quality
DIM_OPENAI = 1536  # text-embedding-3-small
DIM_MOCK = 64  # for tests

OPENAI_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


@runtime_checkable
class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


async def embed_query(embedder: Embedder, texts: list[str]) -> list[list[float]]:
    """Embed search queries: the embedder's query form when it has one (an
    instruction prefix, say), otherwise its plain `embed`."""
    query = getattr(embedder, "embed_query", None)
    return await (query(texts) if query is not None else embedder.embed(texts))


class MockEmbedder:
    """Random embeddings — for tests and local dev without ML deps."""

    dim = DIM_MOCK

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[random.gauss(0, 1) for _ in range(self.dim)] for _ in texts]


class LocalEmbedder:
    """
    sentence-transformers — zero API cost, runs on CPU.
    pip install "agent-harness[embed]"
    First use downloads the model (~90MB for MiniLM). Calls run in an executor.

    `dim` comes from the model itself, so any sentence-transformers model works.
    `query_prompt` is prepended to queries only (embed_query), for models
    trained with instructions:

        LocalEmbedder(
            "Qwen/Qwen3-Embedding-0.6B",
            query_prompt="Instruct: Given a question, find related notes\\nQuery: ",
        )
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        query_prompt: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.query_prompt = query_prompt
        self._device = device
        self._model: Any = None  # lazy load

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
            logger.info("Loaded embedding model: %s (dim=%d)", self.model_name, self.dim)
        return self._model

    @property
    def dim(self) -> int:
        """The model's output size. Loads the model if it isn't loaded yet."""
        model = self._load()
        if hasattr(model, "get_embedding_dimension"):  # sentence-transformers 6+
            return int(model.get_embedding_dimension())
        return int(model.get_sentence_embedding_dimension())

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._encode(texts, None)

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        return await self._encode(texts, self.query_prompt)

    async def _encode(self, texts: list[str], prompt: str | None) -> list[list[float]]:
        model = self._load()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: model.encode(texts, prompt=prompt, convert_to_numpy=True).tolist(),
        )


class OpenAIEmbedder:
    """
    OpenAI embeddings — higher quality, costs money.
    pip install openai
    Batched: max 2048 texts per API call. `dimensions` shortens text-embedding-3
    vectors (the API's own parameter); `dim` follows it.
    """

    def __init__(
        self, model: str = "text-embedding-3-small", dimensions: int | None = None
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self.dim = dimensions or OPENAI_DIMS.get(model, DIM_OPENAI)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        import openai

        client = openai.AsyncOpenAI()
        all_embeddings = []
        for i in range(0, len(texts), 2048):
            chunk = texts[i : i + 2048]
            if self._dimensions:
                resp = await client.embeddings.create(
                    input=chunk, model=self._model, dimensions=self._dimensions
                )
            else:
                resp = await client.embeddings.create(input=chunk, model=self._model)
            all_embeddings.extend([e.embedding for e in resp.data])
        return all_embeddings
