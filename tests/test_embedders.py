"""memory.embedders: usable without a vector store, dim from the model, query prompts."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import types

import pytest

from memory.embedders import LocalEmbedder, OpenAIEmbedder, embed_query


def test_importing_embedders_needs_no_vector_store() -> None:
    code = "import sys, memory.embedders; print('pyarrow' in sys.modules, 'lancedb' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_the_lance_module_still_exports_them() -> None:
    pytest.importorskip("pyarrow")
    from memory import episodic_lance

    assert episodic_lance.LocalEmbedder is LocalEmbedder
    assert episodic_lance.embed_query is embed_query


def test_the_lance_store_needs_a_real_embedder() -> None:
    pytest.importorskip("lancedb")
    from memory.episodic_lance import LanceDBEpisodicStore

    with pytest.raises(TypeError, match="embedder"):
        LanceDBEpisodicStore(uri="./unused")  # no silent random vectors


class FakeModel:
    """Stands in for SentenceTransformer: records what it was asked to encode."""

    def __init__(self, name: str, device: str | None = None) -> None:
        self.name, self.calls = name, []

    def get_embedding_dimension(self) -> int:
        return 1024

    def encode(self, texts, prompt=None, convert_to_numpy=True):
        self.calls.append((list(texts), prompt))

        class Out:
            def tolist(self_inner):
                return [[float(len(t))] * 3 for t in texts]

        return Out()


@pytest.fixture
def fake_st(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_local_dim_comes_from_the_model(fake_st) -> None:
    e = LocalEmbedder("Qwen/Qwen3-Embedding-0.6B")
    assert e._model is None
    assert e.dim == 1024 and e._model.name == "Qwen/Qwen3-Embedding-0.6B"


def test_the_query_prompt_goes_on_queries_only(fake_st) -> None:
    e = LocalEmbedder("Qwen/Qwen3-Embedding-0.6B", query_prompt="Instruct: find it\nQuery: ")
    asyncio.run(e.embed(["a note"]))
    asyncio.run(embed_query(e, ["a question"]))
    assert e._model.calls == [(["a note"], None), (["a question"], "Instruct: find it\nQuery: ")]


class PlainEmbedder:
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_without_a_query_form_queries_use_embed() -> None:
    assert asyncio.run(embed_query(PlainEmbedder(), ["q"])) == [[1.0, 0.0]]


def test_openai_dim_follows_the_model_and_dimensions() -> None:
    assert OpenAIEmbedder().dim == 1536
    assert OpenAIEmbedder("text-embedding-3-large").dim == 3072
    assert OpenAIEmbedder("text-embedding-3-large", dimensions=256).dim == 256


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed",
)
def test_a_real_model_reports_its_own_dim() -> None:
    e = LocalEmbedder()
    try:
        assert e.dim == 384
    except OSError:  # model not downloaded and no network
        pytest.skip("model not available offline")
    a, b = asyncio.run(e.embed(["mutex", "mutual exclusion lock"]))
    assert len(a) == 384
