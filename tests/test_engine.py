"""Tests for docmind.engine with mocked Ollama responses."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from docmind.engine import DocMindEngine
from docmind.models import DocumentInfo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMBED_DIM = 4
_DUMMY_REQUEST = httpx.Request("POST", "http://localhost:11434/api/test")


def _fake_embed_response(inputs: int = 1) -> httpx.Response:
    """Build a fake Ollama /api/embed response."""
    embeddings = [[float(i)] * EMBED_DIM for i in range(inputs)]
    return httpx.Response(200, json={"embeddings": embeddings}, request=_DUMMY_REQUEST)


def _fake_generate_response(text: str = "Test answer") -> httpx.Response:
    """Build a fake Ollama /api/generate response."""
    return httpx.Response(200, json={"response": text, "done": True}, request=_DUMMY_REQUEST)


class _FakeAsyncClient:
    """Minimal fake to intercept httpx.AsyncClient.post calls."""

    def __init__(self, post_side_effects: list) -> None:
        self._effects = iter(post_side_effects)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, url: str, *, json: dict | None = None, **kwargs) -> httpx.Response:
        return next(self._effects)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIngest:
    @pytest.mark.asyncio
    async def test_ingest_creates_chunks(self) -> None:
        engine = DocMindEngine(chunk_size=20, chunk_overlap=0)
        text = "Hello world. " * 10  # ~130 chars → multiple chunks

        effects = [_fake_embed_response(inputs=7)]  # embed_batch
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient(effects)):
            result = await engine.ingest(text, doc_id="doc1", metadata={"source": "test"})

        assert result.doc_id == "doc1"
        assert result.chunks_count > 0
        assert result.metadata == {"source": "test"}

    @pytest.mark.asyncio
    async def test_ingest_empty_text(self) -> None:
        engine = DocMindEngine()
        # Empty text should not call Ollama at all
        result = await engine.ingest("", doc_id="empty")
        assert result.chunks_count == 0

    @pytest.mark.asyncio
    async def test_ingest_replaces_existing_document(self) -> None:
        engine = DocMindEngine(chunk_size=20, chunk_overlap=0)

        effects_1 = [_fake_embed_response(inputs=3)]
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient(effects_1)):
            await engine.ingest("AAA " * 15, doc_id="doc1")

        effects_2 = [_fake_embed_response(inputs=5)]
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient(effects_2)):
            await engine.ingest("BBB " * 25, doc_id="doc1")

        docs = engine.list_documents()
        assert len(docs) == 1
        assert docs[0].doc_id == "doc1"


class TestQuery:
    @pytest.mark.asyncio
    async def test_query_returns_answer_and_sources(self) -> None:
        engine = DocMindEngine(chunk_size=50, chunk_overlap=0)

        text = "Python is a programming language. " * 5

        # Compute actual chunk count to match the embed mock
        from docmind.chunker import chunk_text
        n_chunks = len(chunk_text(text, doc_id="doc1", chunk_size=50, overlap=0))

        # Ingest first
        embed_ingest = _fake_embed_response(inputs=n_chunks)
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient([embed_ingest])):
            await engine.ingest(text, doc_id="doc1")

        # Query: embed call + generate call
        embed_query = _fake_embed_response(inputs=1)
        generate = _fake_generate_response("Python is great!")
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient([embed_query, generate])):
            result = await engine.query("What is Python?", top_k=2)

        assert result.answer == "Python is great!"
        assert result.model == "qwen2.5:14b"
        assert result.latency_ms > 0
        assert len(result.sources) <= 2

    @pytest.mark.asyncio
    async def test_query_empty_store(self) -> None:
        engine = DocMindEngine()

        embed_query = _fake_embed_response(inputs=1)
        generate = _fake_generate_response("I don't have context.")
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient([embed_query, generate])):
            result = await engine.query("Random question")

        assert result.answer == "I don't have context."
        assert result.sources == []


class TestDocumentManagement:
    @pytest.mark.asyncio
    async def test_list_documents(self) -> None:
        engine = DocMindEngine(chunk_size=50, chunk_overlap=0)

        for name in ("doc-a", "doc-b"):
            effects = [_fake_embed_response(inputs=1)]
            with patch("httpx.AsyncClient", return_value=_FakeAsyncClient(effects)):
                await engine.ingest(f"Content of {name}", doc_id=name)

        docs = engine.list_documents()
        assert len(docs) == 2
        ids = {d.doc_id for d in docs}
        assert ids == {"doc-a", "doc-b"}

    @pytest.mark.asyncio
    async def test_delete_document(self) -> None:
        engine = DocMindEngine(chunk_size=50, chunk_overlap=0)

        effects = [_fake_embed_response(inputs=1)]
        with patch("httpx.AsyncClient", return_value=_FakeAsyncClient(effects)):
            await engine.ingest("Some content", doc_id="doc1")

        assert engine.delete_document("doc1") is True
        assert engine.list_documents() == []

    def test_delete_nonexistent_document(self) -> None:
        engine = DocMindEngine()
        assert engine.delete_document("ghost") is False
