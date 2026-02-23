"""Tests for docmind.vectorstore and cosine similarity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from docmind.embeddings import cosine_similarity
from docmind.models import Chunk
from docmind.vectorstore import VectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunks(doc_id: str, n: int) -> list[Chunk]:
    return [Chunk(text=f"chunk {i}", index=i, doc_id=doc_id) for i in range(n)]


def _make_embeddings(n: int, dim: int = 4) -> list[list[float]]:
    """Generate deterministic embeddings for testing."""
    rng = np.random.default_rng(seed=42)
    return [rng.standard_normal(dim).tolist() for _ in range(n)]


# ---------------------------------------------------------------------------
# VectorStore tests
# ---------------------------------------------------------------------------


class TestVectorStoreAdd:
    def test_add_stores_chunks(self) -> None:
        store = VectorStore()
        chunks = _make_chunks("doc1", 3)
        embeddings = _make_embeddings(3)
        store.add("doc1", chunks, embeddings)

        assert store.total_chunks == 3
        docs = store.list_docs()
        assert len(docs) == 1
        assert docs[0].doc_id == "doc1"
        assert docs[0].chunks_count == 3

    def test_add_replaces_existing_doc(self) -> None:
        store = VectorStore()
        store.add("doc1", _make_chunks("doc1", 3), _make_embeddings(3))
        store.add("doc1", _make_chunks("doc1", 5), _make_embeddings(5))

        assert store.total_chunks == 5
        docs = store.list_docs()
        assert len(docs) == 1
        assert docs[0].chunks_count == 5

    def test_add_mismatched_lengths_raises(self) -> None:
        store = VectorStore()
        with pytest.raises(ValueError, match="mismatch"):
            store.add("doc1", _make_chunks("doc1", 3), _make_embeddings(2))


class TestVectorStoreSearch:
    def test_search_returns_sorted_results(self) -> None:
        store = VectorStore()
        # Create embeddings where first chunk is most similar to query
        chunks = _make_chunks("doc1", 3)
        embeddings = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]]
        store.add("doc1", chunks, embeddings)

        results = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0].score > results[1].score
        assert results[0].chunk.index == 0  # most similar

    def test_search_empty_store_returns_empty(self) -> None:
        store = VectorStore()
        results = store.search([1.0, 0.0, 0.0], top_k=3)
        assert results == []

    def test_search_respects_top_k(self) -> None:
        store = VectorStore()
        store.add("doc1", _make_chunks("doc1", 10), _make_embeddings(10))
        results = store.search(_make_embeddings(1)[0], top_k=3)
        assert len(results) == 3


class TestVectorStoreDelete:
    def test_delete_existing_doc(self) -> None:
        store = VectorStore()
        store.add("doc1", _make_chunks("doc1", 3), _make_embeddings(3))
        store.add("doc2", _make_chunks("doc2", 2), _make_embeddings(2))

        result = store.delete("doc1")
        assert result is True
        assert store.total_chunks == 2
        assert len(store.list_docs()) == 1
        assert store.list_docs()[0].doc_id == "doc2"

    def test_delete_nonexistent_doc_returns_false(self) -> None:
        store = VectorStore()
        assert store.delete("ghost") is False

    def test_delete_then_search_excludes_deleted(self) -> None:
        store = VectorStore()
        store.add("doc1", _make_chunks("doc1", 3), [[1, 0, 0, 0]] * 3)
        store.add("doc2", _make_chunks("doc2", 2), [[0, 1, 0, 0]] * 2)

        store.delete("doc1")
        results = store.search([1, 0, 0, 0], top_k=5)
        assert all(r.doc_id == "doc2" for r in results)


# ---------------------------------------------------------------------------
# Cosine similarity tests
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    def test_identical_vectors(self) -> None:
        vec = [1.0, 2.0, 3.0]
        assert cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        assert cosine_similarity([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)

    def test_opposite_vectors(self) -> None:
        assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="mismatch"):
            cosine_similarity([1, 2], [1, 2, 3])

    def test_zero_vector_returns_zero(self) -> None:
        assert cosine_similarity([0, 0, 0], [1, 2, 3]) == pytest.approx(0.0)

    def test_known_similarity(self) -> None:
        a = [1.0, 1.0]
        b = [1.0, 0.0]
        # cos(45°) ≈ 0.7071
        expected = 1.0 / math.sqrt(2)
        assert cosine_similarity(a, b) == pytest.approx(expected, rel=1e-6)
