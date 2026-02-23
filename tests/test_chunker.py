"""Tests for docmind.chunker."""

from __future__ import annotations

import pytest

from docmind.chunker import ChunkStrategy, chunk_text


class TestFixedChunking:
    """Tests for the fixed-size chunking strategy."""

    def test_basic_fixed_chunks(self) -> None:
        text = "a" * 100
        chunks = chunk_text(text, doc_id="doc1", chunk_size=30, overlap=0)
        assert len(chunks) == 4  # 30 + 30 + 30 + 10
        assert all(c.doc_id == "doc1" for c in chunks)
        assert chunks[0].index == 0
        assert chunks[-1].index == 3

    def test_fixed_chunks_with_overlap(self) -> None:
        text = "a" * 100
        chunks = chunk_text(text, doc_id="doc1", chunk_size=40, overlap=10)
        # step = 30, so positions: 0, 30, 60, 90 → 4 chunks
        assert len(chunks) == 4
        assert len(chunks[0].text) == 40
        assert len(chunks[-1].text) == 10

    def test_small_text_single_chunk(self) -> None:
        text = "Hello world"
        chunks = chunk_text(text, doc_id="doc1", chunk_size=512, overlap=50)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world"

    def test_metadata_propagation(self) -> None:
        text = "Some text content here"
        meta = {"source": "test", "author": "unit"}
        chunks = chunk_text(text, doc_id="doc1", metadata=meta)
        assert all(c.metadata == meta for c in chunks)

    def test_empty_text_returns_empty(self) -> None:
        assert chunk_text("", doc_id="doc1") == []
        assert chunk_text("   ", doc_id="doc1") == []


class TestSentenceChunking:
    """Tests for the sentence-based chunking strategy."""

    def test_sentence_boundaries(self) -> None:
        text = (
            "First sentence. Second sentence. Third sentence. "
            "Fourth sentence. Fifth sentence."
        )
        chunks = chunk_text(
            text,
            doc_id="doc1",
            chunk_size=60,
            overlap=0,
            strategy=ChunkStrategy.SENTENCE,
        )
        assert len(chunks) >= 2
        # Each chunk should contain complete sentences
        for chunk in chunks:
            assert chunk.text.strip()

    def test_single_sentence(self) -> None:
        text = "Just one sentence here."
        chunks = chunk_text(
            text, doc_id="doc1", chunk_size=100, overlap=0, strategy=ChunkStrategy.SENTENCE
        )
        assert len(chunks) == 1
        assert chunks[0].text.strip() == text


class TestParagraphChunking:
    """Tests for the paragraph-based chunking strategy."""

    def test_paragraph_splitting(self) -> None:
        text = "Paragraph one content.\n\nParagraph two content.\n\nParagraph three content."
        chunks = chunk_text(
            text,
            doc_id="doc1",
            chunk_size=30,
            overlap=0,
            strategy=ChunkStrategy.PARAGRAPH,
        )
        assert len(chunks) >= 2

    def test_single_paragraph(self) -> None:
        text = "All in one paragraph with no double newlines."
        chunks = chunk_text(
            text, doc_id="doc1", chunk_size=500, overlap=0, strategy=ChunkStrategy.PARAGRAPH
        )
        assert len(chunks) == 1
        assert chunks[0].text.strip() == text
