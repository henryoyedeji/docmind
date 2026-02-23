"""Text chunking strategies for document ingestion."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from docmind.models import Chunk


class ChunkStrategy(StrEnum):
    """Available chunking strategies."""

    FIXED = "fixed"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"


def chunk_text(
    text: str,
    doc_id: str,
    *,
    chunk_size: int = 512,
    overlap: int = 50,
    strategy: ChunkStrategy = ChunkStrategy.FIXED,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Split text into chunks using the specified strategy.

    Args:
        text: The raw text to chunk.
        doc_id: Identifier of the source document.
        chunk_size: Target chunk size (characters for fixed, unused for paragraph).
        overlap: Overlap between consecutive chunks in characters.
        strategy: Chunking strategy to use.
        metadata: Optional metadata to attach to each chunk.

    Returns:
        A list of Chunk objects.
    """
    if not text or not text.strip():
        return []

    meta = metadata or {}

    match strategy:
        case ChunkStrategy.FIXED:
            segments = _fixed_chunks(text, chunk_size, overlap)
        case ChunkStrategy.SENTENCE:
            segments = _sentence_chunks(text, chunk_size, overlap)
        case ChunkStrategy.PARAGRAPH:
            segments = _paragraph_chunks(text, chunk_size, overlap)

    return [
        Chunk(text=segment, index=i, doc_id=doc_id, metadata=meta)
        for i, segment in enumerate(segments)
        if segment.strip()
    ]


def _fixed_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed-size character chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    segments: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        segments.append(text[start:end])
        start += chunk_size - overlap
    return segments


def _sentence_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks at sentence boundaries, respecting target size.

    Sentences are accumulated until the target chunk_size is reached,
    then a new chunk begins with the last `overlap` characters carried over.
    """
    sentence_pattern = re.compile(r"(?<=[.!?])\s+")
    sentences = sentence_pattern.split(text)

    segments: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        added_len = len(sentence) + (1 if current else 0)

        if current_len + added_len > chunk_size and current:
            chunk_text_joined = " ".join(current)
            segments.append(chunk_text_joined)

            # Build overlap from tail of current chunk
            overlap_text = chunk_text_joined[-overlap:] if overlap > 0 else ""
            current = [overlap_text, sentence] if overlap_text else [sentence]
            current_len = sum(len(s) for s in current) + len(current) - 1
        else:
            current.append(sentence)
            current_len += added_len

    if current:
        segments.append(" ".join(current))

    return segments


def _paragraph_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text on paragraph boundaries (double newlines).

    Short paragraphs are merged to approach target chunk_size.
    """
    raw_paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    if not paragraphs:
        return []

    segments: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        added_len = len(para) + (2 if current else 0)  # \n\n separator

        if current_len + added_len > chunk_size and current:
            chunk_joined = "\n\n".join(current)
            segments.append(chunk_joined)

            # Carry overlap text into next chunk
            if overlap > 0:
                tail = chunk_joined[-overlap:]
                current = [tail, para]
                current_len = len(tail) + 2 + len(para)
            else:
                current = [para]
                current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        segments.append("\n\n".join(current))

    return segments
