"""Pydantic data models for the DocMind pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single chunk of text extracted from a document."""

    text: str
    index: int
    doc_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    """A chunk returned from a vector similarity search."""

    chunk: Chunk
    score: float
    doc_id: str


class IngestResult(BaseModel):
    """Result of ingesting a document into the vector store."""

    doc_id: str
    chunks_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    """Result of a RAG query, including the answer and source chunks."""

    answer: str
    sources: list[SearchResult]
    model: str
    latency_ms: float


class DocumentInfo(BaseModel):
    """Metadata about a stored document."""

    doc_id: str
    chunks_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
