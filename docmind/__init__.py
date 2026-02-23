"""DocMind — RAG-powered document Q&A system using local LLMs via Ollama."""

__version__ = "0.1.0"

from docmind.engine import DocMindEngine
from docmind.models import (
    Chunk,
    DocumentInfo,
    IngestResult,
    QueryResult,
    SearchResult,
)

__all__ = [
    "DocMindEngine",
    "Chunk",
    "DocumentInfo",
    "IngestResult",
    "QueryResult",
    "SearchResult",
]
