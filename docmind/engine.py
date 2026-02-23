"""Core RAG engine orchestrating chunking, embedding, storage, and generation."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from docmind.chunker import ChunkStrategy, chunk_text
from docmind.embeddings import EmbeddingClient
from docmind.models import DocumentInfo, IngestResult, QueryResult, SearchResult
from docmind.prompts import build_qa_prompt
from docmind.vectorstore import VectorStore


class DocMindEngine:
    """High-level RAG engine that wires together chunking, embeddings, vector
    storage, and LLM generation.

    Args:
        model: Ollama model name for text generation.
        embed_model: Ollama model name for embedding generation.
        ollama_url: Base URL of the Ollama server.
        chunk_size: Target size (in characters) for text chunks.
        chunk_overlap: Overlap between consecutive chunks.
        chunk_strategy: Chunking strategy to apply.
    """

    def __init__(
        self,
        model: str = "qwen2.5:14b",
        embed_model: str = "nomic-embed-text",
        ollama_url: str = "http://localhost:11434",
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        chunk_strategy: ChunkStrategy = ChunkStrategy.FIXED,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy

        self._embed_client = EmbeddingClient(model=embed_model, ollama_url=self.ollama_url)
        self._store = VectorStore()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    async def ingest(
        self,
        text: str,
        doc_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        """Ingest a document: chunk, embed, and store.

        Args:
            text: Raw document text.
            doc_id: Unique identifier for the document.
            metadata: Optional metadata dict attached to every chunk.

        Returns:
            An IngestResult summarising what was stored.
        """
        meta = metadata or {}

        chunks = chunk_text(
            text,
            doc_id=doc_id,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
            strategy=self.chunk_strategy,
            metadata=meta,
        )

        if not chunks:
            return IngestResult(doc_id=doc_id, chunks_count=0, metadata=meta)

        embeddings = await self._embed_client.embed_batch([c.text for c in chunks])

        self._store.add(doc_id=doc_id, chunks=chunks, embeddings=embeddings, metadata=meta)

        return IngestResult(doc_id=doc_id, chunks_count=len(chunks), metadata=meta)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    async def query(self, question: str, top_k: int = 3) -> QueryResult:
        """Answer a question using RAG.

        1. Embed the question.
        2. Retrieve the top-k most relevant chunks.
        3. Build a grounded prompt and call the LLM.

        Args:
            question: The user's question.
            top_k: Number of context chunks to retrieve.

        Returns:
            A QueryResult with the answer, sources, and timing info.
        """
        start = time.perf_counter()

        query_embedding = await self._embed_client.embed(question)
        results: list[SearchResult] = self._store.search(query_embedding, top_k=top_k)

        context_chunks = [r.chunk for r in results]
        prompt = build_qa_prompt(question, context_chunks)

        answer = await self._generate(prompt)

        latency_ms = (time.perf_counter() - start) * 1000

        return QueryResult(
            answer=answer,
            sources=results,
            model=self.model,
            latency_ms=round(latency_ms, 2),
        )

    async def stream_query(self, question: str, top_k: int = 3) -> AsyncGenerator[str]:
        """Stream an answer token-by-token using RAG.

        Same retrieval pipeline as `query`, but yields tokens as they arrive
        from the Ollama streaming API.

        Args:
            question: The user's question.
            top_k: Number of context chunks to retrieve.

        Yields:
            String tokens as they are generated.
        """
        query_embedding = await self._embed_client.embed(question)
        results = self._store.search(query_embedding, top_k=top_k)

        context_chunks = [r.chunk for r in results]
        prompt = build_qa_prompt(question, context_chunks)

        async for token in self._stream_generate(prompt):
            yield token

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and its chunks from the store.

        Args:
            doc_id: The document to remove.

        Returns:
            True if the document was found and removed, False otherwise.
        """
        return self._store.delete(doc_id)

    def list_documents(self) -> list[DocumentInfo]:
        """List all ingested documents.

        Returns:
            A list of DocumentInfo objects.
        """
        return self._store.list_docs()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _generate(self, prompt: str) -> str:
        """Call Ollama's generate API (non-streaming)."""
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
            )
            response.raise_for_status()
            return response.json()["response"]

    async def _stream_generate(self, prompt: str) -> AsyncGenerator[str]:
        """Call Ollama's generate API with streaming enabled."""
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST",
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                },
            ) as response:
                response.raise_for_status()
                import json as _json

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = _json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
