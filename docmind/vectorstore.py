"""In-memory vector store with cosine similarity search."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from docmind.models import Chunk, DocumentInfo, SearchResult


class VectorStore:
    """In-memory vector index supporting add, search, and delete operations.

    Stores document chunks alongside their embedding vectors and performs
    brute-force cosine similarity search via numpy.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._embeddings: list[np.ndarray] = []
        self._doc_meta: dict[str, _DocRecord] = {}

    def add(
        self,
        doc_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add document chunks and their embeddings to the store.

        Args:
            doc_id: Unique document identifier.
            chunks: List of text chunks from the document.
            embeddings: Corresponding embedding vectors (same length as chunks).
            metadata: Optional metadata for the document.

        Raises:
            ValueError: If chunks and embeddings have different lengths.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks/embeddings length mismatch: {len(chunks)} vs {len(embeddings)}"
            )

        # Remove existing document with the same id before re-adding
        if doc_id in self._doc_meta:
            self.delete(doc_id)

        start_idx = len(self._chunks)
        self._chunks.extend(chunks)
        self._embeddings.extend(np.array(e, dtype=np.float64) for e in embeddings)

        self._doc_meta[doc_id] = _DocRecord(
            doc_id=doc_id,
            start_idx=start_idx,
            count=len(chunks),
            metadata=metadata or {},
            created_at=datetime.now(timezone.utc),
        )

    def search(self, query_embedding: list[float], top_k: int = 3) -> list[SearchResult]:
        """Find the top-k most similar chunks to a query embedding.

        Args:
            query_embedding: The embedding vector of the query.
            top_k: Number of results to return.

        Returns:
            A list of SearchResult objects sorted by descending similarity.
        """
        if not self._embeddings:
            return []

        query_vec = np.array(query_embedding, dtype=np.float64)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0.0:
            return []

        # Stack all embeddings into a matrix for vectorised similarity
        matrix = np.stack(self._embeddings)
        norms = np.linalg.norm(matrix, axis=1)

        # Avoid division by zero
        safe_norms = np.where(norms == 0, 1.0, norms)
        similarities = matrix @ query_vec / (safe_norms * query_norm)

        # Zero-out any entries whose original norm was 0
        similarities = np.where(norms == 0, 0.0, similarities)

        # Get top-k indices
        k = min(top_k, len(similarities))
        if k == 0:
            return []
        if k >= len(similarities):
            # No need to partition — just sort everything
            top_indices = np.argsort(-similarities)[:k]
        else:
            top_indices = np.argpartition(-similarities, k)[:k]
            top_indices = top_indices[np.argsort(-similarities[top_indices])]

        return [
            SearchResult(
                chunk=self._chunks[idx],
                score=float(similarities[idx]),
                doc_id=self._chunks[idx].doc_id,
            )
            for idx in top_indices
        ]

    def delete(self, doc_id: str) -> bool:
        """Remove all chunks belonging to a document.

        Args:
            doc_id: The document identifier to remove.

        Returns:
            True if the document was found and removed, False otherwise.
        """
        if doc_id not in self._doc_meta:
            return False

        # Rebuild lists excluding the target document
        keep = [(c, e) for c, e in zip(self._chunks, self._embeddings) if c.doc_id != doc_id]

        if keep:
            self._chunks, self._embeddings = map(list, zip(*keep))
        else:
            self._chunks = []
            self._embeddings = []

        del self._doc_meta[doc_id]

        # Recompute start indices for remaining doc records
        self._rebuild_indices()
        return True

    def list_docs(self) -> list[DocumentInfo]:
        """List all documents stored in the index.

        Returns:
            A list of DocumentInfo objects.
        """
        return [
            DocumentInfo(
                doc_id=rec.doc_id,
                chunks_count=rec.count,
                metadata=rec.metadata,
                created_at=rec.created_at,
            )
            for rec in self._doc_meta.values()
        ]

    @property
    def total_chunks(self) -> int:
        """Total number of chunks across all documents."""
        return len(self._chunks)

    def _rebuild_indices(self) -> None:
        """Recompute internal index offsets after a mutation."""
        idx = 0
        for doc_id in list(self._doc_meta):
            rec = self._doc_meta[doc_id]
            count = sum(1 for c in self._chunks if c.doc_id == doc_id)
            self._doc_meta[doc_id] = _DocRecord(
                doc_id=rec.doc_id,
                start_idx=idx,
                count=count,
                metadata=rec.metadata,
                created_at=rec.created_at,
            )
            idx += count


class _DocRecord:
    """Internal bookkeeping record for a stored document."""

    __slots__ = ("doc_id", "start_idx", "count", "metadata", "created_at")

    def __init__(
        self,
        doc_id: str,
        start_idx: int,
        count: int,
        metadata: dict[str, Any],
        created_at: datetime,
    ) -> None:
        self.doc_id = doc_id
        self.start_idx = start_idx
        self.count = count
        self.metadata = metadata
        self.created_at = created_at
