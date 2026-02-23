"""Embedding generation via Ollama's embedding API."""

from __future__ import annotations

import math

import httpx
import numpy as np


class EmbeddingClient:
    """Async client for generating embeddings through Ollama.

    Args:
        model: Name of the Ollama embedding model.
        ollama_url: Base URL of the Ollama server.
        timeout: HTTP request timeout in seconds.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        ollama_url: str = "http://localhost:11434",
        *,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.timeout = timeout

    async def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text.

        Args:
            text: The input text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            httpx.HTTPStatusError: If the Ollama API returns an error.
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.model, "input": text},
            )
            response.raise_for_status()
            data = response.json()
            return data["embeddings"][0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Uses Ollama's batch embedding endpoint for efficiency.

        Args:
            texts: A list of input texts to embed.

        Returns:
            A list of embedding vectors, one per input text.

        Raises:
            httpx.HTTPStatusError: If the Ollama API returns an error.
        """
        if not texts:
            return []

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.model, "input": texts},
            )
            response.raise_for_status()
            data = response.json()
            return data["embeddings"]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute the cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in the range [-1, 1].

    Raises:
        ValueError: If vectors have different lengths or are zero-length.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("Cannot compute cosine similarity of zero-length vectors")

    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)

    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = float(np.dot(va, vb) / (norm_a * norm_b))
    # Clamp to [-1, 1] to handle floating-point drift
    return max(-1.0, min(1.0, similarity))
