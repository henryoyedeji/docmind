"""RAG prompt templates for DocMind."""

from __future__ import annotations

from docmind.models import Chunk

SYSTEM_PROMPT = (
    "You are DocMind, an expert document analyst. Answer questions accurately "
    "using ONLY the provided context. If the context does not contain enough "
    "information to answer the question, say so clearly. Do not make up facts. "
    "Cite the relevant source chunks when possible."
)


def build_qa_prompt(question: str, context_chunks: list[Chunk]) -> str:
    """Build a RAG question-answering prompt.

    Args:
        question: The user's question.
        context_chunks: Retrieved chunks to ground the answer.

    Returns:
        A formatted prompt string for the LLM.
    """
    context_parts: list[str] = []
    for i, chunk in enumerate(context_chunks, 1):
        source_label = chunk.metadata.get("source", chunk.doc_id)
        context_parts.append(f"[Source {i} — {source_label}]\n{chunk.text}")

    context_block = "\n\n".join(context_parts) if context_parts else "(No context available)"

    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"--- CONTEXT ---\n{context_block}\n--- END CONTEXT ---\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def build_summary_prompt(text: str) -> str:
    """Build a summarisation prompt.

    Args:
        text: The text to summarise.

    Returns:
        A formatted prompt string for the LLM.
    """
    return (
        "You are DocMind, an expert summariser. Provide a clear, concise summary "
        "of the following text. Preserve key facts and structure.\n\n"
        f"--- TEXT ---\n{text}\n--- END TEXT ---\n\n"
        "Summary:"
    )
