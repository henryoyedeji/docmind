# DocMind

A RAG-powered document Q&A system using local LLMs and embeddings via [Ollama](https://ollama.com). Ingest documents, chunk them intelligently, store embeddings in-memory, and answer questions grounded in your data — all running locally with zero cloud dependencies.

## Features

- **Local-first** — runs entirely on your machine via Ollama, no API keys needed
- **Multiple chunking strategies** — fixed-size, sentence-based, and paragraph-based splitting
- **In-memory vector store** — cosine-similarity search with numpy, zero external databases
- **Streaming responses** — async generator support for real-time token streaming
- **Document management** — ingest, list, and delete documents with full metadata tracking
- **Async throughout** — built on httpx and asyncio for high-throughput pipelines
- **Type-safe** — Pydantic models for every input/output boundary

## Architecture

```mermaid
graph TB
    subgraph Ingestion
        A[Document Text] --> B[Chunker]
        B --> C[Chunks]
        C --> D[Embedding Client]
        D --> E[Embeddings]
        E --> F[Vector Store]
        C --> F
    end

    subgraph Query
        G[User Question] --> H[Embedding Client]
        H --> I[Query Embedding]
        I --> J[Vector Store Search]
        J --> K[Top-K Chunks]
        K --> L[Prompt Builder]
        G --> L
        L --> M[LLM via Ollama]
        M --> N[Answer + Sources]
    end

    subgraph Storage
        F --> O[(In-Memory Index)]
        J --> O
    end

    style A fill:#e1f5fe
    style G fill:#e8f5e9
    style N fill:#fff3e0
    style O fill:#f3e5f5
```

## Installation

```bash
# Clone and install in development mode
cd projects/docmind
pip install -e ".[dev]"

# Ensure Ollama is running with required models
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

## Quick Start

```python
import asyncio
from docmind import DocMindEngine

async def main():
    engine = DocMindEngine()

    # Ingest a document
    result = await engine.ingest(
        text="Retrieval-Augmented Generation (RAG) combines retrieval and generation...",
        doc_id="rag-overview",
        metadata={"source": "research-paper", "author": "example"},
    )
    print(f"Ingested {result.chunks_count} chunks")

    # Query the knowledge base
    answer = await engine.query("What is RAG?")
    print(answer.answer)
    print(f"Sources: {[s.doc_id for s in answer.sources]}")

    # Stream a response
    async for token in engine.stream_query("Explain RAG architecture"):
        print(token, end="", flush=True)

    # Manage documents
    docs = engine.list_documents()
    engine.delete_document("rag-overview")

asyncio.run(main())
```

## Configuration

| Parameter       | Default                  | Description                      |
| --------------- | ------------------------ | -------------------------------- |
| `model`         | `qwen2.5:14b`            | Ollama model for text generation |
| `embed_model`   | `nomic-embed-text`       | Ollama model for embeddings      |
| `ollama_url`    | `http://localhost:11434` | Ollama API base URL              |
| `chunk_size`    | `512`                    | Characters per chunk             |
| `chunk_overlap` | `50`                     | Overlap between chunks           |

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
docmind/
├── __init__.py        # Package init, version
├── engine.py          # Core RAG engine orchestration
├── chunker.py         # Text chunking strategies
├── vectorstore.py     # In-memory vector store with cosine search
├── embeddings.py      # Ollama embedding client
├── models.py          # Pydantic data models
├── prompts.py         # RAG prompt templates
tests/
├── __init__.py
├── test_engine.py     # Engine integration tests (mocked Ollama)
├── test_chunker.py    # Chunking strategy tests
└── test_vectorstore.py # Vector store tests
```

## License

MIT
