# RAG Agent — Terminal Q&A over your own documents

A small, test-driven **retrieval-augmented generation (RAG)** tool that answers
questions grounded in your local `.txt` and `.pdf` files. Ask a question in the
terminal; the agent retrieves the most relevant chunks from a local vector
store and answers using **only** that context (and says "I don't know" when the
answer isn't there).

This was my first RAG build — the goal was to understand the full pipeline
end-to-end (load → chunk → embed → index → retrieve → generate) rather than
lean on a framework's black box.

## Architecture

Two thin CLI scripts over one shared, unit-testable core module:

| File | Responsibility |
|------|----------------|
| `rag_core.py` | Reusable pipeline: embeddings, document loading, chunking, index build/load, retriever, prompt formatting. No chat-model calls — so it's testable without hitting the API. |
| `ingest.py` | Runs load → chunk → build **once** and persists a Chroma vector store to `chroma_db/`. |
| `app.py` | Loads the store and runs a retrieve → stuff-into-prompt → answer loop against **Claude Haiku 4.5**. |

Extracting `rag_core.py` (beyond the original two-file sketch) is what makes the
retrieval pipeline unit-testable independently of the language model — see
`test_rag_core.py`.

## Stack

- **Python 3.10+**
- **LangChain** — `langchain-anthropic`, `langchain-voyageai`, `langchain-chroma`, `langchain-community`, `langchain-text-splitters`, `langchain-core`
- **Claude Haiku 4.5** (chat) via `langchain-anthropic`
- **Voyage `voyage-3.5`** embeddings via `langchain-voyageai`
- **Chroma** local vector store (persisted to `chroma_db/`, never committed)
- `python-dotenv`, `pytest`

**Defaults:** chunk size ≈ 500 chars, overlap ≈ 50, retrieval top-k = 4.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # then set ANTHROPIC_API_KEY and VOYAGE_API_KEY
```

`.env` is git-ignored. Keys are read via `python-dotenv` and never printed.

## Run

```bash
# 1. Put .txt / .pdf files into data/
# 2. Build the index (one-time, re-run when documents change)
.venv/bin/python ingest.py

# 3. Ask questions
.venv/bin/python app.py
```

`.pdf` files load one document per page; `.txt` files load as one document
each. Both feed the same chunk → embed → index pipeline.

## Tests

```bash
.venv/bin/python -m pytest test_rag_core.py -v
```

The core pipeline is tested without calling the chat model.
