# RAG Agent — Design Spec

**Date:** 2026-09-01
**Status:** Approved design, pending implementation plan
**Author:** first RAG project (learning-focused)

## Goal

A small, readable Retrieval-Augmented Generation (RAG) Q&A tool over a handful
of local `.txt` articles. Ask questions in the terminal; get answers grounded in
the articles. The priority is a working tool built on a framework (LangChain),
with code clear enough to learn the core RAG loop from.

## Non-Goals (YAGNI)

- No web UI, no API server — terminal only.
- No streaming responses, no chat memory across questions (each question is
  independent).
- No document types beyond `.txt`.
- No re-ranking, query rewriting, or multi-step agentic retrieval. Plain
  "retrieve → stuff into prompt → answer" only.
- No Supabase/pgvector. Local Chroma is sufficient at this scale.

## Stack Decisions

| Concern | Choice | Reason |
|---|---|---|
| Language | Python | RAG ecosystem; matches user's `app.py` sketch |
| Framework | LangChain | Hides glue (loaders, splitters, chain wiring) |
| Chat model | Claude `claude-haiku-4-5` via `langchain-anthropic` | Fast + cheap ($1/$5 per 1M); enough for factual Q&A |
| Embeddings | Voyage `voyage-3.5` via `langchain-voyageai` | Anthropic has no embeddings API; Voyage is its recommended partner. Exact model verified at implementation. |
| Vector store | Chroma (local, on-disk at `chroma_db/`) | "Index once, query many"; no external service |
| Config | `.env` via `python-dotenv` | Keys out of source; `.gitignore`d |

## Architecture: Two Pipelines

RAG has two halves with different lifecycles. They are two separate scripts so
the boundary is explicit.

### Indexing pipeline — `ingest.py` (run once, or when articles change)

```
data/*.txt ──load──> documents ──chunk──> passages ──embed+store──> chroma_db/
```

1. **Load** — `DirectoryLoader` + `TextLoader` read every `data/*.txt`.
2. **Chunk** — `RecursiveCharacterTextSplitter`, ~500 chars with ~50 char
   overlap. Small focused passages retrieve better than whole articles.
3. **Embed + Store** — pass chunks to `Chroma.from_documents(...)` with
   `VoyageAIEmbeddings`. Chroma embeds each chunk and persists vectors to
   `chroma_db/`.
4. Print `Indexed N chunks` and exit.

Run: `python ingest.py`

### Query pipeline — `app.py` (run to ask questions)

```
question ──embed──> Chroma top-k retrieve ──stuff into prompt──> Claude ──> answer
```

1. Loop: read a question from stdin (`exit` / `quit` / EOF ends the loop).
2. **Retrieve** — load the persisted Chroma store, embed the question, fetch the
   top ~4 most similar chunks.
3. **Generate** — insert chunks into a prompt template ("Answer using only the
   context below; if the answer isn't in it, say you don't know") and send to
   Claude Haiku 4.5.
4. Print the answer; loop.

Run: `python app.py`

This is the classic LangChain "stuff" RAG chain (all retrieved context stuffed
into one prompt).

## Project Layout

```
rag-agent/
├── data/                 # source articles (.txt)
├── chroma_db/            # generated vector index (git-ignored)
├── ingest.py             # indexing pipeline
├── app.py                # query pipeline (CLI loop)
├── requirements.txt      # pinned dependencies
├── .env                  # ANTHROPIC_API_KEY, VOYAGE_API_KEY (git-ignored)
├── .env.example          # committed template showing which keys are needed
├── .gitignore            # ignores .env, chroma_db/, venv, __pycache__
└── docs/superpowers/specs/2026-09-01-rag-agent-design.md
```

## Configuration & Error Handling

- Two keys loaded from `.env`: `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`.
- On startup both scripts validate that required keys are set; missing key →
  clear message naming the key, exit non-zero.
- `app.py` checks `chroma_db/` exists; if not → "Run `python ingest.py` first."
- The Claude call is wrapped so a rate-limit / network error prints a clean
  one-line message, not a stack trace.

## Testing

- **Automated:** a small test that indexes one throwaway sample text file into a
  temporary Chroma store and asserts a similarity search returns that content —
  proves load → chunk → embed → retrieve is wired correctly. Keeps API usage
  minimal (one tiny embed call; no chat call).
- **Manual smoke test:** run `ingest.py`, then `app.py`, ask a question whose
  answer is known from the articles, confirm a grounded answer.

## Risks / Assumptions

- **Assumption:** exact Voyage model name (`voyage-3.5`) is confirmed against the
  live SDK at implementation time; the design is otherwise model-agnostic.
- **Assumption:** the user will provide their own `ANTHROPIC_API_KEY` and
  `VOYAGE_API_KEY`; both are paid but cost cents at this scale.
- **Cost note:** re-running `ingest.py` re-embeds all files. Cheap for 3 short
  articles; something to know before scaling up.
