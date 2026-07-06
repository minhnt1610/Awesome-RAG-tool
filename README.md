# Awesome RAG Tool

A hybrid Retrieval-Augmented Generation (RAG) pipeline, built from scratch and exposed as a tool for a [LangGraph](https://github.com/langchain-ai/langgraph) agent.

Instead of relying on a single retrieval method, this project combines **semantic search** (vector similarity) and **lexical search** (BM25 keyword matching), then merges both result sets with **Reciprocal Rank Fusion (RRF)** — a technique that lets each retriever's strengths cover the other's blind spots.

## How it works

```
corpus.py        raw documents
     |
chunker.py        splits documents into overlapping chunks
     |
embed.py          embeds each chunk (sentence-transformers)
     |
database.py       upserts chunks + embeddings into Qdrant
     |
retriever.py  --------------------------
     |                                  |
SemanticRetriever                LexicalRetriever
(Qdrant vector search)           (BM25 keyword search)
     |                                  |
     -------------------+---------------
                         |
fusion.py          Reciprocal Rank Fusion merges both ranked lists
                         |
rag_tool.py        resolves fused chunk_ids back to text,
                    exposes the whole pipeline as a single
                    LangChain @tool for a LangGraph agent
```

## Features

- **Dual retrieval** — a Qdrant-backed vector search retriever and a from-scratch BM25 lexical retriever, so exact keyword matches and semantic paraphrases are both covered.
- **Reciprocal Rank Fusion** — merges both retrievers' rankings without needing to normalize incompatible similarity scores.
- **Custom chunker** — overlapping fixed-size character windows today; semantic (embedding-similarity) chunking is in progress.
- **Stopword-aware BM25** — filters common English stopwords before tokenizing, so high-frequency words don't distort lexical rankings on a small corpus.
- **Agent-ready** — the entire pipeline is wrapped as a single LangChain tool, ready to be bound to any LangGraph agent.

## Tech stack

Python · [Qdrant](https://qdrant.tech/) · [sentence-transformers](https://www.sbert.net/) · [rank-bm25](https://github.com/dorianbrown/rank_bm25) · [LangChain](https://www.langchain.com/) · [LangGraph](https://github.com/langchain-ai/langgraph) · Anthropic Claude

## Setup

1. **Clone and install dependencies**

   ```bash
   git clone https://github.com/<your-username>/Awesome-RAG-tool.git
   cd Awesome-RAG-tool
   python -m venv venv
   venv\Scripts\activate      # Windows
   pip install -r requirements.txt
   ```

2. **Start Qdrant** (vector database, runs locally via Docker)

   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

   Dashboard available at `http://localhost:6333/dashboard`.

3. **Set your API key**

   ```bash
   cp .env.example .env
   # then fill in ANTHROPIC_API_KEY in .env
   ```

4. **Ingest the corpus into Qdrant**

   ```bash
   python database.py
   ```

5. **Try the pipeline / tool**

   ```bash
   python main.py
   ```

## Project structure

| File | Responsibility |
|---|---|
| `corpus.py` | Source documents |
| `chunker.py` | Splits documents into chunks |
| `embed.py` | Embeds text via sentence-transformers |
| `config.py` | Shared Qdrant client + constants |
| `database.py` | One-off script: creates the Qdrant collection and ingests embedded chunks |
| `retriever.py` | `SemanticRetriever` (Qdrant) and `LexicalRetriever` (BM25) |
| `fusion.py` | `Fusioner` — combines both retrievers' rankings via RRF |
| `rag_tool.py` | Wraps the full pipeline as a LangChain `@tool` |
| `main.py` | Scratch file for testing pipeline pieces end-to-end |

## Status

Personal learning project, actively evolving — currently working on semantic (embedding-similarity-based) chunking to replace the fixed-size character chunker, and on wiring `rag_tool.py` into a full LangGraph agent.
