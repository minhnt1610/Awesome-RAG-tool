# Awesome RAG Tool

A hybrid Retrieval-Augmented Generation (RAG) pipeline, built from scratch and exposed as a tool for a [LangGraph](https://github.com/langchain-ai/langgraph) agent.

Instead of relying on a single retrieval method, this project combines **semantic search** (vector similarity) and **lexical search** (BM25 keyword matching), then merges both results with **Reciprocal Rank Fusion (RRF)**
## How it works

```
corpus.py        dummy test documents (for now)
     |
chunker.py        splits documents into semantically coherent chunks
                    (embeds sentence windows, cuts at embedding-distance spikes)
     |
embed.py          embeds each chunk (sentence-transformers)
     |
database.py       upserts chunks + embeddings into Qdrant via Docker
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
- **Semantic chunker** — splits documents into overlapping sentence windows, embeds each window, and cuts chunk boundaries at spikes in embedding distance rather than at a fixed character count.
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
   venv\Scripts\activate # For Window      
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

4. **Put corpus into Qdrant**

   ```bash
   python database.py
   ```

5. **Try the pipeline / tool**

   ```bash
   python -c "from rag_tool import search_knowledge; print(search_knowledge.invoke('How do teams get around the salary limit?'))"
   ```

## Project structure

| File | Responsibility |
|---|---|
| `corpus.py` | Source documents |
| `chunker.py` | Splits documents into semantically coherent chunks |
| `embed.py` | Embeds text via sentence-transformers |
| `config.py` | Shared Qdrant client + constants |
| `database.py` | One-off script: creates the Qdrant collection and ingests embedded chunks |
| `retriever.py` | `SemanticRetriever` (Qdrant) and `LexicalRetriever` (BM25) |
| `fusion.py` | `Fusioner` — combines both retrievers' rankings via RRF |
| `rag_tool.py` | Wraps the full pipeline as a LangChain `@tool` |
| `test_semantic_chunking.py` | Manual smoke tests for the semantic chunker |

## Status

Personal learning project, actively evolving — semantic (embedding-similarity-based) chunking has replaced the old fixed-size character chunker; next up is wiring `rag_tool.py` into a full LangGraph agent.
