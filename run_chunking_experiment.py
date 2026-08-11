"""
Wire this repo's real retrievers into the QASPER harness and run the 2x3
chunking-strategy x retrieval-method grid, with bootstrap CIs.

    python run_chunking_experiment.py --papers 40
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import models

from qasper_eval import Chunk as QChunk, EvalQuery, build_eval_corpus, compare, evaluate
from qasper_loader import load_qasper_cached
from chunker import Chunk as RepoChunk, semantic_chunk_document, fixed_size_chunk_document, enforce_token_cap
from embed import Embedder
from retriever import SemanticRetriever, LexicalRetriever
from fusion import Fusioner
from config import client

DATASET_TAG = "qasper"  # payload tag; also the mandatory `dataset` filter both
                          # SemanticRetriever and LexicalRetriever require.


# --------------------------------------------------------------------------
# Chunkers under test -- adapters around the repo's real chunking functions.
# build_eval_corpus() only needs split_text(text) -> list[str]; it assigns
# its own "{paper_id}::{i}" chunk_id and re-derives char spans itself via
# locate_spans(), so these adapters don't need chunker.py's own Chunk objects
# to survive past this call -- just the ordered text pieces.
# --------------------------------------------------------------------------

class FixedChunkerAdapter:
    def __init__(self, embedder: Embedder, size: int = 1200, overlap: int = 200):
        self.embedder = embedder
        self.size, self.overlap = size, overlap

    def split_text(self, text: str) -> list[str]:
        doc = {"id": "_", "title": "_", "text": text, "dataset": DATASET_TAG}
        chunks = fixed_size_chunk_document(doc, chunk_size=self.size, overlap=self.overlap)
        chunks = enforce_token_cap(chunks, embedder=self.embedder)
        return [c.text for c in chunks]


class SemanticChunkerAdapter:
    def __init__(self, embedder: Embedder, window_size: int = 3, window_overlap: int = 2, percentile: float = 95.0):
        self.embedder = embedder
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.percentile = percentile

    def split_text(self, text: str) -> list[str]:
        doc = {"id": "_", "title": "_", "text": text, "dataset": DATASET_TAG}
        chunks = semantic_chunk_document(
            doc,
            window_size=self.window_size,
            window_overlap=self.window_overlap,
            percentile=self.percentile,
            embedder=self.embedder,
        )
        chunks = enforce_token_cap(chunks, embedder=self.embedder)
        return [c.text for c in chunks]


# --------------------------------------------------------------------------
# Chunk identity
# --------------------------------------------------------------------------
# chunker.Chunk already HAS a chunk_id field -- Step 0 found this, contrary
# to the task brief's assumption. The real issue was never a missing field,
# it's that chunker.py's own auto-generated ids (f"{doc_id}_chunk_{n}" /
# f"{doc_id}_fixed_{n}") are a different convention from what this harness
# needs. Rather than touch that convention (used everywhere else in the app),
# QASPER chunks get repo-shaped Chunk objects built by hand here, carrying
# qasper_eval's own "{paper_id}::{i}" id straight through -- so the SAME
# string ends up in the Qdrant payload and on the in-memory objects handed
# to LexicalRetriever. That's the actual fix: not adding an id, making sure
# both retrieval paths are populated from the same one.

def to_repo_chunk(qchunk: QChunk, paper_titles: dict[str, str]) -> RepoChunk:
    return RepoChunk(
        chunk_id=qchunk.chunk_id,
        source_id=qchunk.paper_id,
        source_title=paper_titles.get(qchunk.paper_id, qchunk.paper_id),
        text=qchunk.text,
        char_start=qchunk.start,
        dataset=DATASET_TAG,
    )


def to_chunk_ids(results, kind: str) -> list[str]:
    """Normalize either retriever's raw output to a ranked list of chunk_ids.
    kind="qdrant" for SemanticRetriever.search()'s ScoredPoint list (id lives
    in .payload["chunk_id"]); kind="lexical" for LexicalRetriever.search()'s
    list[tuple[Chunk, float]] (id lives on .chunk_id directly)."""
    if kind == "qdrant":
        return [point.payload["chunk_id"] for point in results]
    if kind == "lexical":
        return [c.chunk_id for c, _ in results]
    raise ValueError(f"unknown result kind: {kind}")


# --------------------------------------------------------------------------
# Index + retrieve -- per-config Qdrant collection + LexicalRetriever.
# --------------------------------------------------------------------------

@dataclass
class IndexHandle:
    semantic: SemanticRetriever
    lexical: LexicalRetriever


def build_index(
    chunks: list[QChunk],
    collection_name: str,
    embedder: Embedder,
    paper_titles: dict[str, str],
) -> IndexHandle:
    """Rebuild a per-config Qdrant collection + LexicalRetriever from this
    exact chunk set. Called once per chunking config -- reusing a collection
    across configs is the silent bug the task brief warns about: a different
    chunk set means different chunk_ids/vectors/counts, and database.py's
    create-if-missing + always-upsert pattern (fine for the one shared app
    collection) would leave stale points from a previous config behind here.
    Drop-and-recreate makes each config's collection hold exactly one chunk
    set, matching the fresh LexicalRetriever built from the same list."""

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE, on_disk=True),
    )
    client.create_payload_index(collection_name=collection_name, field_name="source_id", field_schema=models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(collection_name=collection_name, field_name="dataset", field_schema=models.PayloadSchemaType.KEYWORD)

    repo_chunks = [to_repo_chunk(c, paper_titles) for c in chunks]
    vectors = embedder.embed([c.text for c in repo_chunks])

    client.upload_points(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=uuid.uuid5(uuid.NAMESPACE_DNS, rc.chunk_id),
                vector=vectors[i],
                payload={
                    "dataset": rc.dataset,
                    "chunk_id": rc.chunk_id,
                    "source_id": rc.source_id,
                    "source_title": rc.source_title,
                    "text": rc.text,
                    "char_start": rc.char_start,
                },
            )
            for i, rc in enumerate(repo_chunks)
        ],
    )

    return IndexHandle(
        semantic=SemanticRetriever(client, collection_name, embedder),
        lexical=LexicalRetriever(repo_chunks),
    )


def retrieve_vector(index: IndexHandle, query: str, k: int) -> list[str]:
    points = index.semantic.search(query, k, DATASET_TAG)
    return to_chunk_ids(points, "qdrant")


def retrieve_bm25(index: IndexHandle, query: str, k: int) -> list[str]:
    results = index.lexical.search(query, k, DATASET_TAG)
    return to_chunk_ids(results, "lexical")


def retrieve_hybrid(index: IndexHandle, query: str, k: int, pool_size: int | None = None) -> list[str]:
    """RRF over the two arms above, retrieving pool_size (k*4 by default)
    candidates from each before fusing. Fusing two already-truncated top-k
    lists starves RRF of the signal it needs to do anything -- see
    retriever.py's own trailing comment: "widen scope of retrieving for each
    search engines, fusioner narrow it down". This is likely why hybrid barely
    moved in the earlier Time Machine run (that harness used pool=20, k=5,
    i.e. 4x -- same ratio applied here as the default)."""
    pool = pool_size or k * 4
    vector_points = index.semantic.search(query, pool, DATASET_TAG)
    lexical_results = index.lexical.search(query, pool, DATASET_TAG)

    vector_ranks = {cid: rank for rank, cid in enumerate(to_chunk_ids(vector_points, "qdrant"), start=1)}
    lexical_ranks = {cid: rank for rank, cid in enumerate(to_chunk_ids(lexical_results, "lexical"), start=1)}

    return Fusioner(vector_ranks, lexical_ranks).rank(k)


# --------------------------------------------------------------------------
# Raw per-query logging -- evaluate() only returns aggregates, so wrap the
# retrieve callable to also capture ranked lists for the results JSON.
# --------------------------------------------------------------------------

def evaluate_and_log(queries: list[EvalQuery], retrieve, k: int) -> tuple[dict, list[dict]]:
    raw: list[dict] = []

    def logged(query: str, k: int) -> list[str]:
        ranked = list(retrieve(query, k))[:k]
        raw.append({"ranked": ranked})
        return ranked

    result = evaluate(queries, logged, k)

    # evaluate() calls `logged` exactly once per query, in queries' order --
    # confirmed by reading its source -- so this zip is safe.
    for q, entry in zip(queries, raw):
        hits = [cid for cid in entry["ranked"] if cid in q.gold_chunk_ids]
        rr = 0.0
        for rank, cid in enumerate(entry["ranked"], start=1):
            if cid in q.gold_chunk_ids:
                rr = 1.0 / rank
                break
        entry.update(
            question_id=q.question_id,
            query=q.query,
            gold_chunk_ids=sorted(q.gold_chunk_ids),
            recall=len(hits) / len(q.gold_chunk_ids),
            rr=rr,
        )

    return result, raw


# --------------------------------------------------------------------------
# Step 6: token-length audit. sentence-transformers silently truncates past
# max_seq_length with no warning, which would specifically degrade vector
# recall and could explain why BM25 beat vector search in the earlier run.
# --------------------------------------------------------------------------

def audit_token_lengths(chunks: list[QChunk], embedder: Embedder, label: str) -> None:
    tokenizer = embedder.model.tokenizer
    lengths = sorted(len(tokenizer.encode(c.text, add_special_tokens=True)) for c in chunks)
    max_seq = embedder.model.max_seq_length
    n = len(lengths)

    def pct(p: float) -> int:
        return lengths[min(n - 1, int(p * n))]

    over = sum(1 for length in lengths if length > max_seq)
    print(
        f"[{label}] token length p50={pct(0.5)} p90={pct(0.9)} p99={pct(0.99)} "
        f"max={lengths[-1]} | model max_seq_length={max_seq} | "
        f"{over}/{n} chunks ({100 * over / n:.1f}%) exceed it and get silently truncated"
    )


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--cache-dir", default="qasper_cache")
    ap.add_argument("--collection-prefix", default="qasper")
    args = ap.parse_args()

    papers = load_qasper_cached(split=args.split, max_papers=args.papers, cache_dir=args.cache_dir)
    n_q = sum(len(p.questions) for p in papers)
    print(f"Loaded {len(papers)} papers, {n_q} questions with usable evidence.\n")
    paper_titles = {p.paper_id: p.title for p in papers}

    embedder = Embedder()

    # Semantic runs first -- fixed's chunk_size is derived from semantic's
    # measured mean output size, otherwise this is a chunk-SIZE comparison
    # wearing a chunk-STRATEGY costume: bigger chunks trivially win on recall
    # because they cover more text, independent of how the boundaries were chosen.
    semantic_chunks, semantic_queries = build_eval_corpus(papers, SemanticChunkerAdapter(embedder))
    dropped_semantic = n_q - len(semantic_queries)
    semantic_sizes = [c.end - c.start for c in semantic_chunks]
    mean_size = sum(semantic_sizes) // max(1, len(semantic_sizes))
    print(
        f"[semantic] {len(semantic_chunks)} chunks (mean {mean_size} chars), "
        f"{len(semantic_queries)} labeled queries ({dropped_semantic} dropped for lack of gold chunks)"
    )

    fixed_chunks, fixed_queries = build_eval_corpus(
        papers, FixedChunkerAdapter(embedder, size=mean_size, overlap=int(mean_size * 0.15))
    )
    dropped_fixed = n_q - len(fixed_queries)
    fixed_sizes = [c.end - c.start for c in fixed_chunks]
    print(
        f"[fixed]    {len(fixed_chunks)} chunks (mean {sum(fixed_sizes) // max(1, len(fixed_sizes))} chars, "
        f"size-matched to semantic's {mean_size}), {len(fixed_queries)} labeled queries "
        f"({dropped_fixed} dropped for lack of gold chunks)"
    )

    if dropped_semantic or dropped_fixed:
        print(
            f"NOTE: a high drop rate means span mapping is broken, not that the queries are bad "
            f"(semantic dropped {dropped_semantic}/{n_q}, fixed dropped {dropped_fixed}/{n_q})"
        )

    print()
    audit_token_lengths(semantic_chunks, embedder, "semantic")
    audit_token_lengths(fixed_chunks, embedder, "fixed")
    print()

    configs = {"semantic": (semantic_chunks, semantic_queries), "fixed": (fixed_chunks, fixed_queries)}
    methods = {"vector": retrieve_vector, "bm25": retrieve_bm25, "hybrid": retrieve_hybrid}

    results: dict[str, dict] = {}
    raw_all: dict[str, list[dict]] = {}
    for chunk_name, (chunks, queries) in configs.items():
        collection_name = f"{args.collection_prefix}_{chunk_name}"
        index = build_index(chunks, collection_name, embedder, paper_titles)

        for method_name, fn in methods.items():
            res, raw = evaluate_and_log(queries, lambda q, k, _f=fn: _f(index, q, k), args.k)
            key = f"{chunk_name} + {method_name}"
            results[key] = res
            raw_all[key] = raw

    print("\n" + compare(results, k=args.k))
    print("\nRead the CIs, not the point estimates. Overlapping intervals = no claim.")

    Path("results").mkdir(exist_ok=True)
    out_path = Path("results") / f"qasper_{int(time.time())}.json"
    out_path.write_text(json.dumps({"args": vars(args), "results": results, "raw": raw_all}, indent=2), encoding="utf-8")
    print(f"\nRaw per-query results written to {out_path}")


if __name__ == "__main__":
    main()
