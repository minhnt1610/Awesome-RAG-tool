from __future__ import annotations
import numpy as np
from chunker import Chunk, chunk_lookup
from embed import Embedder
from retriever import LexicalRetriever
from fusion import Fusioner

POOL_SIZE = 20  # candidates pulled from each engine before RRF fusion, matches rag_tool.py


def recall_at_k(retrieved_source_ids: list[str], gold_source_id: str) -> int:
    return 1 if gold_source_id in retrieved_source_ids else 0


def reciprocal_rank(retrieved_source_ids: list[str], gold_source_id: str) -> float:
    for rank, source_id in enumerate(retrieved_source_ids, start=1):
        if source_id == gold_source_id:
            return 1 / rank
    return 0.0


class InMemoryVectorIndex:
    # Brute-force cosine similarity search, no Qdrant involved. Keeps the eval
    # isolated/reproducible and avoids managing a second Qdrant collection —
    # the corpus is small enough that exact search won't out-rank Qdrant's HNSW.
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = np.array(embedder.embed([c.text for c in chunks]))
        self.norms = np.linalg.norm(self.vectors, axis=1)
        self.norms[self.norms == 0] = 1e-10

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        query_vector = np.array(self.embedder.embed_query(query))
        query_norm = np.linalg.norm(query_vector) or 1e-10

        scores = (self.vectors @ query_vector) / (self.norms * query_norm)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self.chunks[i], float(scores[i])) for i in top_indices]


def run_comparison(
    chunks: list[Chunk],
    embedder: Embedder,
    queries: list[dict],
    k: int = 5,
) -> dict:
    vector_index = InMemoryVectorIndex(chunks, embedder)
    lexical_retriever = LexicalRetriever(chunks)
    lookup = chunk_lookup(chunks)
    dataset = chunks[0].dataset

    per_query_scores = {
        "vector": {"recall": [], "mrr": []},
        "bm25": {"recall": [], "mrr": []},
        "hybrid": {"recall": [], "mrr": []},
    }

    for item in queries:
        query = item["query"]
        gold_source_id = item["gold_source_id"]

        vector_results = vector_index.search(query, POOL_SIZE)
        lexical_results = lexical_retriever.search(query, POOL_SIZE, dataset)

        vector_ranks = {c.chunk_id: rank for rank, (c, _) in enumerate(vector_results, start=1)}
        lexical_ranks = {c.chunk_id: rank for rank, (c, _) in enumerate(lexical_results, start=1)}
        fused_chunk_ids = Fusioner(vector_ranks, lexical_ranks).rank(k)

        retrieved_by_method = {
            "vector": [c.source_id for c, _ in vector_results[:k]],
            "bm25": [c.source_id for c, _ in lexical_results[:k]],
            "hybrid": [lookup[chunk_id].source_id for chunk_id in fused_chunk_ids],
        }

        for method_name, retrieved_source_ids in retrieved_by_method.items():
            per_query_scores[method_name]["recall"].append(recall_at_k(retrieved_source_ids, gold_source_id))
            per_query_scores[method_name]["mrr"].append(reciprocal_rank(retrieved_source_ids, gold_source_id))

    return {
        method_name: {
            "recall@k": sum(scores["recall"]) / len(scores["recall"]),
            "mrr@k": sum(scores["mrr"]) / len(scores["mrr"]),
        }
        for method_name, scores in per_query_scores.items()
    }


def print_comparison_table(results_by_chunking: dict[str, dict], k: int = 5) -> None:
    header = f"{'Chunking':<10} {'Method':<8} {'Recall@' + str(k):<10} {'MRR@' + str(k):<10}"
    print(header)
    print("-" * len(header))
    for chunking_name, results_by_method in results_by_chunking.items():
        for method_name, metrics in results_by_method.items():
            print(f"{chunking_name:<10} {method_name:<8} {metrics['recall@k']:<10.3f} {metrics['mrr@k']:<10.3f}")
