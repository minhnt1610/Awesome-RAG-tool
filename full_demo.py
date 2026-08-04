from dotenv import load_dotenv
load_dotenv()

from corpus import DOCUMENTS
from config import client, COLLECTION_NAME, DATASETS
from chunker import semantic_chunk_corpus, chunk_lookup
from embed import Embedder
from retriever import SemanticRetriever, LexicalRetriever
from fusion import Fusioner
from langchain_anthropic import ChatAnthropic

TOP_K = 5
llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0)


def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def build_rank_dict(results, get_chunk_id) -> dict[str, int]:
    return {get_chunk_id(result): rank for rank, result in enumerate(results, start=1)}


# --- Step 1: Chunking (Wiki dataset only, to make the breakpoints obvious) ---
print_header("STEP 1: SEMANTIC CHUNKING (Wiki dataset)")

embedder = Embedder()
wiki_docs = [doc for doc in DOCUMENTS if doc["dataset"] == "Wiki"]
wiki_chunks = semantic_chunk_corpus(wiki_docs, embedder=embedder)

print(f"Total chunks produced: {len(wiki_chunks)}\n")
for c in wiki_chunks:
    print(f"[{c.chunk_id}] dataset={c.dataset} source={c.source_id} ({c.source_title}) char_start={c.char_start}")
    print(f"    {c.text}")
    print()


# --- Step 2: Vector database ---

#localhost:6333/dashboard

# --- Step 3: Search engines + fusion + LLM loop (full corpus) ---

chunks = semantic_chunk_corpus(DOCUMENTS, embedder=embedder)
lookup = chunk_lookup(chunks)

semantic_search = SemanticRetriever(client, COLLECTION_NAME, embedder)
lexical_search = LexicalRetriever(chunks)


while True:
    query = input("\nEnter a search query (or 'stop' to exit): ").strip()
    if query.lower() == "stop":
        break

    # Pick dataset for LLM to search
    dataset = input(f"Dataset [{', '.join(DATASETS)}]: ").strip()

    semantic_results = semantic_search.search(query, TOP_K, dataset)
    lexical_results = lexical_search.search(query, TOP_K, dataset)

    print("\n--- Semantic search (Qdrant) ---")
    for rank, point in enumerate(semantic_results, start=1):
        payload = point.payload
        print(f"{rank}. [{payload['chunk_id']}] score={point.score:.4f} ({payload['source_title']})")
        print(f"   {payload['text']}")

    print("\n--- Lexical search (BM25) ---")
    for rank, (chunk, score) in enumerate(lexical_results, start=1):
        print(f"{rank}. [{chunk.chunk_id}] score={score:.4f} ({chunk.source_title})")
        print(f"   {chunk.text}")

    semantic_ranks = build_rank_dict(semantic_results, lambda r: r.payload["chunk_id"])
    lexical_ranks = build_rank_dict(lexical_results, lambda pair: pair[0].chunk_id)

    fusioner = Fusioner(semantic_ranks, lexical_ranks)
    fused_ids = fusioner.rank(TOP_K)

    print("\n--- Fused top results (Reciprocal Rank Fusion) ---")
    context_blocks = []
    for rank, chunk_id in enumerate(fused_ids, start=1):
        chunk = lookup[chunk_id]
        print(f"{rank}. [{chunk_id}] ({chunk.source_title})")
        print(f"   {chunk.text}")
        context_blocks.append(f"[{chunk.source_title}]: {chunk.text}")

    context = "\n\n".join(context_blocks)

    print("\n--- LLM answer ---")
    prompt = (
        "Answer the question using only the context below. "
        "If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    response = llm.invoke(prompt)
    print(response.content)


    
