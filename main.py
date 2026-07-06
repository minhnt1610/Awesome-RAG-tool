from corpus import DOCUMENTS
from chunker import chunk_corpus
from embed import Embedder
from retriever import SemanticRetriever, LexicalRetriever
from config import DATASET_NAME, client, COLLECTION_NAME
from fusion import Fusioner
from rag_tool import search_knowledge



chunked = chunk_corpus(DOCUMENTS)

embedder = Embedder()


r1 = SemanticRetriever(client, COLLECTION_NAME, embedder, DATASET_NAME)
r2 = LexicalRetriever(chunked)


score1 = r1.search("How do teams get around the salary limit?", 5,DATASET_NAME)
score2 = r2.search("How do teams get around the salary limit?", 5)

def build_rank_dict(results, get_chunk_id) -> dict[str, int]:
    return {get_chunk_id(result): rank for rank, result in enumerate(results, start=1)}


scorelist1 = build_rank_dict(score1, lambda r: r.payload["chunk_id"])
scorelist2 = build_rank_dict(score2, lambda pair: pair[0].chunk_id)

print("--- SEMANTIC SEARCH: ---")
for chunk_id, rank in scorelist1.items():
    print(chunk_id, "'s rank is", rank)

print("--- LEXICAL SEARCH (BM25) ---")
for chunk_id, rank in scorelist2.items():
    print(chunk_id, "'s rank is", rank)

fusioner = Fusioner(scorelist1, scorelist2)
result = fusioner.rank()

print("the best matched chunks are:")
print(result)



response = search_knowledge.invoke("How do teams get around the salary limit?")
print(response)












#http://localhost:6333