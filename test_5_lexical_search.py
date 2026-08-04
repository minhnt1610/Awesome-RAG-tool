from chunker import Chunk, semantic_chunk_corpus
from retriever import LexicalRetriever, SemanticRetriever
from corpus import DOCUMENTS
from embed import Embedder
from config import client, COLLECTION_NAME

embedder = Embedder()
chunks = semantic_chunk_corpus(DOCUMENTS, embedder = embedder)

semantic_search = SemanticRetriever(client, COLLECTION_NAME, embedder)
lexical_search = LexicalRetriever(chunks)


print(semantic_search.search("What are the main points of the time machine?", 5, "literature"))

print(lexical_search.search("What are the main points of the time machine?", 5, "literature"))


