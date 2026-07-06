from langchain_core.tools import tool
from corpus import DOCUMENTS
from config import COLLECTION_NAME, DATASET_NAME, client
from chunker import Chunk, chunk_corpus, chunk_lookup
from embed import Embedder
from retriever import SemanticRetriever, LexicalRetriever
from fusion import Fusioner




embed = Embedder()

chunked = chunk_corpus(DOCUMENTS)

r1 = SemanticRetriever(client, COLLECTION_NAME, embed, DATASET_NAME)
r2 = LexicalRetriever(chunked)

# Helper function to build a dictionary with chunk id as key and their respective rank as values
def build_rank_dict(results, get_chunk_id) -> dict[str, int]:
    return {get_chunk_id(result): rank for rank, result in enumerate(results, start=1)}

@tool
def search_knowledge(query:str) -> str:
    """This tool serves as the RAG pipeline for LLM to read the database and give out the most similar text blocks to the query"""

    #Turn chunks into a dict with their id as value
    chunk_list = chunk_lookup(chunked)

    # Get the search results, top_k = 5 for each of the search engin
    score1 = r1.search(query, 5, DATASET_NAME)
    score2 = r2.search(query, 5)

    # scorelist1 and scorelist2 builds the rank dictionary
    scorelist1 = build_rank_dict(score1, lambda r: r.payload["chunk_id"])
    scorelist2 = build_rank_dict(score2, lambda pair: pair[0].chunk_id)

    # Fuse the results using RRF 
    fusioner = Fusioner(scorelist1, scorelist2)
    result = fusioner.rank()

    output = ""

    #Append output 
    for i in result:
        curr = chunk_list[i]
        string = "[" + curr.source_title + "]" + ":" + curr.text

        output += string
        output += "\n"

    

    return output



        










