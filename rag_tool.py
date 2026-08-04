from langchain_core.tools import tool
from corpus import DOCUMENTS
from config import COLLECTION_NAME, DATASETS, client
from chunker import Chunk, semantic_chunk_corpus, chunk_lookup
from embed import Embedder
from retriever import SemanticRetriever, LexicalRetriever
from fusion import Fusioner
from typing import Literal




embed = Embedder()

chunked = semantic_chunk_corpus(DOCUMENTS, embedder=embed)
chunk_list = chunk_lookup(chunked)

r1 = SemanticRetriever(client, COLLECTION_NAME, embed)
r2 = LexicalRetriever(chunked)

# Helper function to build a dictionary with chunk id as key and their respective rank as values
def build_rank_dict(results, get_chunk_id) -> dict[str, int]:
    return {get_chunk_id(result): rank for rank, result in enumerate(results, start=1)}

@tool
def search_knowledge(query:str, dataset: Literal[tuple(DATASETS)]) -> str:
    """This tool serves as the RAG pipeline for LLM to read the database and give out the most similar text blocks to the query"""

    # Get the search results, top_k = 5 for each of the search engine;
    #NEXT: widen number of chunks taken from each search engine to increse chunk pool so that fusioner can narrow it down more easily
    score1 = r1.search(query, 20, dataset)
    score2 = r2.search(query, 20, dataset)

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


    print(output[0])


        
# Next steps: implement more tools to further support Agent as well as add a tool call loop so LLM has more range









