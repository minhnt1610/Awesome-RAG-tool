import re
from qdrant_client import QdrantClient, models
from embed import Embedder
from rank_bm25 import BM25Okapi
from corpus import DOCUMENTS
from chunker import Chunk

#ANN architecture
class SemanticRetriever:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self.client = client
        self.collection = collection
        self.embedder = embedder


    # Uses Qdrant's query_points function to search for top_k most similar chunks to the query.
    def search(
        self,
        query: str,
        top_k: int,
        dataset_name,
        source_id = None, 
        text = None,
        # Filter dataset, source id and title
        
    ):
        query_vector = self.embedder.embed_query(query)

        # Filter dataset, source id and title, can incorporate different types of match and clauses for future development where there is multiple datasets.
        
        result = self.client.query_points(
            collection_name = self.collection,
            query = query_vector,
            limit = top_k,
            query_filter = build_search_filter(dataset_name, source_id, text)
        )

        return result.points



def build_search_filter(dataset_name: str, source_id: list[str] | None = None, text: str | None = None):
  
    must_conditions = [
        models.FieldCondition(
            key = "dataset",
            match = models.MatchValue(value = dataset_name)
        ),
    ]

    if source_id is not None:
        must_conditions.append(
            models.FieldCondition(
                key = "source_id",
                match = models.MatchAny( any = source_id)
            )
        )

    if text is not None:
        must_conditions.append(
            models.FieldCondition(
                key = "text",
                match = models.MatchPhrase(phrase = text)
            )
        )

    
    return models.Filter(must = must_conditions)

    

#--- BM25 Search engine ---

STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "arent", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "cant", "cannot",
    "could", "couldnt", "did", "didnt", "do", "does", "doesnt", "doing", "dont", "down", "during", "each",
    "few", "for", "from", "further", "had", "hadnt", "has", "hasnt", "have", "havent", "having", "he", "hed",
    "hell", "hes", "her", "here", "heres", "hers", "herself", "him", "himself", "his", "how", "hows", "i", "id",
    "ill", "im", "ive", "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets", "me", "more", "most", "mustnt",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shant", "she", "shed", "shell", "shes", "should", "shouldnt",
    "so", "some", "such", "than", "that", "thats", "the", "their", "theirs", "them", "themselves", "then",
    "there", "theres", "these", "they", "theyd", "theyll", "theyre", "theyve", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve", "werent",
    "what", "whats", "when", "whens", "where", "wheres", "which", "while", "who", "whos", "whom", "why", "whys",
    "with", "wont", "would", "wouldnt", "you", "youd", "youll", "youre", "youve", "your", "yours", "yourself",
    "yourselves",
})


class LexicalRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokenized =[]
        for chunk in chunks:
            t = self.tokenize(chunk.text)
            self.tokenized.append(t)
    
        self.bm25 = BM25Okapi(self.tokenized)


    def tokenize(self, text: str):
        tokens = re.findall(r"\w+", text.lower())
        return [t for t in tokens if t not in STOPWORDS]


    def search(self, query: str, top_k: int, dataset: str):
        #You want to tokenize the whole query string once — using the same tokenizer logic you use for the corpus, or your query tokens won't match how the corpus was indexed

        tokenized = self.tokenize(query)

        score = self.bm25.get_scores(tokenized)
        
        def getScore(i):
            return score[i]

        filtered_indices = []

        for i in range(len(score)):
            if self.chunks[i].dataset == dataset:
                filtered_indices.append(i)

       

        sorted_indices = sorted(filtered_indices, key = getScore, reverse = True)

        sliced = sorted_indices[:top_k]
        result = []
        for i in sliced:
            result.append((self.chunks[i], score[i]))
        return result




# Next steps: widen scope of retrieving for each search engines, fusioner narrow it down to add a filtering layer











