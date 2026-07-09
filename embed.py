from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    #Embedding for document semantic chunking and vector storing
    def embed(self, text: list[str]) -> list[list[float]]:
        texts = [t for t in text]

        result = self.model.encode(texts)

        return result

    # Embedding for user query
    def embed_query(self, text: str) -> list[float]:
        result = self.model.encode([text])[0]
        return result.tolist()


