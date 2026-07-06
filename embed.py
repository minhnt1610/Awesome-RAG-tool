from chunker import Chunk
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    

    def embed(self, chunk_list) -> list[list[float]]:
        texts = [chunk.text for chunk in chunk_list]

        result = self.model.encode(texts)

        return result

    def embed_query(self, text: str) -> list[float]:
        result = self.model.encode([text])[0]
        return result.tolist()


