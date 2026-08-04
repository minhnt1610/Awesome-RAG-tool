from qdrant_client import models
from corpus import DOCUMENTS
from chunker import Chunk, semantic_chunk_corpus
from embed import Embedder
from config import client, COLLECTION_NAME, DATASETS
import uuid

client.delete(
    collection_name = COLLECTION_NAME,
    points_selector = models.Filter(
        must = [
            models.FieldCondition(
                key = "dataset",
                match = models.MatchValue(value = "Dataset A"),
            )        
        ]
    )
)


