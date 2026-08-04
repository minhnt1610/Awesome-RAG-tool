# Shared Qdrant client + collection constants, kept separate from database.py
# so other modules (e.g. retriever.py) can import them without triggering
# database.py's ingestion side effects (collection creation, embedding, upload).

from qdrant_client import QdrantClient
from corpus import DATASETS


# api_key=None because API keys only apply to Qdrant Cloud, or a self-hosted instance that was explicitly started with QDRANT__SERVICE__API_KEY set — neither applies to a bare local Docker container, no authentication
client = QdrantClient(
    url="http://localhost:6333",
    api_key=None,
    cloud_inference=False
)

COLLECTION_NAME = "Ball Knowledge"







