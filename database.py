# dashboard: http://localhost:6333/dashboard

# Vector Database using Qdrant


from qdrant_client import models
from corpus import DOCUMENTS
from chunker import Chunk, semantic_chunk_corpus
from embed import Embedder
from config import client, COLLECTION_NAME, DATASET_NAME
import uuid

#Using own Embedder so no cloud inference

# A collection is Qdrant's equivalent of a table: every vector stored in it must share the same dimensionality and distance metric. 

# One shared big Collection, other documents still go in here

# size=384 default for used model

# distance=COSINE because sentence-transformers models are trained to place semantically similar text close together under cosine similarity for semantic search which enables Qdrant's ANN architecture

# Guarded with collection_exists() because create_collection() raises an error if the collection is already present. This check only protects the creation step so the script doesn't crash on a second run — the point upload below still runs unconditionally every time, so re-running the script to add,update,replace data always works.

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=384,
            #Cosine similarity for vectors with similar scores so that they stay close together
            distance=models.Distance.COSINE, 
            # Mmap(memory-mapped) storage to make vectors live on disks instead of RAM
            on_disk = True,
        ),
    )

    #PAYLOAD INDEXES - have payloads have indexes so that searching becomes much easier now that there are "edges" on the HNSW graph connecting chunks with identical payloads instead of going through them one by one.

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="source_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    ),

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="dataset",
        field_schema=models.PayloadSchemaType.KEYWORD,
    ),

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="text",
        field_schema=models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
    ),
)

    
else:
    print("Collection already exists — upserting points")

# Chunking whole document file and embed using custom class
embedder = Embedder()
chunked = semantic_chunk_corpus(DOCUMENTS, embedder=embedder)
result = embedder.embed([c.text for c in chunked])



#For loop around chunked, doc is the chunks and idx is Qdrant's id

# filterable fields need a payload index, created before ingestion, for performance
client.upload_points(
    collection_name=COLLECTION_NAME,
    points=[
        models.PointStruct(
            # ID using python's uuid to get deterministic id for every chunk
            id= uuid.uuid5(uuid.NAMESPACE_DNS, doc.chunk_id),
            vector= result[index],
            payload= {
                "dataset": DATASET_NAME,
                "chunk_id": doc.chunk_id,
                "source_id": doc.source_id,
                "source_title": doc.source_title,
                "text": doc.text,
                "char_start": doc.char_start,
            }
        )
        for index, doc in enumerate(chunked)
    ],

)

client.get_collection(collection_name=COLLECTION_NAME)