from __future__ import annotations
from dataclasses import dataclass


@dataclass
#Each chunk needs ID, source's ID and title and the actual text
class Chunk:
    chunk_id: str      # e.g. "doc_2_chunk_1"
    source_id: str     # original document id
    source_title: str
    text: str
    char_start: int    # byte offset into original text — handy for debugging


def chunk_document(
    doc: dict,
    chunk_size: int = 500,
    overlap: int = 40,
) -> list[Chunk]:
    """
    Split a single document into overlapping fixed-size character windows.

    Window layout (positions in the original text):
        chunk 0: [0, chunk_size)
        chunk 1: [step, step + chunk_size)
        chunk 2: [2*step, 2*step + chunk_size)
        ...

        chunk n start at chunk n-1's end - overlap and end 1000 words later.
        chunk n start at idx and end at idx + 1000, with idx + step for each chunk
        where step = chunk_size - overlap.

    The last window always ends at the document boundary, so it may be shorter
    than chunk_size but never produces a duplicate of the previous window.
    """

    text = doc["text"]
    step = chunk_size - overlap
    chunks_list: list[Chunk] = []
    idx = 0

    while idx < len(text):
        #Get the end of a chunk, the length of the text if it goes out of bounds
        end = min(idx + chunk_size, len(text))

        chunks_list.append(
            Chunk(
                chunk_id=f"{doc['id']}_chunk_{len(chunks_list)}",
                source_id=doc["id"],
                source_title=doc["title"],
                # Chunk's content
                text=text[idx:end],
                char_start=idx,
            )
        )
        if end == len(text):
            break
        idx += step

    return chunks_list

# Calling chunk_document for all documents inside the corpus and give out one single list of all chunks for embedding in 1 go
def chunk_corpus(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 40,
) -> list[Chunk]:
    result: list[Chunk] = []
    for doc in documents:
        # Appending all chunks into a list 
        result.extend(chunk_document(doc, chunk_size, overlap))
    return result

def chunk_lookup(chunks: list[Chunk]) -> dict[str, Chunk]:
    lookup = dict()
    for chunk in chunks:
        lookup[chunk.chunk_id] = chunk

    return lookup





