from __future__ import annotations
from dataclasses import dataclass
import spacy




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

# Turns list of splitted chunks into a dict with its id as key (helps with retrieval)
def chunk_lookup(chunks: list[Chunk]) -> dict[str, Chunk]:
    lookup = dict()
    for chunk in chunks:
        lookup[chunk.chunk_id] = chunk

    return lookup


# --- SEMANTIC CHUNKING ---
# Chunk by comparing the differences of 3-sentence windows with 2-sentence overlap, get the distance between 2 windows and put them into a list, then using a threshold, pinpoint which distance is spiking past desired percentile and put a chunk breakpoint in the middle of the 2 windows that the respective distance value represents.

#Ex: W1| W2| W3| W4 | W5, ( W1 has sentence 1, 2, 3; W2 has sentence 2,3,4 and so on)

#embed all windows and get the difference between the 2 windows:
# d1 represent the difference between W1 and W2, d2 represent the difference between W2 and W3 and so one.
# --> [d1,d2,d3,d4]; compare them to the threshold, determine the chunk breakpoint from that
# d3 is spiking --> breakpoint in W3 and W4, which is sentence 345 to 456 which is in sentence 4.


#Tokenizing corpus using spaCy nlp

nlp = spacy.load("en_core_web_sm")


@dataclass
class Sentence:
    text: str
    start_char: int


@dataclass
class Window:
    sentences: list[Sentence]  # e.g. 3 sentences per window
    start_char: int            # start_char of the window's first sentence
    end_char: int              # end char of the window's last sentence


#Split document into a list of Sentence objects  using spaCy
def split_into_sentences(text: str) -> list[Sentence]:
    #TODO
    ...


#Group sentences into overlapping windows (e.g. 3 sentences per window, 2-sentence overlap)
def build_windows(
    sentences: list[Sentence],
    window_size: int = 3,
    window_overlap: int = 2,
) -> list[Window]:
    #TODO
    ...


#Embed a single window into a vector (use custom embedder already implemented)
def embed_window(window: Window) -> list[float]:
    #TODO
    ...


#Embed all windows, keeping index order aligned with the windows list
def embed_windows(windows: list[Window]) -> list[list[float]]:
    #TODO
    ...


#Compute cosine distance between each pair of consecutive window vectors
#len(result) == len(vectors) - 1
def pairwise_distances(vectors: list[list[float]]) -> list[float]:
    #TODO
    ...


#Calculate the cosine distance between 2 window vectors, represented by a float
def cosine_distance(vector1: list[float], vector2: list[float]) -> float:
    #TODO
    ...


#Scan the distance list for spikes past the given percentile threshold and
#return the gap indices (into `distances`) where a chunk break should occur
def find_breakpoints(distances: list[float], percentile: float = 95) -> list[int]:
    #TODO
    ...


#Convert breakpoint gap indices back into char offsets in the original text
def breakpoints_to_char_offsets(windows: list[Window], breakpoint_indices: list[int]) -> list[int]:
    #TODO
    ...


#Entry point mirroring chunk_document: splits a single document into semantically
#coherent chunks instead of fixed-size windows
def semantic_chunk_document(
    doc: dict,
    window_size: int = 3,
    window_overlap: int = 2,
    percentile: float = 95,
) -> list[Chunk]:
    #TODO
    ...








