from __future__ import annotations
from dataclasses import dataclass, field
from embed import Embedder
import numpy as np

@dataclass
#Each chunk needs ID, source's ID and title and the actual text
class Chunk:
    chunk_id: str      # e.g. "doc_2_chunk_1"
    source_id: str     # original document id
    source_title: str
    text: str
    char_start: int    # byte offset into original text — handy for debugging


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


@dataclass
class Sentence:
    text: str
    start_char: int
    end_char: int


@dataclass
class Window:
    sentences: list[Sentence] = field(default_factory=list)  # e.g. 3 sentences per window
    start_char: int = 0           # start_char of the window's first sentence
    end_char: int = 0           # end char of the window's last sentence


#Split document into a list of Sentence objects on "." boundaries
def split_into_sentences(text: str) -> list[Sentence]:
    sentences = []
    parts = text.split(".")

    cursor = 0

    for part in parts:
        part = part.strip()

        if not part:
            continue

        start = text.index(part, cursor)

        end = start + len(part)

        sentences.append(Sentence(text=part, start_char=start, end_char=end))
        cursor = end

    return sentences


    ...


#Group sentences into overlapping windows (e.g. 3 sentences per window, 2-sentence overlap)
def build_windows(
    sentences: list[Sentence],
    window_size: int = 3,
    window_overlap: int = 2,
) -> list[Window]:
    output = []
    cursor = 0

    steps = window_size - window_overlap

    while cursor < len(sentences):
        sentence = sentences[cursor: cursor + window_size]
        if not sentence: 
            break

       
        output.append(Window(sentence, sentence[0].start_char, sentence[-1].end_char))

        if cursor + window_size > len(sentences):
            break

        cursor = cursor + steps

    return output

    

#Embed all windows, keeping index order aligned with the windows list
def embed_windows(windows: list[Window], embedder : Embedder) -> list[list[float]]:
    string = ""
    output = []
    list_string = []

    
    for window in windows:
        for g in window.sentences:
            string += g.text + " "


        list_string.append(string)

        string = ""

    output = embedder.embed(list_string)

    return output



#Compute cosine distance between each pair of consecutive window vectors using numPy lib
#len(result) == len(vectors) - 1
def pairwise_distances(vectors: list[list[float]]) -> list[float]:
    index = 0
    output = []
    while index < len(vectors) - 1:
        i = vectors[index]
        g = vectors[index + 1]

        # Manual formula: 1 - (dot_product / (norm_a * norm_b))
        dot_product = np.dot(i, g)
        norm_i = np.linalg.norm(i)
        norm_g = np.linalg.norm(g)

        cosine_distance = 1 - (dot_product / (norm_i * norm_g))

        output.append(cosine_distance)

        index += 1

    return output
    

#Scan the distance list for spikes past the given percentile threshold and
#return the gap indices where a chunk break should occur
def find_breakpoints(distances: list[float], percentile: float = 95) -> list[int]:
    threshold = np.percentile(distances, percentile)
    output = []
    for index, i in enumerate(distances):
        if i >= threshold:
            output.append(index)


    return output


#Convert breakpoint gap indices back into char offsets in the original text
#breakpoint_indices = the list of indexes where breakpoints should happen
def breakpoints_to_char_offsets(windows: list[Window], breakpoint_indices: list[int]) -> list[int]:

    offsets = []

    for i in breakpoint_indices:
        next_window = windows[i + 1]

        new_sentence = next_window.sentences[-1]

        offsets.append(new_sentence.start_char)

    return offsets

#Splits a single document into semantically coherent chunks based on
#embedding-distance spikes between sentence windows
def semantic_chunk_document(
    doc: dict,
    window_size: int = 3,
    window_overlap: int = 2,
    percentile: float = 95,
    embedder: Embedder | None = None,
) -> list[Chunk]:

    if embedder is None:
        embedder = Embedder()

    output = []

    splitted = split_into_sentences(doc["text"])

    window = build_windows(splitted, window_size, window_overlap)


    embedded = embed_windows(window, embedder)

    distances = pairwise_distances(embedded)

    breakpoints = find_breakpoints(distances, percentile)

    offsets = breakpoints_to_char_offsets(window, breakpoints)


    #Chunnking doc and put them into output
    text = doc["text"]
    #number of offsets which is + 1 of len(text), each concurrent object signifies the start and end of a chunk
    boundaries = [0] + offsets + [len(text)]

    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]

        output.append(
            Chunk(
                chunk_id=f"{doc['id']}_chunk_{len(output)}",
                source_id=doc["id"],
                source_title=doc["title"],
                text=text[start:end],
                char_start=start,
            )
        )

    return output



def semantic_chunk_corpus(document: list[dict],
    window_size: int = 3,
    window_overlap: int = 2,
    percentile: float = 95,
    embedder: Embedder | None = None,
    ) -> list[Chunk]:

    if embedder is None:
        embedder = Embedder()

    output = []

    #extend so that output is a list of Chunks, not a list of list of Chunks from each docs in document
    for doc in document:
         output.extend(semantic_chunk_document(doc, window_size, window_overlap, percentile, embedder))
    return output


















