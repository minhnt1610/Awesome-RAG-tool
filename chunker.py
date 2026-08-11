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
    char_start: int
    dataset: str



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
                dataset = doc["dataset"]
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


# --- FIXED-SIZE CHUNKING ---
# Naive baseline to compare against semantic chunking: slide a fixed-width character window across the text with a fixed overlap, no embedding calls.
#Splits a single document into fixed-size, overlapping character chunks
def fixed_size_chunk_document(
    doc: dict,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[Chunk]:

    text = doc["text"]
    step = chunk_size - overlap

    output = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        output.append(
            Chunk(
                chunk_id=f"{doc['id']}_fixed_{len(output)}",
                source_id=doc["id"],
                source_title=doc["title"],
                text=text[start:end],
                char_start=start,
                dataset=doc["dataset"],
            )
        )

        if end == len(text):
            break

        start += step

    return output


def fixed_size_chunk_corpus(
    document: list[dict],
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[Chunk]:

    output = []
    for doc in document:
        output.extend(fixed_size_chunk_document(doc, chunk_size, overlap))
    return output


# --- TOKEN CAP ENFORCEMENT ---
# sentence-transformers silently truncates any input past the model's
# max_seq_length with no warning (confirmed for all-MiniLM-L6-v2: 256 tokens,
# and most chunks from both chunkers exceed it on real text). This is a
# separate pass over either chunker's OUTPUT -- neither chunker's own logic
# changes -- that splits any chunk whose token count (measured with the
# model's real tokenizer, not a char/word heuristic) exceeds the cap.

MAX_CHUNK_TOKENS = 200  # headroom under all-MiniLM-L6-v2's 256


def _token_count(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def _hard_split_by_tokens(text: str, base_offset: int, tokenizer, max_tokens: int) -> list[tuple[str, int]]:
    """Only reached when a single sentence alone exceeds max_tokens (rare).
    Finds split points by binary-searching char length against the real
    tokenizer, rather than decoding token ids back to text -- decoding can
    normalize away characters (case, accents) that WordPiece strips, which
    would make the piece impossible to relocate in the source text.
    Returns (piece_text, local_char_offset) pairs, offsets relative to the
    start of `text`, covering it in order with no gaps."""
    print(f"[warn] single sentence exceeds {max_tokens} tokens, hard-cutting mid-sentence")
    pieces = []
    start = 0
    n = len(text)
    while start < n:
        lo, hi = start + 1, n
        best = start + 1  # guarantees forward progress even in a pathological case
        while lo <= hi:
            mid = (lo + hi) // 2
            if _token_count(text[start:mid], tokenizer) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append((text[start:best], base_offset + start))
        start = best
    return pieces


def _pack_sentences(text: str, tokenizer, max_tokens: int) -> list[tuple[str, int]]:
    """Greedily pack sentences (reusing split_into_sentences, the same
    splitter the semantic chunker already uses, so both paths segment text
    identically) into pieces under max_tokens, adding one sentence at a time
    until the next would exceed the cap. Only hard-cuts mid-sentence when a
    single sentence alone is over the cap. Returns (piece_text, local_char_offset)
    pairs, offsets relative to the start of `text`, in document order."""
    sentences = split_into_sentences(text)
    if not sentences:
        return _hard_split_by_tokens(text, 0, tokenizer, max_tokens) if text.strip() else []

    pieces: list[tuple[str, int]] = []
    group: list[Sentence] = []

    def flush():
        if group:
            piece_text = text[group[0].start_char:group[-1].end_char]
            pieces.append((piece_text, group[0].start_char))

    for sentence in sentences:
        if _token_count(sentence.text, tokenizer) > max_tokens:
            flush()
            group = []
            pieces.extend(_hard_split_by_tokens(sentence.text, sentence.start_char, tokenizer, max_tokens))
            continue

        candidate = group + [sentence]
        candidate_text = text[candidate[0].start_char:candidate[-1].end_char]
        if group and _token_count(candidate_text, tokenizer) > max_tokens:
            flush()
            group = [sentence]
        else:
            group = candidate

    flush()
    return pieces


def enforce_token_cap(
    chunks: list[Chunk],
    max_tokens: int = MAX_CHUNK_TOKENS,
    embedder: Embedder | None = None,
) -> list[Chunk]:
    """Split any chunk exceeding max_tokens into smaller chunks at sentence
    boundaries. Runs on the output of either chunker (or any list[Chunk]).

    Reissues chunk_id sequentially per source_id (f"{source_id}::{index}")
    for the WHOLE output list, not just the split pieces -- a chunk that
    passed through unchanged still gets renumbered, so ids stay contiguous
    and every id in the returned list follows one convention rather than a
    mix of the original scheme and a new one bolted on for splits. This is
    the id that then gets written into both the Qdrant payload and the
    in-memory LexicalRetriever objects, so both retrieval paths keep
    agreeing on it after capping.
    """

    if embedder is None:
        embedder = Embedder()
    tokenizer = embedder.model.tokenizer

    output: list[Chunk] = []
    next_index: dict[str, int] = {}

    for chunk in chunks:
        if _token_count(chunk.text, tokenizer) <= max_tokens:
            pieces = [(chunk.text, 0)]
        else:
            pieces = _pack_sentences(chunk.text, tokenizer, max_tokens)

        for piece_text, local_offset in pieces:
            if not piece_text.strip():
                continue
            idx = next_index.get(chunk.source_id, 0)
            next_index[chunk.source_id] = idx + 1
            output.append(
                Chunk(
                    chunk_id=f"{chunk.source_id}::{idx}",
                    source_id=chunk.source_id,
                    source_title=chunk.source_title,
                    text=piece_text,
                    char_start=chunk.char_start + local_offset,
                    dataset=chunk.dataset,
                )
            )

    return output


















