"""Unit tests for chunker.enforce_token_cap (TASK 2, Step 1)."""

from __future__ import annotations

from chunker import Chunk, enforce_token_cap
from embed import Embedder

EMBEDDER = Embedder()  # loaded once, real tokenizer, shared across tests
TOKENIZER = EMBEDDER.model.tokenizer
MAX_TOKENS = 40  # small cap so short synthetic text actually exercises splitting


def _chunk(doc_id: str, text: str, char_start: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_chunk_0",
        source_id=doc_id,
        source_title=doc_id,
        text=text,
        char_start=char_start,
        dataset="test",
    )


def _token_count(text: str) -> int:
    return len(TOKENIZER.encode(text, add_special_tokens=True))


def test_chunk_under_cap_passes_through_unchanged_text():
    chunk = _chunk("doc1", "A short sentence well under the cap.", char_start=5)
    result = enforce_token_cap([chunk], max_tokens=MAX_TOKENS, embedder=EMBEDDER)

    assert len(result) == 1
    assert result[0].text == chunk.text
    assert result[0].char_start == chunk.char_start


def test_chunk_over_cap_splits_into_multiple_pieces_all_under_cap():
    long_text = " ".join(f"This is sentence number {i} in a long chunk." for i in range(20))
    chunk = _chunk("doc2", long_text)
    result = enforce_token_cap([chunk], max_tokens=MAX_TOKENS, embedder=EMBEDDER)

    assert len(result) > 1, "expected the over-cap chunk to split into multiple pieces"
    for piece in result:
        assert _token_count(piece.text) <= MAX_TOKENS


def test_pieces_are_ordered_and_contiguous_in_source_text():
    long_text = " ".join(f"This is sentence number {i} in a long chunk." for i in range(20))
    doc_text_prefix = "PREFIX BEFORE CHUNK. "
    doc_text = doc_text_prefix + long_text
    chunk = _chunk("doc3", long_text, char_start=len(doc_text_prefix))
    result = enforce_token_cap([chunk], max_tokens=MAX_TOKENS, embedder=EMBEDDER)

    starts = [c.char_start for c in result]
    assert starts == sorted(starts), "pieces must stay in document order"

    for piece in result:
        located = doc_text[piece.char_start:piece.char_start + len(piece.text)]
        assert located == piece.text, "piece text must be an exact, locatable slice of the source document"


def test_chunk_ids_are_unique_and_sequential_per_source():
    long_text = " ".join(f"This is sentence number {i} in a long chunk." for i in range(20))
    chunks = [_chunk("docA", long_text), _chunk("docB", "Short chunk under the cap.")]
    result = enforce_token_cap(chunks, max_tokens=MAX_TOKENS, embedder=EMBEDDER)

    ids = [c.chunk_id for c in result]
    assert len(ids) == len(set(ids)), "chunk ids must be unique after reissue"

    doc_a_ids = [c.chunk_id for c in result if c.source_id == "docA"]
    assert doc_a_ids == [f"docA::{i}" for i in range(len(doc_a_ids))], "ids must be sequential per source_id"


def test_single_oversized_sentence_hard_cuts_and_stays_under_cap():
    # One giant run-on "sentence" with no periods at all -- split_into_sentences
    # will return it as a single Sentence, forcing the hard-cut path.
    giant_sentence = "word " * 400
    chunk = _chunk("doc4", giant_sentence.strip())
    result = enforce_token_cap([chunk], max_tokens=MAX_TOKENS, embedder=EMBEDDER)

    assert len(result) > 1
    for piece in result:
        assert _token_count(piece.text) <= MAX_TOKENS

    # reassembled pieces must reconstruct the original text with nothing
    # dropped, duplicated, or reordered
    assert "".join(c.text for c in result) == chunk.text
