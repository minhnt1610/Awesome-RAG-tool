"""Step 5 verification for the QASPER retrieval harness.

Checks 1 (oracle -> Recall@5 == 1.0) and 2 (null -> Recall@5 == 0.0) are
already covered by qasper_eval.py's own --self-test (see its _self_test()),
so they aren't duplicated here -- this file covers the two checks that need
this repo's actual retrievers and a live Qdrant instance: id-space overlap
and the chunk/paper round-trip. Needs a running local Qdrant (same one
full_demo.py / database.py already talk to); no network/HF download needed,
since it uses a small synthetic paper instead of real QASPER data.
"""

from __future__ import annotations

import random

from qasper_eval import Paper, Question, build_eval_corpus, _normalize_with_map
from embed import Embedder
from run_chunking_experiment import (
    FixedChunkerAdapter,
    build_index,
    retrieve_bm25,
    retrieve_vector,
)

TEST_COLLECTION = "qasper_test_harness"


def _mock_paper() -> Paper:
    text = (
        "Introduction\n\n"
        "Neural retrieval has become a standard component of question answering systems. "
        "Prior work focuses on whole-document retrieval rather than passage segmentation.\n\n"
        "Method\n\n"
        "We train a bidirectional LSTM encoder over the token sequence and apply mean pooling. "
        "Dropout of 0.3 is applied between layers and we optimize with Adam.\n\n"
        "Results\n\n"
        "Our model reaches an F1 of 84.2 on the test split, outperforming the baseline by 3.1 points. "
        "Ablations show that removing mean pooling costs roughly two F1 points."
    )
    return Paper(paper_id="mock-1", title="A Mock Paper About Encoders", text=text, questions=[
        Question(question_id="q1", query="What encoder architecture is used?"),
    ])


def _normalize(s: str) -> str:
    norm, _ = _normalize_with_map(s)
    return norm.strip()


def test_round_trip_chunk_text_matches_paper_span():
    paper = _mock_paper()
    chunks, _ = build_eval_corpus([paper], FixedChunkerAdapter(Embedder(), size=60, overlap=10))
    assert len(chunks) >= 3, "need at least 3 chunks for this check"

    sample = random.sample(chunks, 3)
    for c in sample:
        assert _normalize(c.text) == _normalize(paper.text[c.start:c.end]), (
            f"chunk {c.chunk_id} text does not match paper.text[{c.start}:{c.end}] (modulo whitespace)"
        )


def test_vector_and_bm25_return_overlapping_id_space():
    paper = _mock_paper()
    embedder = Embedder()
    chunks, _ = build_eval_corpus([paper], FixedChunkerAdapter(embedder, size=60, overlap=10))
    known_ids = {c.chunk_id for c in chunks}
    assert len(known_ids) >= 3

    index = build_index(chunks, TEST_COLLECTION, embedder, {paper.paper_id: paper.title})

    # Retrieve everything from both arms -- with a tiny corpus and top_k ==
    # total chunk count, both retrievers should return the full id set, just
    # possibly in different order. If they silently draw from different id
    # spaces (e.g. one side using chunk_id, the other using source_id), this
    # is where it would show up as a mismatch instead of a crash.
    query = "What encoder architecture is used?"
    vector_ids = set(retrieve_vector(index, query, len(chunks)))
    bm25_ids = set(retrieve_bm25(index, query, len(chunks)))

    assert vector_ids, "vector retriever returned no ids"
    assert bm25_ids, "bm25 retriever returned no ids"
    assert vector_ids == known_ids, f"vector ids {vector_ids} != known chunk ids {known_ids}"
    assert bm25_ids == known_ids, f"bm25 ids {bm25_ids} != known chunk ids {known_ids}"
    assert vector_ids & bm25_ids == known_ids, "vector and bm25 id spaces don't fully overlap"
