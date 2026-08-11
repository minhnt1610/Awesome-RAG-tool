"""
QASPER -> retrieval evaluation harness.

Why QASPER: each question was written by someone who read ONLY the title and
abstract, so the question vocabulary cannot have been copied from the body text.
That structurally removes the lexical-leakage confound that inflates BM25 on
hand-written eval sets. The `evidence` annotations give you gold labels for free.

Pipeline:
    load_qasper()      -> Paper objects (flattened text + evidence char spans)
    build_eval_corpus()-> chunks + queries with gold chunk_ids, for ANY chunker
    evaluate()         -> Recall@k / MRR@k + bootstrap confidence intervals

Your chunker only needs:  split_text(text: str) -> list[str]
(Same interface as Chroma's BaseChunker, so it drops in there too.)

Usage:
    pip install datasets
    python qasper_eval.py --self-test      # no network needed
"""

from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Protocol, Sequence


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Question:
    question_id: str
    query: str
    # Character spans in the flattened paper text that annotators marked as evidence.
    evidence_spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Paper:
    paper_id: str
    title: str
    text: str                       # flattened full text, chunk THIS
    questions: list[Question] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    text: str
    start: int                      # char offset into Paper.text
    end: int


@dataclass
class EvalQuery:
    question_id: str
    query: str
    gold_chunk_ids: set[str]


class Chunker(Protocol):
    def split_text(self, text: str) -> list[str]: ...


# --------------------------------------------------------------------------
# Whitespace-tolerant text location
# --------------------------------------------------------------------------
# Chunkers often re-join sentences with different whitespace, so exact
# str.find() on chunk text is fragile. We search in a whitespace-normalized
# copy and map indices back to the original.

_WS = re.compile(r"\s+")


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space; return (normalized, idx_map)
    where idx_map[i] is the offset in `text` of normalized char i."""
    out: list[str] = []
    idx_map: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space and out:
                out.append(" ")
                idx_map.append(i)
            prev_space = True
        else:
            out.append(ch)
            idx_map.append(i)
            prev_space = False
    return "".join(out), idx_map


def locate_spans(text: str, pieces: Sequence[str], ordered: bool = True) -> list[tuple[int, int] | None]:
    """Find each piece's (start, end) char span in `text`.

    `ordered=True` walks a cursor forward, which is correct for chunks (they
    partition the doc in order) and much faster. Use False for evidence
    paragraphs, which may be out of order.
    """
    norm_text, idx_map = _normalize_with_map(text)
    results: list[tuple[int, int] | None] = []
    cursor = 0

    for piece in pieces:
        norm_piece, _ = _normalize_with_map(piece)
        norm_piece = norm_piece.strip()
        if not norm_piece:
            results.append(None)
            continue

        pos = norm_text.find(norm_piece, cursor if ordered else 0)
        if pos == -1 and ordered:
            pos = norm_text.find(norm_piece)   # fall back to a global search
        if pos == -1:
            results.append(None)
            continue

        start = idx_map[pos]
        end_norm = pos + len(norm_piece) - 1
        end = idx_map[end_norm] + 1
        results.append((start, end))
        if ordered:
            cursor = pos + len(norm_piece)

    return results


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _iter_qas(qas) -> Iterable[dict]:
    """QASPER's `qas` arrives as a dict-of-lists from HF datasets, but as a
    list-of-dicts from the raw JSON. Normalize both to list-of-dicts."""
    if isinstance(qas, list):
        yield from qas
        return
    n = len(qas.get("question", []))
    for i in range(n):
        yield {
            "question": qas["question"][i],
            "question_id": qas["question_id"][i],
            "answers": qas["answers"][i] if "answers" in qas else {},
        }


def _iter_evidence(answers) -> Iterable[str]:
    """Union the evidence paragraphs across all annotators for one question.
    Figures/tables are prefixed 'FLOAT SELECTED' and are skipped -- they are
    not retrievable text."""
    if not answers:
        return
    inner = answers.get("answer", answers) if isinstance(answers, dict) else answers
    if isinstance(inner, dict):
        inner = [inner]
    for ann in inner or []:
        if not isinstance(ann, dict):
            continue
        if ann.get("unanswerable"):
            continue
        for ev in ann.get("evidence", []) or []:
            if ev and not ev.startswith("FLOAT SELECTED"):
                yield ev


def flatten_paper(record: dict) -> Paper:
    """Flatten QASPER's section/paragraph structure into continuous text.

    IMPORTANT: we concatenate paragraphs back together on purpose. Feeding a
    chunker the pre-split paragraph list would hand it the document structure
    for free -- you would be benchmarking a structure-aware chunker, not yours.
    """
    ft = record.get("full_text") or {}
    section_names = ft.get("section_name") or []
    para_groups = ft.get("paragraphs") or []

    parts: list[str] = []
    if record.get("title"):
        parts.append(record["title"])
    if record.get("abstract"):
        parts.append(record["abstract"])

    for i, paras in enumerate(para_groups):
        name = section_names[i] if i < len(section_names) else None
        if name:
            parts.append(name)
        parts.extend(p for p in paras if p and p.strip())

    text = "\n\n".join(parts)

    paper = Paper(paper_id=record.get("id", "?"), title=record.get("title", ""), text=text)

    for qa in _iter_qas(record.get("qas", {})):
        evidence = list(dict.fromkeys(_iter_evidence(qa.get("answers"))))
        if not evidence:
            continue                                  # unanswerable / no evidence
        spans = [s for s in locate_spans(text, evidence, ordered=False) if s]
        if not spans:
            continue                                  # evidence not found in body
        paper.questions.append(
            Question(question_id=qa.get("question_id", ""), query=qa["question"], evidence_spans=spans)
        )

    return paper


def load_qasper(split: str = "validation", max_papers: int | None = 50) -> list[Paper]:
    """Load from HuggingFace. Requires `pip install datasets` and network."""
    from datasets import load_dataset

    ds = load_dataset("allenai/qasper", split=split)
    papers: list[Paper] = []
    for record in ds:
        paper = flatten_paper(record)
        if paper.questions:
            papers.append(paper)
        if max_papers and len(papers) >= max_papers:
            break
    return papers


# --------------------------------------------------------------------------
# Gold labels
# --------------------------------------------------------------------------

def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def build_eval_corpus(
    papers: Sequence[Paper],
    chunker: Chunker,
    min_overlap_ratio: float = 0.5,
) -> tuple[list[Chunk], list[EvalQuery]]:
    """Chunk each paper, then mark a chunk gold for a question when it covers
    at least `min_overlap_ratio` of any one evidence span, OR the evidence span
    covers that ratio of the chunk. The two-way test matters because evidence
    paragraphs and chunks can differ wildly in size: a huge chunk swallowing a
    short evidence paragraph counts, and so does a small chunk sitting entirely
    inside a long evidence paragraph.
    """
    chunks: list[Chunk] = []
    queries: list[EvalQuery] = []

    for paper in papers:
        pieces = chunker.split_text(paper.text)
        spans = locate_spans(paper.text, pieces, ordered=True)

        paper_chunks: list[Chunk] = []
        for i, (piece, span) in enumerate(zip(pieces, spans)):
            if span is None:
                # Chunker altered the text beyond whitespace (dropped/rewrote
                # content). Skip, but surface it -- silently dropping chunks
                # would quietly inflate precision.
                print(f"  [warn] could not locate chunk {i} of {paper.paper_id}")
                continue
            c = Chunk(f"{paper.paper_id}::{i}", paper.paper_id, piece, span[0], span[1])
            paper_chunks.append(c)
        chunks.extend(paper_chunks)

        for q in paper.questions:
            gold: set[str] = set()
            for ev in q.evidence_spans:
                ev_len = max(1, ev[1] - ev[0])
                for c in paper_chunks:
                    ov = _overlap(ev, (c.start, c.end))
                    if not ov:
                        continue
                    c_len = max(1, c.end - c.start)
                    if ov / ev_len >= min_overlap_ratio or ov / c_len >= min_overlap_ratio:
                        gold.add(c.chunk_id)
            if gold:
                queries.append(EvalQuery(q.question_id, q.query, gold))

    return chunks, queries


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI. This is the part your 37-query run was
    missing: without it you cannot tell a real gap from sampling noise."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def evaluate(
    queries: Sequence[EvalQuery],
    retrieve: Callable[[str, int], Sequence[str]],
    k: int = 5,
) -> dict:
    """`retrieve(query, k)` must return ranked chunk_ids. Wire your own
    vector / BM25 / RRF retrievers in here."""
    recalls: list[float] = []
    rrs: list[float] = []

    for q in queries:
        ranked = list(retrieve(q.query, k))[:k]
        hits = sum(1 for cid in ranked if cid in q.gold_chunk_ids)
        recalls.append(hits / len(q.gold_chunk_ids))
        rr = 0.0
        for rank, cid in enumerate(ranked, start=1):
            if cid in q.gold_chunk_ids:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(queries) or 1
    return {
        "n_queries": len(queries),
        f"recall@{k}": sum(recalls) / n,
        f"recall@{k}_ci95": _bootstrap_ci(recalls),
        f"mrr@{k}": sum(rrs) / n,
        f"mrr@{k}_ci95": _bootstrap_ci(rrs),
    }


def compare(results: dict[str, dict], k: int = 5) -> str:
    """Print a config table. If CIs overlap, you cannot claim a winner."""
    lines = [f"{'config':<28}{'Recall@'+str(k):>12}{'95% CI':>20}{'MRR@'+str(k):>10}{'95% CI':>20}"]
    lines.append("-" * 90)
    for name, r in results.items():
        rc, rci = r[f"recall@{k}"], r[f"recall@{k}_ci95"]
        mr, mci = r[f"mrr@{k}"], r[f"mrr@{k}_ci95"]
        lines.append(
            f"{name:<28}{rc:>12.3f}{f'[{rci[0]:.3f}, {rci[1]:.3f}]':>20}"
            f"{mr:>10.3f}{f'[{mci[0]:.3f}, {mci[1]:.3f}]':>20}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Self-test (no network) -- verifies the offset mapping, which is the fiddly part
# --------------------------------------------------------------------------

class _FixedChunker:
    def __init__(self, size: int = 120):
        self.size = size

    def split_text(self, text: str) -> list[str]:
        return [text[i:i + self.size] for i in range(0, len(text), self.size)]


class _WhitespaceManglingChunker(_FixedChunker):
    """Simulates a real chunker that re-joins sentences with its own spacing."""

    def split_text(self, text: str) -> list[str]:
        return [_WS.sub(" ", c).strip() for c in super().split_text(text)]


def _mock_record() -> dict:
    ev1 = "We train a bidirectional LSTM encoder over the token sequence and apply mean pooling."
    ev2 = "Our model reaches an F1 of 84.2 on the test split, outperforming the baseline by 3.1 points."
    return {
        "id": "mock-1",
        "title": "A Mock Paper About Encoders",
        "abstract": "We present a mock system for testing retrieval evaluation harnesses.",
        "full_text": {
            "section_name": ["Introduction", "Method", "Results"],
            "paragraphs": [
                ["Neural retrieval has become a standard component of question answering systems.",
                 "Prior work focuses on whole-document retrieval rather than passage segmentation."],
                [ev1,
                 "Dropout of 0.3 is applied between layers and we optimize with Adam."],
                [ev2,
                 "Ablations show that removing mean pooling costs roughly two F1 points."],
            ],
        },
        "qas": {
            "question": ["What encoder architecture is used?", "What F1 does the model achieve?"],
            "question_id": ["q1", "q2"],
            "answers": [
                {"answer": [{"unanswerable": False, "evidence": [ev1]}]},
                {"answer": [{"unanswerable": False, "evidence": [ev2, "FLOAT SELECTED: Table 2"]}]},
            ],
        },
    }


def _self_test() -> None:
    print("== flatten_paper ==")
    paper = flatten_paper(_mock_record())
    print(f"  paper text: {len(paper.text)} chars, {len(paper.questions)} questions with evidence")
    assert len(paper.questions) == 2, "both questions should survive"

    for q in paper.questions:
        for (s, e) in q.evidence_spans:
            snippet = paper.text[s:e]
            print(f"  {q.question_id}: evidence span ({s},{e}) -> {snippet[:60]!r}")
            assert snippet.strip(), "evidence span must resolve to real text"
    # FLOAT SELECTED evidence must have been dropped
    assert all(len(q.evidence_spans) == 1 for q in paper.questions), "figure evidence should be skipped"
    print("  OK: evidence spans resolve, FLOAT SELECTED skipped\n")

    for label, chunker in [("exact", _FixedChunker(120)), ("whitespace-mangling", _WhitespaceManglingChunker(120))]:
        print(f"== build_eval_corpus [{label}] ==")
        chunks, queries = build_eval_corpus([paper], chunker)
        print(f"  {len(chunks)} chunks, {len(queries)} queries with gold labels")
        assert len(queries) == 2, f"expected 2 labeled queries, got {len(queries)}"
        for q in queries:
            gold_texts = [c.text for c in chunks if c.chunk_id in q.gold_chunk_ids]
            assert gold_texts, "every query needs at least one gold chunk"
            print(f"  {q.question_id}: {len(q.gold_chunk_ids)} gold chunk(s)")
        print("  OK\n")

    print("== evaluate (oracle vs random) ==")
    chunks, queries = build_eval_corpus([paper], _FixedChunker(120))
    all_ids = [c.chunk_id for c in chunks]
    by_q = {q.question_id: q for q in queries}

    def oracle(query: str, k: int) -> list[str]:
        q = next(x for x in queries if x.query == query)
        return list(q.gold_chunk_ids)[:k]

    def worst(query: str, k: int) -> list[str]:
        q = next(x for x in queries if x.query == query)
        return [c for c in all_ids if c not in q.gold_chunk_ids][:k]

    res = {"oracle": evaluate(queries, oracle), "no-hits": evaluate(queries, worst)}
    print(compare(res))
    assert res["oracle"]["recall@5"] == 1.0, "oracle must score 1.0"
    assert res["no-hits"]["recall@5"] == 0.0, "no-hit retriever must score 0.0"
    assert len(by_q) == 2
    print("\nAll self-tests passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="run offline sanity checks")
    ap.add_argument("--papers", type=int, default=50)
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
    else:
        papers = load_qasper(split=args.split, max_papers=args.papers)
        n_q = sum(len(p.questions) for p in papers)
        print(f"Loaded {len(papers)} papers, {n_q} questions with usable evidence.")
        chunks, queries = build_eval_corpus(papers, _FixedChunker(1200))
        print(f"Built {len(chunks)} chunks and {len(queries)} labeled queries.")
