"""On-disk JSON caching around qasper_eval.load_qasper, so repeated experiment
runs don't re-download and re-flatten the HuggingFace QASPER split every time.

qasper_eval.py is left untouched -- it's complete and self-tested per the task
brief, so caching lives in this thin wrapper instead of being folded into it.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from qasper_eval import Paper, Question, load_qasper


def _cache_path(cache_dir: str, split: str, max_papers: int | None) -> Path:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return Path(cache_dir) / f"{split}_{max_papers if max_papers is not None else 'all'}.json"


def _dict_to_paper(d: dict) -> Paper:
    questions = [
        Question(
            question_id=q["question_id"],
            query=q["query"],
            evidence_spans=[tuple(span) for span in q["evidence_spans"]],
        )
        for q in d["questions"]
    ]
    return Paper(paper_id=d["paper_id"], title=d["title"], text=d["text"], questions=questions)


def load_qasper_cached(
    split: str = "validation",
    max_papers: int | None = 40,
    cache_dir: str = "qasper_cache",
) -> list[Paper]:
    path = _cache_path(cache_dir, split, max_papers)

    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return [_dict_to_paper(d) for d in data]

    papers = load_qasper(split=split, max_papers=max_papers)
    path.write_text(json.dumps([asdict(p) for p in papers], indent=2), encoding="utf-8")
    return papers
