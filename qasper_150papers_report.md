# QASPER chunking experiment — 150-paper run (post token-cap fix)

Raw per-query results: `results/qasper_1786422502.json` (gitignored, regenerable
via `python run_chunking_experiment.py --papers 150 --split validation`, uses the
cached QASPER split under `qasper_cache/` so it doesn't re-download).

## Step 3 — fix verification (before scaling)

- **0.0% token overflow in both configs** (0/4944 semantic chunks, 0/6173 fixed
  chunks exceed 256 tokens; max observed = 200 in both, exactly at the cap).
- Token length distribution:
  - semantic: p50=177 p90=197 p99=200 max=200
  - fixed: p50=146 p90=172 p99=197 max=200
- Existing test suite (7 tests, including the id-space check against live Qdrant)
  passes. `full_demo.py` exits 0.

## Step 2 — size re-matching

No separate code change was needed: `main()` already measures the semantic
chunker's mean output size *after* `build_eval_corpus()` returns (i.e. after
`enforce_token_cap` has run inside the adapter) and configures the fixed
chunker from that number. Wiring the cap into the adapters (Step 1) made this
automatically re-measure post-cap.

- Semantic: 4944 chunks, mean 683 chars
- Fixed: configured at size=683 (semantic's measured mean) to match, but its
  *realized* mean came out at 643 chars / 6173 chunks — some fixed-size chunks
  built at the 683-char target still individually exceeded 200 tokens and were
  further split by the same cap, pulling fixed's realized mean down slightly.
  This is expected: the cap applies uniformly to both chunkers' output.

## Step 4 — the 6-cell grid (n=478 labeled queries, 0 dropped in either config)

| config | Recall@5 | 95% CI | MRR@5 | 95% CI |
|---|---|---|---|---|
| semantic + vector | 0.116 | [0.093, 0.141] | 0.108 | [0.085, 0.132] |
| semantic + bm25   | 0.156 | [0.129, 0.184] | 0.140 | [0.116, 0.168] |
| semantic + hybrid | 0.158 | [0.130, 0.186] | 0.153 | [0.126, 0.183] |
| fixed + vector    | 0.110 | [0.088, 0.133] | 0.118 | [0.096, 0.142] |
| fixed + bm25      | 0.137 | [0.112, 0.162] | 0.130 | [0.106, 0.156] |
| fixed + hybrid    | 0.140 | [0.114, 0.165] | 0.151 | [0.124, 0.179] |

## Step 5 — which comparisons are actually supportable

Checked every pairwise CI overlap across both metrics. **Every single pairwise
comparison in this grid has overlapping 95% CIs — none are supportable, even
at n=478.** Specifically:

- vector vs. bm25 (same chunking): overlaps on both Recall@5 and MRR@5, both
  chunking strategies.
- vector vs. hybrid (same chunking): overlaps in all four checks (closest gap:
  semantic MRR@5, vector upper=0.132 vs hybrid lower=0.126 — an overlap of only
  0.006, the nearest thing to a real difference in the whole grid, still not
  supportable).
- bm25 vs. hybrid (same chunking): overlaps heavily, point estimates nearly
  identical.
- semantic vs. fixed (same method): overlaps on every method, both metrics.

No cell in this grid is distinguishable from any other at 95% confidence.

## Direct answers

**Does vector retrieval improve after the fix, and by how much?**
No clean answer is possible from what was run. The fix bundles two effects
together — fixing truncation *and* shrinking mean chunk size (2399→683 chars
for semantic) — and only an apples-to-apples same-paper-set comparison exists
at n=13 (the 5-paper smoke test), where vector recall actually *decreased*
after the fix (semantic 0.327→0.244, fixed 0.308→0.103). That comparison is
itself noise-dominated (CIs span roughly ±0.15-0.25 at n=13) and confounded by
the chunk-count/granularity change, so it cannot support a causal claim either
way. No 150-paper *pre-fix* run exists to compare against post-fix at matching
statistical power — that would require re-running the uncapped version at the
same scale, which wasn't done here. **Plainly: the expected "vector improves
substantially" was not observed in the one controlled comparison available,
and the scaled-up run alone can't answer this question without a matching
pre-fix baseline at the same n.**

**Does BM25 still beat vector? If so, the truncation hypothesis was wrong.**
Point estimates still favor BM25 in both chunking configs (semantic: 0.156 vs
0.116; fixed: 0.137 vs 0.110), but **the CIs overlap in both cases** — this is
no longer a supportable claim at 95%, unlike the pre-fix 5-paper run where the
gap looked sharper. So: not "BM25 still wins" and not "vector caught up
either" — the honest read is *undecided*, and the apparent pre-fix BM25
advantage may well have been inflated by the very truncation this task fixed
(consistent with, not proof of, the original hypothesis).

**Does semantic chunking beat fixed on a like-for-like comparison, or not?**
**No — semantic chunking does not demonstrably beat fixed chunking.** Semantic's
point estimates are marginally higher on 4 of 6 cells, but every single
semantic-vs-fixed comparison has overlapping CIs. Reporting this plainly per
the task's own instruction: this grid does not support "semantic chunking
wins," even with a token cap fix and 478 queries.

## What would actually move this forward

The grid is currently under-powered for the effect sizes it's finding (~0.02-0.04
point gaps against ~0.02-0.03 CI half-widths) — scaling further (more papers,
or all of `validation`+`train`) is the direct lever, since every comparison here
sits right at the edge of significance rather than nowhere near it. Separately,
answering the "did the fix help vector" question properly needs a matched
pre-fix run at the same n=478 scale, not just the n=13 smoke comparison used here.
