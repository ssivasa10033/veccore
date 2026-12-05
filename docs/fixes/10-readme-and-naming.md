# Fix 10: README overclaimed; demo names overstated what they do

**Severity:** presentation / credibility
**Files:** `README.md`, `python/cli.py`, `data/flavors.json`, `examples/mini_rag_search.py` → `examples/mini_doc_search.py`, `Makefile`

## Problem

The README read like marketing copy, which undercut the parts that are solid:

- The headline numbers relied on the weak baseline from [fix 03](03-fair-numpy-baselines.md).
- Coined labels like "Bitmask Gatekeeper", "Similarity Judge", "flagship dataset".
- "2 bitwise CPU instructions" for the mask test, which actually compiles to two AND/compare pairs plus branches.
- "Flavor Genetics" for 62 hand-scored items. Nothing about them is genetic or measured.
- "Mini-RAG" for an example that does lexical retrieval over hashed trigrams with no generation step.
- The loop-fission explanation, which [fix 02](02-cached-cosine-norms.md) made obsolete.
- No statement of limits: brute force only, no delete, ID cap, threading rules.

## Fix

**README rewrite.** It's about half the length, and its claims are backed by tests or benchmarks.

- The one-paragraph intro states what it is and the honest result: parity with tuned NumPy unfiltered, 1.3–1.7x faster filtered at 50k, ~100–300x faster than pure Python.
- New **"What it is, and what it isn't"** table: exact kNN only, no ANN, no delete, 2³² − 1 vector cap, threading model, and a size guideline for when brute force stops being enough.
- **Benchmarks:** machine, compiler and method stated up front (median of 3 × 150 queries, best-of-two NumPy strategies, parity checked). Tables are regenerated and include the cases VecCore loses (0.73x at 1k unfiltered), with a plain explanation of why. There's an explicit note on where the old 3.55x came from, and instructions to reproduce and re-plot.
- The API tables cover `add_batch`, `update`, `search(num_threads=…)` and `vec_search_range`, plus the thread-safety contract.
- The demo section says plainly that the vectors are hand-labelled and the dataset demonstrates filtering and blending, not a flavor model.
- The testing section lists all the new targets (`test-portable-io`, `test-limits`, `test-python-asan`).
- A changelog line links to `docs/fixes/`.

**Naming:**

- "Flavor Genetics" → "Flavor Profiles" in the CLI banner, help text, argparse description and dataset name.
- `examples/mini_rag_search.py` → `examples/mini_doc_search.py` (renamed with `git mv`). Its docstring now says it's the retrieval half of a RAG pipeline and that matching is lexical, not semantic. Makefile updated.
- The playful "Film DNA" label in the movie example stayed: it's clearly whimsical and makes no claim.

## Not changed

The commit history ("Phase 1" … "Phase 7", "Milestone 1") stays as is, since rewriting published history would need a force-push. For future commits, messages that say what changed and why (e.g. `search: cache vector norms so cosine is one pass`) read better to reviewers than phase numbers.
