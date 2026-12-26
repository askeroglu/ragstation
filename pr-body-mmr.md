## What

Per-collection **MMR diversity** (`mmr`, `mmrLambda`): the candidates a search already fetched are re-picked by Maximal Marginal Relevance, so the first `k` passages are not near-copies of one passage. This is the roadmap's first "better search" item ("More varied passages"), implemented exactly in the shape the roadmap describes: over the candidates already fetched, measured with the evaluation before any default is considered.

## How it works

- `retrieveSources` over-fetches 3×k (or 3×rerankCandidates), dedupes repeated texts and applies the distance threshold — unchanged. When the collection has `mmr` on, the surviving pool is then re-picked by LangChain's own `maximalMarginalRelevance` (`@langchain/core/utils/math`, the LangChain-first implementation): first pick = the question's closest passage, every next pick the best `lambda · relevance − (1−lambda) · resemblance-to-picks` trade-off.
- **The vectors come from the store itself.** The picking needs the candidates' embeddings; instead of re-embedding passages per search, they are read back through the adapter's existing `openIndexReader().getChunks(ids)` — the re-index reader every database adapter already implements (verified in all six, memory included). No new adapter method, no cross-database matrix, one bounded read of at most 150 rows per search, surfaced honestly as `timings.mmrMs`.
- **Composition with the reranker is by design, not accident:** without a reranker the picks are the `k` passages in pick order; with one, MMR picks `rerankCandidates` passages and the reranker scores and orders them — so each feature keeps one job: MMR varies *which* passages, the reranker orders them. Hybrid search fuses first; MMR re-picks what the fusion and the threshold left.
- **A failure never fails the search:** a broken vector read keeps the over-fetched order with `mmr.applied: false` and the error logged (same contract as the reranker and the keyword half). A candidate whose vector the store did not answer cannot take part in the trade-off; it is appended after the picks in its own order, so a partial read drops nothing the search found.
- Query-time only, never a re-index: validate reports `mmr`/`mmrLambda` as immediate fields. Off unless a collection switches it on; the sample collection has it on (every optional feature, as before).

## The measurement the roadmap asks for

`npm run eval` gained `--mmr` / `--lambda x` and reports a diversity line for every run: the mean pairwise cosine similarity within the first k passages (lower = more varied). Baseline vs MMR on the eval corpus (83 answerable questions):

| run | hit@1 | hit@5 | MRR | pairwise sim (diversity) |
|---|---|---|---|---|
| baseline | 89% | 100% | 0.94 | 0.733 |
| `--mmr` (λ=0.5) | 89% | 95% | 0.91 | 0.636 |
| `--mmr --lambda 0.7` | 89% | 98% | 0.93 | 0.674 |
| `--mmr --lambda 0.3` | 89% | 92% | 0.90 | 0.628 |

Reading it honestly:

- hit@1 never moves — the first pick is the closest passage by construction.
- The diversity gain is real (0.733 → 0.636 at the default), and it is not free: a few answerable questions lose their hit in the first 5. Inspecting the losses per question shows a consistent cause worth knowing before turning this on: **the lost hits are overlapping sibling chunks** — the answer spans a chunk boundary, the sibling of the best chunk carries it, and MMR counts that deliberate overlap as redundancy. (This is the same overlap the dedupe keeps on purpose, per its own comment.) A collection with neighbouring passages on already softens the cost, because the answer's surroundings reach the context either way.
- That is exactly why this ships as a per-collection choice and not a default: the roadmap says a search change is measured before it becomes a default, and the measurement says the trade is real and parameter-dependent. The eval flags reproduce every number.

## Verification

- `npm test` — full suite green (1590+ tests; new: 6 pure `mmrPickIndexes` unit tests, 6 `retrieveSources`-with-MMR behaviour tests incl. reranker composition and failure fallback, registry round-trip, acceptance PATCH/validate/create round-trip incl. 400s and the public view, server-info capabilities, sample collection pins)
- `npm run typecheck` / `typecheck:test` — clean
- openapi.yaml strict-parser test green; docs contract/links tests green
- eval numbers above (baseline re-run in the same session: unchanged at hit@1 89% / hit@5 100% / MRR 0.94)

## Deliberately out of scope

- **The admin panel form fields.** The API carries `mmr`/`mmrLambda` end to end (server-info capabilities block included, so the panel can read limits and the default from it), but the editor form itself is left out, matching how the metadata-filter UI was handled — happy to add it in a follow-up if you'd rather we do.
- **A server-wide default** (New collections settings). Reranker-style per-collection only for now; whether MMR becomes any kind of default is the evaluation's call, not this PR's.
