/**
 * Evaluation on your own documents: the types. A collection carries a set of evaluation questions (what a user
 * would ask, and which document should answer it); an evaluation run searches every question through the real
 * retrieval path — the same retrieveSources a live `/retrieve` uses — against the collection's active index, and
 * measures how often the right passage would have been found. Runs can override the query-time search settings
 * (hybrid weight, reranker, MMR, k, the distance threshold), so two runs of one question set answer "which
 * setting suits this collection best" — the roadmap's evaluation item. What a run never changes: the embedding —
 * queries must use the model the active index was built with, so comparing embedding models is out of the run's
 * shape (it would need a second index, not a second search).
 */

/**
 * How many runs of one collection are kept, so they can be compared: starting one more sheds the oldest finished
 * run. A run holds up to every question's passages, so without a bound the registry would grow with each run.
 */
export const MAX_EVAL_RUNS_KEPT = 50;

/**
 * How deep a run searches every question, whatever the collection's k: the ranking metrics (hit@1, hit@5, MRR)
 * are properties of the ordering, not of how much of it one collection happens to show, so they are measured at
 * one depth and two runs compare like with like — with k under 5 an honest hit@5 is impossible otherwise. A run
 * whose effective k is deeper searches deeper instead, so its visibility check (hitVisible) never truncates early.
 * The cost is a documented approximation: with MMR on and no reranker the candidate pool depends on k in a live
 * search, so a measured ordering can differ slightly from what a live search with a smaller k returns.
 */
export const EVAL_MEASURE_DEPTH = 10;

/**
 * A run fails when this many questions in a row cannot even be searched (the embedding service down, the store
 * unreachable): whatever is broken is not going to heal inside the same run, and the remaining questions would
 * only keep the run queue busy. Single, scattered failures are recorded per question instead.
 */
export const EVAL_CONSECUTIVE_ERROR_LIMIT = 3;

/** One evaluation question of a collection. */
export type EvalQuestion = {
  /** Stable within the collection (client-given or generated), so runs can be compared per question. */
  id: string;
  question: string;
  /**
   * The document that should answer the question, as the documents listing names it (the file name, or the
   * folder-relative path of a folder collection). Null: a no-answer question — the documents hold no answer and
   * the run measures whether the search correctly keeps everything beyond the distance threshold.
   */
  expectFile: string | null;
  /**
   * A phrase the answering passage carries (case-insensitive, whitespace-normalised), the same rule as the
   * retrieval evaluation's. Null: being in the right file is enough — weaker, and the only shape a no-answer
   * question takes.
   */
  expectContains: string | null;
};

/** The query-time search settings a run may override; absent keys keep the collection's own values. */
export type EvalOverrides = {
  hybridSearch?: boolean;
  keywordWeight?: number | null;
  rerankModel?: string | null;
  rerankCandidates?: number | null;
  rerankMinScore?: number | null;
  mmr?: boolean;
  mmrLambda?: number | null;
  retrievalK?: number;
  retrievalDistanceThreshold?: number;
};

/**
 * The search settings a run effectively searched with: the collection's own at the moment it started, with its
 * overrides laid over them. Recorded on the run, so two runs can be compared without guessing what the
 * collection looked like back then (the collection may have been edited since — the overrides alone do not say).
 */
export type EvalSettings = {
  hybridSearch: boolean;
  keywordWeight: number | null;
  rerankModel: string | null;
  rerankCandidates: number | null;
  rerankMinScore: number | null;
  mmr: boolean;
  mmrLambda: number | null;
  retrievalK: number;
  retrievalDistanceThreshold: number;
};

/** What one question did in one run. */
export type EvalQuestionResult = {
  id: string;
  question: string;
  expectFile: string | null;
  expectContains: string | null;
  /** 1-based rank of the first hit in the measured ordering (EVAL_MEASURE_DEPTH deep, before the threshold); null when none hit. */
  firstHitRank: number | null;
  /** The best passage's distance, hit or not — for the threshold question. */
  bestDistance: number | null;
  /** A hit lay within the run's distance threshold (the search measures unfiltered, so this varies). */
  hitWithinThreshold: boolean;
  /**
   * What a live search with the run's settings would have shown: a hit among the first retrievalK passages
   * that are within the distance threshold. The deployment measure — hitAt1/hitAt5 say how well the pipeline
   * ranks, this says whether the user of these settings would have seen the answer at all.
   */
  hitVisible: boolean;
  /** No-answer questions only: every passage stayed beyond the threshold — the correct rejection. */
  correctlyRejected: boolean | null;
  /** The first passages, short form: file, distance, hit — for the detail view. */
  passages: Array<{ sourcePath: string; distance: number; hit: boolean }>;
  /** Milliseconds the search took (timings.totalMs of the retrieval); 0 for a question whose search failed. */
  searchMs: number;
  /**
   * Why this question could not be searched (embedding service down, store timeout, a step that did not run);
   * null when it was measured. An errored question is not a miss — it is excluded from the hit-rate shares and
   * counted in the summary's errorCount instead.
   */
  error: string | null;
};

/** The summary line of a finished run. */
export type EvalSummary = {
  questionCount: number;
  /** Answerable / no-answer questions that were measured (errored ones excluded): the shares' denominators. */
  answerableCount: number;
  /** Share of answerable questions whose first hit is rank 1 / within the first 5 of the measured ordering. */
  hitAt1: number | null;
  hitAt5: number | null;
  /** Mean reciprocal rank over the answerable questions. */
  mrr: number | null;
  /** Share of answerable questions with a hit inside the distance threshold. */
  hitWithinThreshold: number | null;
  /** Share of answerable questions a live search with the run's settings would have surfaced the answer to. */
  hitVisible: number | null;
  noAnswerCount: number;
  /** Share of no-answer questions correctly rejected. */
  correctlyRejected: number | null;
  /** How many questions could not be searched at all; they are excluded from every share. */
  errorCount: number;
  meanSearchMs: number;
};

export type EvalRunStatus = "running" | "done" | "failed" | "interrupted" | "cancelled";

/** One evaluation run, as the registry stores it. */
export type EvalRun = {
  id: string;
  collectionId: string;
  status: EvalRunStatus;
  /** The overrides the run searched with; null = the collection's own settings. */
  overrides: EvalOverrides | null;
  /**
   * The effective search settings of the run (the collection's own with the overrides over them), snapshotted
   * when it started — what a comparison of two runs is read from. Null on rows written before this was recorded.
   */
  settings: EvalSettings | null;
  /** The questions exactly as they ran (a snapshot: later edits do not rewrite history). */
  questions: EvalQuestion[];
  progressDone: number;
  progressTotal: number;
  summary: EvalSummary | null;
  results: EvalQuestionResult[] | null;
  error: string | null;
  startedAt: string;
  finishedAt: string | null;
};
