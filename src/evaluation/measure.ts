import type { EvalQuestion, EvalQuestionResult, EvalSummary } from "./types.js";

/**
 * The expected file of a question matches a passage's source path: by full name or folder-relative tail. In a
 * folder collection a bare name therefore also matches a file of that name in a subfolder.
 */
export function matchesExpectedFile(sourcePath: string, expectedFile: string): boolean {
  const fold = (name: string) => name.normalize("NFC").replaceAll("\\", "/");
  const normalized = fold(sourcePath);
  const expected = fold(expectedFile);
  return normalized === expected || normalized.endsWith(`/${expected}`) || normalized.split("/").pop() === expected;
}

/** Whitespace-normalised, case-insensitive containment — the retrieval evaluation's own phrase rule. */
export function textContains(text: string, phrase: string): boolean {
  const fold = (s: string) => s.normalize("NFC").toLowerCase().replace(/\s+/g, " ");
  return fold(text).includes(fold(phrase));
}

/**
 * A passage is a hit when it comes from the expected document and — when the question names a phrase — its text
 * contains the phrase. The same rule as `npm run eval`, so numbers of the two mean the same thing.
 */
export function isHit(passage: { sourcePath: string; content: string }, question: EvalQuestion): boolean {
  if (!question.expectFile || !matchesExpectedFile(passage.sourcePath, question.expectFile)) return false;
  if (!question.expectContains) return true;
  return textContains(passage.content, question.expectContains);
}

/**
 * Measures one question's passages into the per-question result. The run searches unfiltered (no distance
 * threshold) and deep (EVAL_MEASURE_DEPTH), so the measurement sees what a live search's filter would have
 * hidden: hitWithinThreshold and correctlyRejected are computed here, analytically, and vary with the run's
 * threshold — measured inside the search they could only ever restate "something came back". hitVisible applies
 * the run's threshold and k the way a live search would: the passages within the threshold, truncated to k,
 * hold a hit. The ordering itself is never re-sorted, so firstHitRank is a pure ranking measure that two runs
 * compare like with like, whatever their k.
 */
export function measureQuestion(
  question: EvalQuestion,
  passages: Array<{ sourcePath: string; content: string; distance: number }>,
  settings: { retrievalK: number; retrievalDistanceThreshold: number },
  searchMs: number,
): EvalQuestionResult {
  const flags = passages.map((p) => ({ sourcePath: p.sourcePath, distance: p.distance, hit: isHit(p, question) }));
  const firstHit = flags.find((p) => p.hit);
  const firstHitRank = firstHit ? flags.indexOf(firstHit) + 1 : null;
  const bestDistance = flags.length > 0 ? Math.min(...flags.map((p) => p.distance)) : null;
  const hitWithin = flags.some((p) => p.hit && p.distance <= settings.retrievalDistanceThreshold);
  // What a live search answers: only the passages within the threshold, and of them only the first k.
  const visible = flags.filter((p) => p.distance <= settings.retrievalDistanceThreshold).slice(0, settings.retrievalK);
  return {
    id: question.id,
    question: question.question,
    expectFile: question.expectFile,
    expectContains: question.expectContains,
    firstHitRank,
    bestDistance,
    hitWithinThreshold: hitWithin,
    hitVisible: visible.some((p) => p.hit),
    correctlyRejected: question.expectFile === null ? visible.length === 0 : null,
    passages: flags.map(({ sourcePath, distance, hit }) => ({ sourcePath, distance, hit })),
    searchMs,
    error: null,
  };
}

/** A question whose search itself failed: not measured, not a miss — excluded from the hit-rate shares. */
export function erroredQuestionResult(question: EvalQuestion, error: string): EvalQuestionResult {
  return {
    id: question.id,
    question: question.question,
    expectFile: question.expectFile,
    expectContains: question.expectContains,
    firstHitRank: null,
    bestDistance: null,
    hitWithinThreshold: false,
    hitVisible: false,
    correctlyRejected: null,
    passages: [],
    searchMs: 0,
    error,
  };
}

const mean = (xs: number[]): number | null => (xs.length === 0 ? null : xs.reduce((a, b) => a + b, 0) / xs.length);
const share = (flags: boolean[]): number | null =>
  flags.length === 0 ? null : flags.filter(Boolean).length / flags.length;

/**
 * The summary line over all per-question results of a run. A question whose search failed is excluded from
 * every share: an error is not a miss, and counting it as one would measure the outage instead of the retrieval.
 */
export function summarizeResults(results: EvalQuestionResult[]): EvalSummary {
  const measured = results.filter((r) => r.error === null);
  const answerable = measured.filter((r) => r.expectFile !== null);
  const noAnswer = measured.filter((r) => r.expectFile === null);
  const ranks = answerable.map((r) => r.firstHitRank);
  return {
    questionCount: results.length,
    answerableCount: answerable.length,
    hitAt1: share(ranks.map((r) => r === 1)),
    hitAt5: share(ranks.map((r) => r !== null && r <= 5)),
    mrr: mean(ranks.map((r) => (r === null ? 0 : 1 / r))),
    hitWithinThreshold: share(answerable.map((r) => r.hitWithinThreshold)),
    hitVisible: share(answerable.map((r) => r.hitVisible)),
    noAnswerCount: noAnswer.length,
    correctlyRejected: share(noAnswer.map((r) => r.correctlyRejected === true)),
    errorCount: results.length - measured.length,
    meanSearchMs: mean(measured.map((r) => r.searchMs)) ?? 0,
  };
}
