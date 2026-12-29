import type { EvalQuestion, EvalQuestionResult, EvalSummary } from "./types.js";

/** The expected file of a question matches a passage's source path: by full name or folder-relative tail. */
export function matchesExpectedFile(sourcePath: string, expectedFile: string): boolean {
  const normalized = sourcePath.replaceAll("\\", "/");
  const expected = expectedFile.replaceAll("\\", "/");
  return normalized === expected || normalized.endsWith(`/${expected}`) || normalized.split("/").pop() === expected;
}

/** Whitespace-normalised, case-insensitive containment — the retrieval evaluation's own phrase rule. */
export function textContains(text: string, phrase: string): boolean {
  const fold = (s: string) => s.replace(/\s+/g, " ").toLowerCase();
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

/** Measures one question's passages into the per-question result. */
export function measureQuestion(
  question: EvalQuestion,
  passages: Array<{ sourcePath: string; content: string; distance: number }>,
  distanceThreshold: number,
  searchMs: number,
): EvalQuestionResult {
  const flags = passages.map((p) => ({ sourcePath: p.sourcePath, distance: p.distance, hit: isHit(p, question) }));
  const firstHit = flags.find((p) => p.hit);
  const firstHitRank = firstHit ? flags.indexOf(firstHit) + 1 : null;
  const bestDistance = passages.length > 0 ? Math.min(...passages.map((p) => p.distance)) : null;
  const hitWithin = flags.some((p) => p.hit && p.distance <= distanceThreshold);
  return {
    id: question.id,
    question: question.question,
    expectFile: question.expectFile,
    expectContains: question.expectContains,
    firstHitRank,
    bestDistance,
    hitWithinThreshold: hitWithin,
    correctlyRejected: question.expectFile === null ? bestDistance === null || bestDistance > distanceThreshold : null,
    passages: flags.map(({ sourcePath, distance, hit }) => ({ sourcePath, distance, hit })),
    searchMs,
  };
}

const mean = (xs: number[]): number | null => (xs.length === 0 ? null : xs.reduce((a, b) => a + b, 0) / xs.length);
const share = (flags: boolean[]): number | null =>
  flags.length === 0 ? null : flags.filter(Boolean).length / flags.length;

/** The summary line over all per-question results of a run. */
export function summarizeResults(results: EvalQuestionResult[]): EvalSummary {
  const answerable = results.filter((r) => r.expectFile !== null);
  const noAnswer = results.filter((r) => r.expectFile === null);
  const ranks = answerable.map((r) => r.firstHitRank);
  return {
    questionCount: results.length,
    answerableCount: answerable.length,
    hitAt1: share(ranks.map((r) => r === 1)),
    hitAt5: share(ranks.map((r) => r !== null && r <= 5)),
    mrr: mean(ranks.map((r) => (r === null ? 0 : 1 / r))),
    hitWithinThreshold: share(answerable.map((r) => r.hitWithinThreshold)),
    noAnswerCount: noAnswer.length,
    correctlyRejected: share(noAnswer.map((r) => r.correctlyRejected === true)),
    meanSearchMs: mean(results.map((r) => r.searchMs)) ?? 0,
  };
}
