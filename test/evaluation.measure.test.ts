import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { erroredQuestionResult, isHit, matchesExpectedFile, measureQuestion, summarizeResults, textContains } from "../src/evaluation/measure.js";
import { effectiveSearchSettings, validateEvalOverrides } from "../src/evaluation/overrides.js";
import type { EvalQuestion } from "../src/evaluation/types.js";
import type { RagCollection } from "../src/collections/types.js";

const question = (overrides: Partial<EvalQuestion> = {}): EvalQuestion => ({
  id: "q1",
  question: "When does the agreement end?",
  expectFile: "agreement.md",
  expectContains: "ends on 31 December",
  ...overrides,
});

describe("matchesExpectedFile", () => {
  it("matches by full path, folder-relative tail, and bare file name, on either separator", () => {
    assert.equal(matchesExpectedFile("docs/hr/agreement.md", "agreement.md"), true);
    assert.equal(matchesExpectedFile("docs/hr/agreement.md", "hr/agreement.md"), true);
    assert.equal(matchesExpectedFile("docs\\hr\\agreement.md", "hr/agreement.md"), true, "windows separators");
    assert.equal(matchesExpectedFile("docs/hr/agreement.md", "docs/hr/agreement.md"), true);
    assert.equal(matchesExpectedFile("docs/hr/agreement.md", "other.md"), false);
    assert.equal(matchesExpectedFile("docs/hr/agreement.md", "hr/other.md"), false);
  });
});

describe("textContains", () => {
  it("is case-insensitive and whitespace-normalised", () => {
    assert.equal(textContains("The agreement  ends\non 31 December 2026.", "ends on 31 december"), true);
    assert.equal(textContains("nothing alike", "ends on 31 december"), false);
  });

  it("reads composed and decomposed letters alike, in the text and in the file name (as npm run eval does)", () => {
    assert.equal(textContains("Sözleşme süresi".normalize("NFD"), "sözleşme"), true);
    assert.equal(textContains("Sözleşme süresi", "sözleşme".normalize("NFD")), true);
    assert.equal(matchesExpectedFile("ik/sözleşme.md".normalize("NFD"), "sözleşme.md"), true);
  });
});

describe("isHit", () => {
  it("needs the right file, and the phrase when the question names one", () => {
    const passage = { sourcePath: "agreement.md", content: "It ends on 31 December 2026." };
    assert.equal(isHit(passage, question()), true);
    assert.equal(isHit({ ...passage, sourcePath: "other.md" }, question()), false);
    assert.equal(isHit({ ...passage, content: "unrelated text" }, question()), false);
    assert.equal(isHit({ ...passage, content: "unrelated text" }, question({ expectContains: null })), true,
      "no phrase: the right file is enough");
    assert.equal(isHit(passage, question({ expectFile: null })), false, "a no-answer question never hits");
  });
});

const settings = (overrides: Partial<{ retrievalK: number; retrievalDistanceThreshold: number }> = {}) => ({
  retrievalK: 5,
  retrievalDistanceThreshold: 0.7,
  ...overrides,
});

describe("measureQuestion", () => {
  it("ranks the first hit, keeps the best distance, and checks the threshold", () => {
    const passages = [
      { sourcePath: "other.md", content: "noise", distance: 0.3 },
      { sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.5 },
    ];
    const result = measureQuestion(question(), passages, settings(), 42);
    assert.equal(result.firstHitRank, 2);
    assert.equal(result.bestDistance, 0.3, "best distance is over all passages, hit or not");
    assert.equal(result.hitWithinThreshold, true);
    assert.equal(result.hitVisible, true, "hit within threshold and k");
    assert.equal(result.correctlyRejected, null, "answerable questions have no rejection flag");
    assert.equal(result.searchMs, 42);
    assert.equal(result.error, null);
    assert.equal(result.passages.length, 2);
    assert.deepEqual(result.passages.map((p) => p.hit), [false, true]);
  });

  it("hit outside the threshold does not count as within", () => {
    const passages = [{ sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.9 }];
    const result = measureQuestion(question(), passages, settings(), 10);
    assert.equal(result.firstHitRank, 1, "the hit is still the hit");
    assert.equal(result.hitWithinThreshold, false, "but a real query would drop it");
    assert.equal(result.hitVisible, false);
  });

  it("hitVisible is what a live search shows: threshold first, then k — not the raw rank", () => {
    // A passage beyond the threshold outranks the hit in the unfiltered measurement; a live search filters it
    // away, so the hit moves up. hitVisible must be computed on the filtered ordering, or it lies both ways.
    const passages = [
      { sourcePath: "near.md", content: "noise", distance: 0.4 },
      { sourcePath: "junk.md", content: "noise", distance: 1.5 },
      { sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.6 },
    ];
    const result = measureQuestion(question(), passages, settings({ retrievalK: 2 }), 10);
    assert.equal(result.firstHitRank, 3, "the raw ordering is reported as measured");
    assert.equal(result.hitVisible, true, "filtered to within-threshold, the hit is rank 2 of k=2");
    // The other direction: a hit within the threshold but behind k closer ones is not visible.
    const buried = measureQuestion(
      question(),
      [
        { sourcePath: "a.md", content: "noise", distance: 0.1 },
        { sourcePath: "b.md", content: "noise", distance: 0.2 },
        { sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.6 },
      ],
      settings({ retrievalK: 2 }),
      10,
    );
    assert.equal(buried.hitWithinThreshold, true, "close enough — the threshold is not what hides it");
    assert.equal(buried.hitVisible, false, "but k=2 truncates it away: the ranking matters, not the label");
  });

  it("no-answer questions: correctly rejected when nothing stays within the threshold", () => {
    const q = question({ expectFile: null, expectContains: null });
    const beyond = measureQuestion(q, [{ sourcePath: "x.md", content: "t", distance: 0.9 }], settings(), 10);
    assert.equal(beyond.correctlyRejected, true);
    const within = measureQuestion(q, [{ sourcePath: "x.md", content: "t", distance: 0.4 }], settings(), 10);
    assert.equal(within.correctlyRejected, false, "anything within the threshold is a wrong answer risk");
    const empty = measureQuestion(q, [], settings(), 10);
    assert.equal(empty.correctlyRejected, true, "no passages at all is a correct rejection");
    assert.equal(empty.firstHitRank, null);
    assert.equal(empty.bestDistance, null);
  });

  it("an errored question carries the error and nothing measured", () => {
    const result = erroredQuestionResult(question(), "the embedding service is not reachable");
    assert.equal(result.error, "the embedding service is not reachable");
    assert.equal(result.firstHitRank, null);
    assert.equal(result.hitVisible, false);
    assert.equal(result.correctlyRejected, null);
    assert.deepEqual(result.passages, []);
  });
});

describe("summarizeResults", () => {
  it("computes hit@1/hit@5/MRR over the answerable questions only", () => {
    const hitPassage = { sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.2 };
    const mk = (rank: number | null) =>
      measureQuestion(
        question(),
        rank === null
          ? [{ sourcePath: "x.md", content: "t", distance: 0.1 }]
          : [
              ...Array.from({ length: rank - 1 }, (_, i) => ({ sourcePath: `n${i}.md`, content: "t", distance: 0.1 })),
              hitPassage,
            ],
        settings(),
        100,
      );
    const noAnswer = measureQuestion(question({ id: "na", expectFile: null, expectContains: null }), [], settings(), 100);
    const summary = summarizeResults([mk(1), mk(3), mk(null), noAnswer]);
    assert.equal(summary.questionCount, 4);
    assert.equal(summary.answerableCount, 3);
    assert.equal(summary.hitAt1, 1 / 3);
    assert.equal(summary.hitAt5, 2 / 3);
    assert.ok(Math.abs((summary.mrr ?? 0) - (1 + 1 / 3 + 0) / 3) < 1e-9, `mrr ${summary.mrr}`);
    assert.equal(summary.hitVisible, 2 / 3, "the hitless question is not visible; the two hits are shallow and close");
    assert.equal(summary.noAnswerCount, 1);
    assert.equal(summary.correctlyRejected, 1);
    assert.equal(summary.errorCount, 0);
    assert.equal(summary.meanSearchMs, 100);
  });

  it("an errored question is excluded from every share and counted, not treated as a miss", () => {
    const hit = measureQuestion(
      question(),
      [{ sourcePath: "agreement.md", content: "It ends on 31 December 2026.", distance: 0.2 }],
      settings(),
      100,
    );
    const errored = erroredQuestionResult(question({ id: "q-err" }), "store timeout");
    const erroredNoAnswer = erroredQuestionResult(question({ id: "na-err", expectFile: null, expectContains: null }), "store timeout");
    const summary = summarizeResults([hit, errored, erroredNoAnswer]);
    assert.equal(summary.questionCount, 3);
    assert.equal(summary.errorCount, 2);
    assert.equal(summary.answerableCount, 1, "the denominator is the measured questions alone");
    assert.equal(summary.noAnswerCount, 0);
    assert.equal(summary.hitAt1, 1, "the error is not a miss: the one measured question hit");
    assert.equal(summary.hitVisible, 1);
    assert.equal(summary.correctlyRejected, null, "no measured no-answer question");
    assert.equal(summary.meanSearchMs, 100, "errored questions count no milliseconds");
  });

  it("empty input gives nulls, not NaN", () => {
    const summary = summarizeResults([]);
    assert.equal(summary.questionCount, 0);
    assert.equal(summary.hitAt1, null);
    assert.equal(summary.mrr, null);
    assert.equal(summary.hitVisible, null);
    assert.equal(summary.errorCount, 0);
  });
});

describe("validateEvalOverrides", () => {
  it("accepts absent and empty overrides", () => {
    assert.deepEqual(validateEvalOverrides(undefined), { overrides: {}, error: null });
    assert.deepEqual(validateEvalOverrides(null), { overrides: {}, error: null });
    assert.deepEqual(validateEvalOverrides({}), { overrides: {}, error: null });
  });

  it("rejects unknown keys and out-of-range values with a reason", () => {
    assert.equal(validateEvalOverrides({ embedModel: "x" }).error, "unknown override: embedModel");
    assert.match(validateEvalOverrides({ retrievalK: 0 }).error ?? "", /retrievalK must be between/);
    assert.match(validateEvalOverrides({ retrievalK: 51 }).error ?? "", /retrievalK must be between/);
    assert.equal(validateEvalOverrides({ retrievalK: 50 }).error, null, "as high as a collection's own retrievalK");
    assert.match(validateEvalOverrides({ rerankModel: "no/such-model" }).error ?? "", /rerankModel must be one of/);
    assert.match(validateEvalOverrides({ retrievalK: 2.5 }).error ?? "", /integer/);
    assert.match(validateEvalOverrides({ mmrLambda: 2 }).error ?? "", /mmrLambda must be between/);
    assert.match(validateEvalOverrides({ rerankCandidates: 3 }).error ?? "", /rerankCandidates must be between/);
    assert.match(validateEvalOverrides({ hybridSearch: "yes" }).error ?? "", /hybridSearch must be a boolean/);
    assert.equal(validateEvalOverrides([]).error, "overrides must be an object");
  });

  it("accepts a full valid set, nulls meaning off/default", () => {
    const { overrides, error } = validateEvalOverrides({
      hybridSearch: false,
      keywordWeight: null,
      rerankModel: null,
      mmr: true,
      mmrLambda: 0.7,
      retrievalK: 8,
      retrievalDistanceThreshold: 1.2,
    });
    assert.equal(error, null);
    assert.equal(overrides.rerankModel, null);
    assert.equal(overrides.retrievalK, 8);
  });
});

describe("effectiveSearchSettings", () => {
  const collection = {
    hybridSearch: true,
    keywordWeight: 0.4,
    rerankModel: "some-reranker",
    rerankCandidates: 20,
    rerankMinScore: 0.5,
    mmr: false,
    mmrLambda: 0.6,
    retrievalK: 5,
    retrievalDistanceThreshold: 1,
  } as RagCollection;

  it("keeps the collection's own values for absent overrides", () => {
    const settings = effectiveSearchSettings(collection, {});
    assert.equal(settings.rerankModel, "some-reranker");
    assert.equal(settings.retrievalK, 5);
    assert.equal(settings.mmrLambda, 0.6);
  });

  it("explicit null in the overrides means off/default — never the collection's own value", () => {
    const settings = effectiveSearchSettings(collection, { rerankModel: null, keywordWeight: null });
    assert.equal(settings.rerankModel, null, "a run can switch the reranker OFF even when the collection has one");
    assert.equal(settings.keywordWeight, null);
  });

  it("overrides win where given", () => {
    const settings = effectiveSearchSettings(collection, { retrievalK: 12, mmr: true, hybridSearch: false });
    assert.equal(settings.retrievalK, 12);
    assert.equal(settings.mmr, true);
    assert.equal(settings.hybridSearch, false);
    assert.equal(settings.retrievalDistanceThreshold, 1, "untouched keys stay the collection's");
  });
});
