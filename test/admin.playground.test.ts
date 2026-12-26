import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { before, describe, it } from "node:test";
import { parseDocument } from "yaml";

// The panel module is plain browser JavaScript; loaded by URL so the TypeScript check does not need
// declarations for it. state.js looks up the page's elements at import time, so a minimal `document`
// stands in for the browser while loading it.
type TimingBars = { rows: Array<{ key: string; label: string; ms: number; width: number; color: string }>; scale: number; isTotal: boolean; total: number; widest: number };
let timingBars: (timings: unknown) => TimingBars | null;
let describeSourceLocation: (source: Record<string, unknown>) => string;

before(async () => {
  const stub = () => null;
  (globalThis as Record<string, unknown>).document = { getElementById: stub, querySelector: stub, querySelectorAll: () => [] };
  const url = pathToFileURL(path.resolve(process.cwd(), "admin", "js", "views", "playground.js")).href;
  ({ timingBars, describeSourceLocation } = await import(url) as {
    timingBars: (timings: unknown) => TimingBars | null;
    describeSourceLocation: (source: Record<string, unknown>) => string;
  });
});

const TIMINGS = {
  queueMs: 0,
  embeddingMs: 3068,
  searchMs: 673,
  keywordSearchMs: 818,
  mmrMs: 412,
  rerankMs: 8290,
  neighboursMs: 580,
  totalMs: 13446,
};

/**
 * The timing fields docs/openapi.yaml names on a retrieve or a query response, in the contract's order: the
 * contract is what the panel takes its knowledge from ("API first"), so a step the server reports and the bar does
 * not name is a gap in the panel, not in the test. A fixture written next to the panel's own list cannot catch
 * one — it leaves out exactly what the panel never learned.
 */
async function contractTimingFields(): Promise<{ retrieval: string[]; queryOnly: string[] }> {
  const text = await fs.readFile(path.resolve(process.cwd(), "docs/openapi.yaml"), "utf8");
  type Schema = { properties?: Record<string, unknown>; allOf?: Array<{ $ref?: string; properties?: Record<string, unknown> }> };
  const schemas = (parseDocument(text).toJS() as { components: { schemas: Record<string, Schema> } }).components.schemas;
  const retrieval = Object.keys(schemas.RetrievalTimings!.properties ?? {});
  // QueryTimings is `allOf: [the retrieval's, the generation pair]`; the pair is what a query adds.
  const parts = schemas.QueryTimings!.allOf ?? [];
  assert.equal(parts.filter((part) => part.$ref === "#/components/schemas/RetrievalTimings").length, 1,
    "QueryTimings is the retrieval's timings plus generation");
  const queryOnly = parts.filter((part) => !part.$ref).flatMap((part) => Object.keys(part.properties ?? {}));
  return { retrieval, queryOnly };
}

describe("playground timingBars", () => {
  it("keeps the server's order, only the steps it reported, each as a share of the total; the total itself is no segment", () => {
    const bars = timingBars(TIMINGS)!;
    assert.ok(bars.isTotal);
    assert.equal(bars.scale, 13446);
    assert.equal(bars.total, 13446);
    assert.deepEqual(bars.rows.map((row) => [row.key, row.ms]), [
      ["queueMs", 0],
      ["embeddingMs", 3068],
      ["searchMs", 673],
      ["keywordSearchMs", 818],
      ["mmrMs", 412],
      ["rerankMs", 8290],
      ["neighboursMs", 580],
    ]);
    assert.ok(!bars.rows.some((row) => row.key === "totalMs"), "the bar adds up to the total, no segment for it");
    assert.equal(bars.rows[0]!.width, 1, "a 0 ms step is still a visible sliver");
    assert.ok(bars.rows[1]!.width < bars.rows[5]!.width, "embedding is narrower than the longer rerank");
  });

  it("falls back to the largest step when the server reported no total", () => {
    const bars = timingBars({ embeddingMs: 100, searchMs: 50 })!;
    assert.equal(bars.isTotal, false);
    assert.equal(bars.scale, 100);
    assert.equal(bars.widest, 100);
    assert.equal(bars.rows[0]!.width, 100);
    assert.equal(bars.rows[1]!.width, 50);
  });

  it("gives every step its own colour", () => {
    const colors = timingBars(TIMINGS)!.rows.map((row) => row.color);
    assert.equal(new Set(colors).size, colors.length, "one colour per step");
    assert.ok(colors.every((color) => /^#[0-9a-f]{6}$/i.test(color)));
  });

  it("shows every step the API contract names, in the server's order", async () => {
    // This is the test that catches a step the panel never learned: the field list comes from the contract, not
    // from the panel's own table, so a missing step fails here although a fixture beside the panel would not.
    const { retrieval, queryOnly } = await contractTimingFields();
    assert.ok(retrieval.length > 0 && queryOnly.length > 0);
    const steps = [...retrieval, ...queryOnly].filter((field) => field !== "totalMs");
    const bars = timingBars(Object.fromEntries(steps.map((field) => [field, 10])))!;
    // The contract lists the retrieval's fields with totalMs last and the generation pair after them; the bar
    // leaves the total out (it is what the bar adds up to) and keeps every other step where the server put it.
    assert.deepEqual(bars.rows.map((row) => row.key), [...retrieval.filter((field) => field !== "totalMs"), ...queryOnly]);
    assert.ok(bars.rows.every((row) => /^#[0-9a-f]{6}$/i.test(row.color)), "every step has a colour of its own");
  });

  it("gives nothing without usable timings", () => {
    assert.equal(timingBars(null), null);
    assert.equal(timingBars(undefined), null);
    assert.equal(timingBars({}), null);
  });
});

describe("playground describeSourceLocation", () => {
  it("says where a passage is, every location field the API returns included", () => {
    assert.equal(describeSourceLocation({ pageNumber: 3, pageEnd: 4 }), "pages 3-4");
    assert.equal(describeSourceLocation({ slideNumber: 7 }), "slide 7");
    assert.equal(describeSourceLocation({ sheet: "Offices", rowStart: 2, rowEnd: 21 }), "sheet Offices, rows 2-21");
    assert.equal(describeSourceLocation({ section: "A > B" }), "section A > B");
    // The location of a JSON / JSON Lines passage: without it a record's citation is missing from the answers.
    assert.equal(describeSourceLocation({ recordId: "alert-temperature" }), "record alert-temperature");
    assert.equal(describeSourceLocation({ recordId: "7" }), "record 7", "a position used as a record id");
    assert.equal(describeSourceLocation({ rowStart: 5, recordId: "KB-001", section: "Intro" }), "row 5, record KB-001, section Intro");
    assert.equal(describeSourceLocation({}), "");
  });
});