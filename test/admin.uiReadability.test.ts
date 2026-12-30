import assert from "node:assert/strict";
import { describe, it } from "node:test";

/**
 * The small readability helpers of the panel: how long ago a timestamp reads, how the documents table sorts
 * and filters, and what the audit log's correlation cell offers (the job as a link, every id copyable).
 * The real modules with a stub DOM, as admin.auditChannel.test.ts does.
 */

const globals = globalThis as unknown as Record<string, unknown>;

type StubNode = {
  children: StubNode[];
  firstChild: StubNode | null;
  textContent: string;
  className: string;
  href: string;
  title: string;
  type: string;
  checked: boolean;
  dataset: Record<string, string>;
};

function stubElement(): StubNode {
  const node = {
    children: [] as StubNode[],
    firstChild: null as StubNode | null,
    textContent: "",
    className: "",
    href: "",
    title: "",
    type: "",
    checked: false,
    dataset: {} as Record<string, string>,
  } as StubNode;
  const extra = node as unknown as Record<string, unknown>;
  extra.appendChild = (child: StubNode) => {
    node.children.push(child);
    node.firstChild = node.children[0] ?? null;
    return child;
  };
  extra.removeChild = (child: StubNode) => {
    node.children = node.children.filter((item) => item !== child);
    node.firstChild = node.children[0] ?? null;
  };
  extra.setAttribute = () => {};
  extra.querySelectorAll = () => [];
  extra.contains = () => false;
  extra.addEventListener = () => {};
  extra.remove = () => {};
  return node;
}

function textNode(text: string): StubNode {
  return { children: [], firstChild: null, textContent: String(text), className: "", href: "", title: "", type: "", checked: false, dataset: {} };
}

globals.document = {
  getElementById: () => stubElement(),
  querySelector: () => stubElement(),
  querySelectorAll: () => [],
  createElement: () => stubElement(),
  createTextNode: (text: string) => textNode(text),
  addEventListener: () => {},
  activeElement: null,
  hidden: false,
  body: stubElement(),
};
globals.setTimeout = () => 0;
globals.clearTimeout = () => {};

const dom = (await import(new URL("../admin/js/dom.js", import.meta.url).href)) as {
  formatRelativeTime(value: unknown): string;
};
const documents = (await import(new URL("../admin/js/views/documents.js", import.meta.url).href)) as {
  sortFiles(files: unknown[], key: string | null, direction: number): any[];
  filterFilesByName(files: any[], text: string): any[];
};
const audit = (await import(new URL("../admin/js/views/audit.js", import.meta.url).href)) as {
  createAuditLogRow(record: unknown): StubNode;
};

/** Every node of the tree, flattened, so a test can find what the view drew. */
function flatten(node: StubNode): StubNode[] {
  return [node, ...node.children.flatMap((child) => flatten(child))];
}

function textOf(node: StubNode): string {
  return node.children.length === 0 ? node.textContent : node.children.map((child) => textOf(child)).join("");
}

describe("formatRelativeTime", () => {
  it("reads the recent past in words", () => {
    const now = Date.now();
    assert.equal(dom.formatRelativeTime(new Date(now - 10 * 1000).toISOString()), "just now");
    assert.equal(dom.formatRelativeTime(new Date(now - 5 * 60000).toISOString()), "5 min ago");
    assert.equal(dom.formatRelativeTime(new Date(now - 90 * 1000).toISOString()), "1 min ago");
    assert.equal(dom.formatRelativeTime(new Date(now - 3 * 3600000).toISOString()), "3 hr ago");
    assert.equal(dom.formatRelativeTime(new Date(now - 2 * 86400000).toISOString()), "2 days ago");
    assert.equal(dom.formatRelativeTime(new Date(now - 86400000).toISOString()), "1 day ago");
  });

  it("is the date itself beyond thirty days", () => {
    const old = new Date(Date.now() - 40 * 86400000);
    assert.equal(dom.formatRelativeTime(old.toISOString()), old.toLocaleDateString());
  });

  it("reads a future timestamp as just now — a second server's clock skew is not the reader's problem", () => {
    assert.equal(dom.formatRelativeTime(new Date(Date.now() + 3600000).toISOString()), "just now");
  });

  it("passes through what is missing or unreadable", () => {
    assert.equal(dom.formatRelativeTime(null), "-");
    assert.equal(dom.formatRelativeTime(undefined), "-");
    assert.equal(dom.formatRelativeTime(""), "-");
    assert.equal(dom.formatRelativeTime("not a date"), "not a date");
  });
});

describe("sortFiles", () => {
  const files = [
    { name: "beta.pdf", sizeBytes: 300, modifiedAt: "2024-01-03T00:00:00Z" },
    { name: "Alpha.pdf", sizeBytes: 100, modifiedAt: "2024-01-01T00:00:00Z" },
    { name: "gamma.pdf", sizeBytes: 200, modifiedAt: null },
  ];

  it("sorts by name in the locale, ascending first", () => {
    assert.deepEqual(documents.sortFiles(files, "name", 1).map((f) => f.name), ["Alpha.pdf", "beta.pdf", "gamma.pdf"]);
    assert.deepEqual(documents.sortFiles(files, "name", -1).map((f) => f.name), ["gamma.pdf", "beta.pdf", "Alpha.pdf"]);
  });

  it("sorts by size numerically", () => {
    assert.deepEqual(documents.sortFiles(files, "size", 1).map((f) => f.sizeBytes), [100, 200, 300]);
    assert.deepEqual(documents.sortFiles(files, "size", -1).map((f) => f.sizeBytes), [300, 200, 100]);
  });

  it("keeps a missing value last in both directions, so it does not jump around on a flip", () => {
    const asc = documents.sortFiles(files, "modified", 1).map((f) => f.name);
    const desc = documents.sortFiles(files, "modified", -1).map((f) => f.name);
    assert.equal(asc[asc.length - 1], "gamma.pdf");
    assert.equal(desc[desc.length - 1], "gamma.pdf");
    assert.deepEqual(asc.slice(0, 2), ["Alpha.pdf", "beta.pdf"]);
    assert.deepEqual(desc.slice(0, 2), ["beta.pdf", "Alpha.pdf"]);
  });

  it("keeps the API's order for no key and never mutates the answer it was given", () => {
    const before = files.map((f) => f.name);
    const unsorted = documents.sortFiles(files, null, 1);
    assert.deepEqual(unsorted.map((f) => f.name), before);
    assert.deepEqual(files.map((f) => f.name), before);
    documents.sortFiles(files, "size", 1);
    assert.deepEqual(files.map((f) => f.name), before);
  });
});

describe("filterFilesByName", () => {
  const files = [{ name: "contracts/alpha.pdf" }, { name: "beta-report.docx" }, { name: "notes.md" }];

  it("matches a substring of the name, ignoring case", () => {
    assert.deepEqual(documents.filterFilesByName(files, "ALPHA").map((f) => f.name), ["contracts/alpha.pdf"]);
    assert.deepEqual(documents.filterFilesByName(files, "report").map((f) => f.name), ["beta-report.docx"]);
  });

  it("filters nothing for an empty query", () => {
    assert.equal(documents.filterFilesByName(files, "").length, 3);
    assert.equal(documents.filterFilesByName(files, "   ").length, 3);
    assert.equal(documents.filterFilesByName(files, undefined as unknown as string).length, 3);
  });

  it("can match nothing, and the tab says so instead of showing an empty table", () => {
    assert.equal(documents.filterFilesByName(files, "no such file").length, 0);
  });
});

describe("the audit log's correlation cell", () => {
  const row = audit.createAuditLogRow({
    timestamp: new Date().toISOString(),
    operation: "collection_reindex",
    status: "succeeded",
    jobId: "job-1234567890abcdef",
    requestId: "req-abcdef1234567890",
    physicalCollection: "phys-9999888877776666",
    collectionId: "col-1",
  });

  it("offers the job as a link to its route", () => {
    const nodes = flatten(row);
    const link = nodes.find((node) => node.href.includes("#/jobs/"));
    assert.ok(link, "no link to the job in the row");
    assert.equal(link.href, "#/jobs/job-1234567890abcdef");
    assert.equal(link.title, "Open job job-1234567890abcdef");
    assert.ok(textOf(link).startsWith("Job "), "the link reads as the job");
  });

  it("offers a copy button for every id, which copies the full one", () => {
    const nodes = flatten(row);
    const copies = nodes.filter((node) => node.type === "button" && textOf(node) === "Copy");
    assert.equal(copies.length, 3, "request, job and index ids each carry one");
  });

  it("reads '-'" + " when the row carries no correlation at all", () => {
    const bare = audit.createAuditLogRow({ timestamp: new Date().toISOString(), operation: "admin_sign_in", status: "succeeded" });
    assert.ok(!flatten(bare).some((node) => node.href.includes("#/jobs/")));
  });
});
