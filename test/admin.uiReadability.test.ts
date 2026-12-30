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
  ariaLabel?: string;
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
  extra.setAttribute = (name: string, value: string) => {
    if (name === "aria-label") node.ariaLabel = value;
  };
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
  createRelativeTime(tag: string, className: string, value: unknown, options?: Record<string, string>): StubNode;
  refreshRelativeTimes(root: { querySelectorAll(selector: string): StubNode[] }): void;
  createCopyButton(text: string, what: string): StubNode;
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
  it("counts numbers in names: file2 before file10", () => {
    const numbered = [{ name: "file10.pdf" }, { name: "file2.pdf" }];
    assert.deepEqual(documents.sortFiles(numbered, "name", 1).map((f) => f.name), ["file2.pdf", "file10.pdf"]);
  });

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

describe("jobDurationText", () => {
  it("says how long a finished job ran, and nothing when the timestamps cannot say", async () => {
    const { jobDurationText } = (await import(new URL("../admin/js/views/jobs.js", import.meta.url).href)) as {
      jobDurationText(job: unknown): string | null;
    };
    assert.equal(jobDurationText({ startedAt: "2026-12-30T10:00:00Z", finishedAt: "2026-12-30T10:01:10Z" }), "1 min 10 sec");
    assert.equal(jobDurationText({ startedAt: "2026-12-30T10:00:00Z" }), null);
    assert.equal(jobDurationText({ startedAt: "2026-12-30T10:00:00Z", finishedAt: "2026-12-30T09:59:00Z" }), null);
    assert.equal(jobDurationText({ startedAt: "unreadable", finishedAt: "2026-12-30T10:00:00Z" }), null);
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
    assert.deepEqual(copies.map((node) => (node as unknown as { ariaLabel: string }).ariaLabel).sort(), [
      "Copy the index id phys-9999888877776666",
      "Copy the job id job-1234567890abcdef",
      "Copy the request id req-abcdef1234567890",
    ]);
  });

  it("reads '-'" + " when the row carries no correlation at all", () => {
    const bare = audit.createAuditLogRow({ timestamp: new Date().toISOString(), operation: "admin_sign_in", status: "succeeded" });
    assert.ok(!flatten(bare).some((node) => node.href.includes("#/jobs/")));
    const cell = row.children.findIndex((node) => flatten(node).some((child) => child.href.includes("#/jobs/")));
    assert.equal(textOf(bare.children[cell]!), "-");
  });
});

describe("createRelativeTime", () => {
  it("brings the words up to date in place, without the list being drawn again", () => {
    const realNow = Date.now;
    const value = new Date(realNow()).toISOString();
    const node = dom.createRelativeTime("div", "", value, { prefix: "Finished: " });
    assert.equal(textOf(node), "Finished: just now");
    try {
      Date.now = () => realNow() + 10 * 60000;
      dom.refreshRelativeTimes({ querySelectorAll: () => [node] });
    } finally {
      Date.now = realNow;
    }
    assert.equal(node.textContent, "Finished: 10 min ago");
  });
});

describe("the copy button", () => {
  it("names the id it copies, and shows the full id when the browser refuses", async () => {
    const realNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
    Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: async () => Promise.reject(new Error("denied")) } }, configurable: true });
    const state = (await import(new URL("../admin/js/state.js", import.meta.url).href)) as { elements: { toastContainer: StubNode } };
    let click: (() => Promise<void>) | undefined;
    const create = (globals.document as { createElement: () => StubNode }).createElement;
    (globals.document as Record<string, unknown>).createElement = () => {
      const node = stubElement() as StubNode & Record<string, unknown>;
      node.addEventListener = (type: string, listener: () => Promise<void>) => {
        if (type === "click") click ??= listener;
      };
      Object.assign(node, { classList: { add: () => {} } });
      node.append = (...children: StubNode[]) => node.children.push(...children);
      return node;
    };
    try {
      const button = dom.createCopyButton("job-1234567890abcdef", "job id");
      assert.equal(button.ariaLabel, "Copy the job id job-1234567890abcdef");
      await click?.();
    } finally {
      (globals.document as Record<string, unknown>).createElement = create;
      if (realNavigator) Object.defineProperty(globalThis, "navigator", realNavigator);
    }
    assert.match(textOf(state.elements.toastContainer), /Could not copy\. Job id: job-1234567890abcdef/);
  });
});

describe("the documents filter and sort, on awkward names and values", () => {
  it("matches across the Turkish i and across composed and decomposed letters", () => {
    const files = [{ name: "INVOICE.pdf" }, { name: "\u0130zmir.txt" }, { name: "s\u0327art.txt" }];
    assert.deepEqual(documents.filterFilesByName(files, "inv").map((f) => f.name), ["INVOICE.pdf"]);
    assert.deepEqual(documents.filterFilesByName(files, "izmir").map((f) => f.name), ["\u0130zmir.txt"]);
    assert.deepEqual(documents.filterFilesByName(files, "\u015fart").map((f) => f.name), ["s\u0327art.txt"]);
  });

  it("puts an unreadable date last in both directions", () => {
    const files = [
      { name: "bad", modifiedAt: "not a date" },
      { name: "new", modifiedAt: "2024-01-02T00:00:00Z" },
      { name: "old", modifiedAt: "2024-01-01T00:00:00Z" },
    ];
    assert.deepEqual(documents.sortFiles(files, "modified", 1).map((f) => f.name), ["old", "new", "bad"]);
    assert.deepEqual(documents.sortFiles(files, "modified", -1).map((f) => f.name), ["new", "old", "bad"]);
  });
});

describe("Escape and the job detail", () => {
  it("closes it only on the Jobs view, where it is on screen", async () => {
    const { readFile } = await import("node:fs/promises");
    const main = await readFile(new URL("../admin/js/main.js", import.meta.url), "utf8");
    assert.match(main, /state\.currentView === "jobs" && state\.jobDetailId/);
  });
});

describe("the collection card under the pointer", () => {
  it("keeps the footer's divider apart from the lifted surface in both screens", async () => {
    const { readFile } = await import("node:fs/promises");
    const view = await readFile(new URL("../admin/js/views/collections.js", import.meta.url), "utf8");
    const css = await readFile(new URL("../admin/admin.css", import.meta.url), "utf8");
    // The dark hover surface is #1e293b, the colour the slate-100 divider has there: the line vanished.
    assert.match(view, /border-slate-100 pt-4 group-hover:border-slate-200/);
    assert.match(css, /\.group:hover \.group-hover\\:border-slate-200 \{\s*border-color: #334155;/);
  });
});
