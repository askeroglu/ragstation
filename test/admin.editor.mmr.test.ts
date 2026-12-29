import assert from "node:assert/strict";
import { beforeEach, describe, it } from "node:test";

/**
 * The MMR fields of the collection editor (admin/js/views/editor.js): what the form sends for the diversity
 * switch and its lambda, in a create and in an update — with the real modules and a stub DOM, the harness of
 * admin.useInAppTab.test.ts. The panel keeps no rules of its own (the limits come from server-info); what is
 * pinned here is the shape of the request: a create sends the switch only when it is ticked (there is no
 * server-wide default to beat), an update sends only what changed, and an emptied lambda is the default again.
 */

const globals = globalThis as unknown as Record<string, unknown>;

type StubNode = {
  id: string;
  classList: { contains(name: string): boolean };
  children: StubNode[];
  firstChild: StubNode | null;
  textContent: string;
  value: string;
  checked: boolean;
  disabled: boolean;
  placeholder: string;
  dataset: Record<string, string>;
};

function stubElement(id = ""): StubNode {
  const classes = new Set<string>();
  const node = {
    id,
    children: [] as StubNode[],
    firstChild: null as StubNode | null,
    textContent: "",
    className: "",
    style: {},
    dataset: {},
    value: "",
    checked: false,
    disabled: false,
    title: "",
    type: "",
    options: [],
    placeholder: "",
    classList: {
      add: (...names: string[]) => names.forEach((name) => classes.add(name)),
      remove: (...names: string[]) => names.forEach((name) => classes.delete(name)),
      contains: (name: string) => classes.has(name),
      toggle: (name: string, force?: boolean) => {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name);
        else classes.delete(name);
        return on;
      },
    },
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
    return child;
  };
  extra.remove = () => {};
  extra.append = (...children: StubNode[]) => children.forEach((child) => (extra.appendChild as (item: StubNode) => StubNode)(child));
  extra.replaceChildren = (...children: StubNode[]) => {
    node.children = children;
    node.firstChild = children[0] ?? null;
  };
  extra.setAttribute = () => {};
  extra.removeAttribute = () => {};
  extra.addEventListener = () => {};
  extra.focus = () => {};
  extra.contains = () => false;
  extra.closest = () => null;
  extra.querySelectorAll = () => [];
  extra.querySelector = () => null;
  return node;
}

const byId = new Map<string, StubNode>();
globals.document = {
  getElementById: (id: string) => {
    if (!byId.has(id)) byId.set(id, stubElement(id));
    return byId.get(id)!;
  },
  querySelector: () => stubElement(),
  querySelectorAll: () => [],
  createElement: () => stubElement(),
  createTextNode: (text: string) => ({ textContent: String(text) }) as unknown as StubNode,
  addEventListener: () => {},
  removeEventListener: () => {},
  activeElement: null,
  hidden: false,
  body: stubElement("body"),
};
globals.setTimeout = () => 0;
globals.clearTimeout = () => {};

type Panel = {
  elements: Record<string, StubNode>;
  state: Record<string, any>;
};
type Editor = {
  buildCollectionPayload(mode: "create" | "update"): Record<string, unknown>;
  readEditorValues(): Record<string, unknown>;
  syncMmrFields(collection: { mmr?: boolean; mmrLambda?: number | null } | null): void;
};

const panel = (await import(new URL("../admin/js/state.js", import.meta.url).href)) as Panel;
const editor = (await import(new URL("../admin/js/views/editor.js", import.meta.url).href)) as Editor;

const serverInfo = (await import(new URL("../admin/js/serverInfo.js", import.meta.url).href)) as { applyServerInfo(): void };

const field = (id: string) => byId.get(id)!;

beforeEach(() => {
  // One clean form for every test: the elements are the same objects for the whole file.
  for (const node of byId.values()) {
    node.value = "";
    node.checked = false;
    delete node.dataset.touched;
  }
  panel.state.editorInitialSnapshot = null;
  panel.state.serverInfo = { mmr: { defaultLambda: 0.5, minLambda: 0, maxLambda: 1 } };
});

describe("the MMR fields of the collection editor", () => {
  it("a create sends the switch only when it is ticked — there is no server default to leave to", () => {
    field("editMmr").checked = false;
    field("editMmrLambda").value = "";
    let payload = editor.buildCollectionPayload("create");
    assert.ok(!("mmr" in payload), "unticked: nothing is sent, the collection starts without MMR");

    field("editMmr").checked = true;
    payload = editor.buildCollectionPayload("create");
    assert.equal(payload.mmr, true, "ticked: the create asks for it");
  });

  it("a create sends a chosen lambda as a number, and nothing when it is empty", () => {
    field("editMmrLambda").value = "0.7";
    assert.equal(editor.buildCollectionPayload("create").mmrLambda, 0.7);
    field("editMmrLambda").value = "";
    assert.ok(!("mmrLambda" in editor.buildCollectionPayload("create")), "empty means the default");
  });

  it("an update sends only what changed: the flipped switch, the touched lambda, null for an emptied one", () => {
    // The saved collection: MMR off, lambda unset — the snapshot the editor keeps when it opens it.
    field("editMmr").checked = false;
    field("editMmrLambda").value = "";
    panel.state.editorInitialSnapshot = editor.readEditorValues();

    // Nothing changed: neither key is sent.
    let payload = editor.buildCollectionPayload("update");
    assert.ok(!("mmr" in payload) && !("mmrLambda" in payload), "an untouched form sends nothing");

    // The switch flipped on: it goes as it is.
    field("editMmr").checked = true;
    payload = editor.buildCollectionPayload("update");
    assert.equal(payload.mmr, true);

    // Back off and a lambda typed: the number goes; emptied again, it goes as null (the default).
    field("editMmr").checked = false;
    field("editMmrLambda").value = "0.3";
    payload = editor.buildCollectionPayload("update");
    assert.ok(!("mmr" in payload), "back at the saved state, the switch is not sent");
    assert.equal(payload.mmrLambda, 0.3);

    // A lambda that was saved is cleared: null, not silence — the server reads null as the default.
    field("editMmrLambda").value = "0.3";
    panel.state.editorInitialSnapshot = editor.readEditorValues();
    field("editMmrLambda").value = "";
    payload = editor.buildCollectionPayload("update");
    assert.equal(payload.mmrLambda, null, "an emptied lambda is the default again");
  });

  it("syncMmrFields fills the form from the collection and takes the lambda's limits from server-info", () => {
    editor.syncMmrFields({ mmr: true, mmrLambda: 0.65 });
    assert.equal(field("editMmr").checked, true);
    assert.equal(String(field("editMmrLambda").value), "0.65");
    assert.equal(field("editMmrLambda").placeholder, "Default: 0.5", "the panel keeps no copy of the default");

    editor.syncMmrFields(null);
    assert.equal(field("editMmr").checked, false, "a new collection starts without MMR");
    assert.equal(field("editMmrLambda").value, "");
  });

  it("a form that was open before the server info arrived gets the default and the limits when it does", () => {
    panel.state.serverInfo = null;
    field("editMmrLambda").placeholder = "";
    editor.syncMmrFields(null);
    assert.equal(field("editMmrLambda").placeholder, "", "nothing is known yet, and the panel does not guess");

    panel.state.serverInfo = { mmr: { defaultLambda: 0.5, minLambda: 0, maxLambda: 1 } };
    serverInfo.applyServerInfo();
    assert.equal(field("editMmrLambda").placeholder, "Default: 0.5");
  });
});
