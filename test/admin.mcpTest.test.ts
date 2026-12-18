import assert from "node:assert/strict";
import { before, describe, it } from "node:test";
import { readFile } from "node:fs/promises";
import path from "node:path";

/**
 * The MCP test of the admin panel's Use in your app tab. Its protocol helpers (admin/js/mcpProtocol.js) are a
 * plain ES module with no imports and no DOM, loaded here as in the browser; the view is checked statically.
 */

type McpTool = { name: string; inputSchema?: { properties?: Record<string, unknown> } };

type McpProtocol = {
  parseMcpResponse(text: string): unknown;
  mcpToolArguments(tool: McpTool | undefined, form?: { question?: string; k?: string }): Record<string, unknown>;
};

let protocol: McpProtocol;

const searchTool: McpTool = { name: "ragstation_search", inputSchema: { properties: { question: {}, k: {} } } };
const listTool: McpTool = { name: "ragstation_list_collections", inputSchema: { properties: {} } };

function readAdminFile(file: string): Promise<string> {
  return readFile(path.resolve(process.cwd(), "admin", file), "utf8");
}

describe("admin panel MCP test", () => {
  before(async () => {
    protocol = (await import(new URL("../admin/js/mcpProtocol.js", import.meta.url).href)) as McpProtocol;
  });

  it("reads a plain JSON answer", () => {
    assert.deepEqual(protocol.parseMcpResponse(' {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}\n'), {
      jsonrpc: "2.0", id: 1, result: { tools: [] },
    });
  });

  it("reads the data lines of an event-stream answer", () => {
    const text = 'event: message\r\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\r\n\r\n';
    assert.deepEqual(protocol.parseMcpResponse(text), { jsonrpc: "2.0", id: 2, result: { ok: true } });
  });

  it("gives null for an answer with no message and throws on broken JSON", () => {
    assert.equal(protocol.parseMcpResponse(""), null);
    assert.equal(protocol.parseMcpResponse("event: message\n\n"), null);
    assert.throws(() => protocol.parseMcpResponse("data: {broken"));
  });

  it("sends only the arguments the tool's schema has, k as a number and only when set", () => {
    assert.deepEqual(protocol.mcpToolArguments(searchTool, { question: "  What is hybrid search? ", k: "3" }), {
      question: "What is hybrid search?", k: 3,
    });
    assert.deepEqual(protocol.mcpToolArguments(searchTool, { question: "q", k: "" }), { question: "q" });
    assert.deepEqual(protocol.mcpToolArguments(listTool, { question: "q", k: "3" }), {});
    assert.deepEqual(protocol.mcpToolArguments(undefined), {});
  });

  it("is an admin-only section of the Use in your app tab that calls the public MCP endpoint with the chosen key", async () => {
    const [html, view, useInApp] = await Promise.all([
      readAdminFile("index.html"),
      readAdminFile("js/views/mcpTest.js"),
      readAdminFile("js/views/useInApp.js"),
    ]);
    const tab = html.slice(html.indexOf('id="tab-use"'), html.indexOf('id="tab-chatbot"'));
    for (const id of ["useMcpSection", "useMcpKey", "useMcpTool", "useMcpQuestion", "useMcpK", "btnUseMcpConnect", "btnUseMcpCall", "useMcpLog"]) {
      assert.ok(tab.includes(`id="${id}"`), `${id} is in the Use in your app tab`);
    }
    assert.ok(tab.includes('id="useMcpSection" class="hidden'), "hidden until the keys are known to be manageable");
    assert.ok(useInApp.includes("renderMcpTest(manage)"), "shown only to those who manage access keys");
    assert.ok(view.includes("const mcpUrl = () => `${API.rag}/mcp`;"), "the address comes from the panel's API base, not a copy of the path");
    assert.ok(view.includes("await fetch(mcpUrl(), {"), "and is read when a call is made");
    // state.js imports the views that import this one, so a module-level value read from it is still undefined here.
    assert.ok(!/^const \w+ = [^(\n]*\bAPI\./m.test(view), "no module-level value is read from state.js");
    assert.ok(view.includes("Authorization: `Bearer ${key.key}`"), "signs in with the access key");
    assert.ok(view.includes('credentials: "omit"'), "never with the admin's session");
    assert.ok(view.includes('rpc("initialize"') && view.includes('rpc("tools/list"') && view.includes('rpc("tools/call"'));
    assert.ok(view.includes("elements.useMcpLog.textContent +="), "shows the JSON as text, never as HTML");
    assert.ok(!view.includes(".innerHTML"));
  });
});
