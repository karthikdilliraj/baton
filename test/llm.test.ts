// v0.2 model-layer tests: per-call config, thinking formats + replay, usage,
// retry, cancellation, hygiene — all offline with a stubbed fetch.
import assert from "node:assert/strict";
import { afterEach, test } from "bun:test";
import { complete, createClient, fromWire, sanitizeAnswer, toWire, type Message } from "../src/llm.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

interface Captured {
  url: string;
  body: Record<string, unknown>;
  headers: Record<string, string>;
}

function stubFetch(responder: (call: Captured, attempt: number) => Response) {
  const calls: Captured[] = [];
  globalThis.fetch = (async (url: unknown, init: { body: string; headers: Record<string, string>; signal?: AbortSignal }) => {
    if (init.signal?.aborted) throw new DOMException("This operation was aborted", "AbortError");
    const captured = { url: String(url), body: JSON.parse(init.body), headers: init.headers };
    calls.push(captured);
    return responder(captured, calls.length);
  }) as typeof fetch;
  return calls;
}

const ok = (message: Record<string, unknown>, usage?: Record<string, unknown>) =>
  new Response(JSON.stringify({ choices: [{ message }], usage }), { status: 200 });

const userMsg: Message[] = [{ role: "user", content: "hi" }];
const toolDef = { name: "t", description: "t", parameters: { type: "object", properties: {} } };

test("per-call endpoint, key, model, maxTokens override env", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  await complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k", model: "m", maxTokens: 123 });
  assert.equal(calls[0].url, "http://stub/v1/chat/completions");
  assert.equal(calls[0].headers.authorization, "Bearer k");
  assert.equal(calls[0].body.model, "m");
  assert.equal(calls[0].body.max_tokens, 123);
});

test("minimal request: no tool_choice or max_tokens unless configured", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  await complete(userMsg, [toolDef], { baseURL: "http://stub/v1", apiKey: "k" });
  assert.ok(calls[0].body.tools);
  assert.equal(calls[0].body.tool_choice, undefined);
  assert.equal(calls[0].body.max_tokens, undefined);
  await complete(userMsg, [toolDef], { baseURL: "http://stub/v1", apiKey: "k", toolChoice: "required", maxTokens: 5 });
  assert.equal(calls[1].body.tool_choice, "required");
  assert.equal(calls[1].body.max_tokens, 5);
});

test("thinking fields per provider format", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  const base = { baseURL: "http://stub/v1", apiKey: "k" };
  await complete(userMsg, [], { ...base, thinking: { format: "openai", effort: "high" } });
  assert.equal(calls[0].body.reasoning_effort, "high");
  await complete(userMsg, [], { ...base, thinking: { format: "qwen", budget: 1024 } });
  assert.equal(calls[1].body.enable_thinking, true);
  assert.equal(calls[1].body.thinking_budget, 1024);
  await complete(userMsg, [], { ...base, thinking: { format: "openrouter", effort: "low" }, dataRetention: "deny" });
  assert.deepEqual(calls[2].body.reasoning, { effort: "low" });
  assert.deepEqual(calls[2].body.provider, { data_collection: "deny" });
});

test("thinking is replayed in its original field; empty replies are dropped", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  const history: Message[] = [
    { role: "system", content: "sys" },
    { role: "assistant", content: "thinking out loud", model: "gpt-4o-mini", toolCalls: [{ id: "c1", name: "t", args: "{}" }], thinking: "hmm", thinkingField: "reasoning_content" },
    { role: "tool", toolCallId: "c1", content: "result", summary: "one-line" },
    { role: "assistant", content: null }, // empty → must be omitted
    { role: "user", content: "next" },
  ];
  await complete(history, [], { baseURL: "http://stub/v1", apiKey: "k", model: "gpt-4o-mini" });
  const sent = calls[0].body.messages as Array<Record<string, unknown>>;
  assert.equal(sent.length, 4); // empty assistant dropped
  assert.equal(sent[1].reasoning_content, "hmm");
  assert.equal(sent[2].summary, undefined); // internal field never leaks
  assert.equal(sent[2].tool_call_id, "c1");
});

test("usage: input, output, cached tokens are read", async () => {
  stubFetch(() => ok({ role: "assistant", content: "ok" }, { prompt_tokens: 10, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 3 } }));
  const reply = await complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k" });
  assert.deepEqual(reply.usage, { input: 10, output: 5, cached: 3 });
});

test("retry once on 5xx and network failure; never on 4xx", async () => {
  let calls = stubFetch((_c, attempt) => (attempt === 1 ? new Response("boom", { status: 503 }) : ok({ role: "assistant", content: "ok" })));
  const r1 = await complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k" });
  assert.equal(r1.content, "ok");
  assert.equal(calls.length, 2);

  calls = stubFetch((_c, attempt) => {
    if (attempt === 1) throw new TypeError("network down");
    return ok({ role: "assistant", content: "ok" });
  });
  await complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k" });
  assert.equal(calls.length, 2);

  calls = stubFetch(() => new Response("bad request", { status: 400 }));
  await assert.rejects(complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k" }), /400/);
  assert.equal(calls.length, 1);
});

test("aborted signal rejects without retry", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k", signal: ac.signal }),
    (e: Error) => e.name === "AbortError",
  );
  assert.equal(calls.length, 0);
});

test("textual tool calls are stripped; an answer of nothing else is an error", async () => {
  assert.equal(sanitizeAnswer("Here you go.\n```tool_call\n{\"name\":\"x\"}\n```"), "Here you go.");
  assert.throws(() => sanitizeAnswer("```tool_call\n{}\n```"), /only textual tool calls/);
  stubFetch(() => ok({ role: "assistant", content: "<tool_call>{\"name\":\"x\"}</tool_call>" }));
  await assert.rejects(complete(userMsg, [], { baseURL: "http://stub/v1", apiKey: "k" }), /only textual tool calls/);
});

test("createClient binds per-chat defaults; per-call opts still win", async () => {
  const calls = stubFetch(() => ok({ role: "assistant", content: "ok" }));
  const client = createClient({ baseURL: "http://stub/v1", apiKey: "k", model: "bound", maxTokens: 50 });
  await client.complete(userMsg);
  assert.equal(calls[0].body.model, "bound");
  assert.equal(calls[0].body.max_tokens, 50);
  await client.complete(userMsg, [], { model: "override" });
  assert.equal(calls[1].body.model, "override");
});

test("fromWire rebuilds caller-stored history (wire shape) and validates", () => {
  const stored = [
    { role: "system", content: "sys" },
    { role: "user", content: "go" },
    { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "t", arguments: '{"a":1}' } }], reasoning_content: "hmm" },
    { role: "tool", tool_call_id: "c1", content: "res" },
    { role: "assistant", content: "done" },
  ];
  const history = fromWire(stored);
  assert.equal(history.length, 5);
  const a = history[2];
  assert.equal(a.role === "assistant" && a.thinking, "hmm");
  assert.equal(a.role === "assistant" && a.toolCalls?.[0].args, '{"a":1}');
  // legacy assistant has no model provenance, so generic thinking is not replayed
  const wire = history.map(toWire).filter(Boolean);
  assert.equal((wire[2] as Record<string, unknown>).reasoning_content, undefined);
  assert.throws(() => fromWire([{ role: "wizard", content: "x" }]), /unknown role/);
  assert.throws(() => fromWire([{ role: "tool", content: "x" }]), /tool_call_id/);
});