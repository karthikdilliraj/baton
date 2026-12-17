import assert from "node:assert/strict";
import { afterEach, test } from "bun:test";
import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createAnthropicClient, fromComplete, fromWire, loadSession, ModelError, saveSession, toWire, turn,
  type AssistantMessage, type Event, type Message, type Tool,
} from "../src/index.js";

const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

const defaults = { model: "claude-test", apiKey: "test-key", retry: { maxRetries: 0 } };
const user: Message[] = [{ role: "user", content: "test" }];
const think = { type: "thinking", thinking: "signed reasoning", signature: "abc123" };
const redacted = { type: "redacted_thinking", data: "opaque" };
const probe: Tool = {
  def: { name: "probe", description: "Read a test record", parameters: { type: "object" } },
  async run(args, ctx) {
    assert.equal(args.id, 1);
    assert.equal(ctx?.callId, "toolu_probe");
    return { text: "denied", isError: true };
  },
};

function stub(handler: (body: any, init: RequestInit, call: number) => Response | Promise<Response>) {
  const requests: any[] = [];
  globalThis.fetch = (async (url, init) => {
    assert.equal(String(url), "https://api.anthropic.com/v1/messages");
    const body = JSON.parse(String(init?.body));
    requests.push(body);
    return handler(body, init!, requests.length);
  }) as typeof fetch;
  return requests;
}

function sse(...events: Array<Record<string, unknown>>) {
  const content = events.map((event) => `event: ${event.type}\r\ndata: ${JSON.stringify(event)}\r\n\r\n`).join("");
  const bytes = new TextEncoder().encode(content);
  return new Response(new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 19) controller.enqueue(bytes.subarray(i, i + 19));
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream" } });
}

const start = {
  type: "message_start",
  message: { content: [], stop_reason: null, usage: { input_tokens: 12, cache_read_input_tokens: 30, cache_creation_input_tokens: 6, output_tokens: 1 } },
};
const stop = { type: "message_stop" };
const startBlock = (index: number, content_block: Record<string, unknown>) => ({ type: "content_block_start", index, content_block });
const delta = (index: number, payload: Record<string, unknown>) => ({ type: "content_block_delta", index, delta: payload });
const blockStop = (index: number) => ({ type: "content_block_stop", index });
const messageDelta = (stop_reason: string) => ({ type: "message_delta", delta: { stop_reason }, usage: { output_tokens: 7 } });
const textReply = (text: string, reason = "end_turn") =>
  sse(start, startBlock(0, { type: "text", text: "" }), delta(0, { type: "text_delta", text }), blockStop(0), messageDelta(reason), stop);

async function collect(history: Message[], call: ReturnType<typeof createAnthropicClient>["stream"], tools: Tool[] = []) {
  const events: Event[] = [];
  for await (const event of turn(history, tools, { call, maxNudges: 0 })) events.push(event);
  return events;
}

test("native complete sends Anthropic headers, system, tools, thinking and cache control", async () => {
  let traced: Record<string, unknown> | undefined;
  const requests = stub((body, init) => {
    const headers = new Headers(init.headers);
    assert.equal(headers.get("x-api-key"), "test-key");
    assert.equal(headers.get("anthropic-version"), "2026-10-21");
    assert.equal(headers.get("anthropic-beta"), "one,two");
    assert.equal(headers.has("authorization"), false);
    assert.equal(Object.hasOwn(body, "apiKey"), false);
    return Response.json({
      content: [think, redacted, { type: "text", text: " result " }],
      stop_reason: "end_turn",
      usage: { input_tokens: 7, output_tokens: 2, cache_read_input_tokens: 11, cache_creation_input_tokens: 3 },
    });
  });
  const client = createAnthropicClient({
    ...defaults, cacheControl: { type: "ephemeral", ttl: "1h" }, beta: ["one", "two"],
    thinking: { type: "adaptive" }, toolChoice: "required", onRequest: (body) => { traced = body; },
  });
  const history: Message[] = [{ role: "system", content: "system" }, ...user];
  const result = await client.complete(history, [probe.def], { maxTokens: 2000 });
  assert.deepEqual(requests[0], {
    model: "claude-test", max_tokens: 2000,
    system: [{ type: "text", text: "system" }],
    messages: [{ role: "user", content: [{ type: "text", text: "test" }] }],
    tools: [{ name: "probe", description: probe.def.description, input_schema: probe.def.parameters }],
    tool_choice: { type: "any" }, thinking: { type: "adaptive" }, cache_control: { type: "ephemeral", ttl: "1h" },
  });
  assert.deepEqual(traced, requests[0]);
  assert.equal(result.content, " result ");
  assert.equal(result.stopReason, "stop");
  assert.equal(result.rawStopReason, "end_turn");
  assert.deepEqual(result.usage, { input: 21, output: 2, cached: 11, cacheWrite: 3 });
  assert.deepEqual(result.anthropicContent?.slice(0, 2), [think, redacted]);
  const loop = turn(history, [], { call: fromComplete(client.complete), maxNudges: 0 });
  for await (const _ of loop) {}
  assert.equal(requests.length, 2);
});

test("streaming tool loop replays signed blocks and grouped results in native Messages format", async () => {
  const second: Tool = {
    def: { ...probe.def, name: "other" },
    async run() { return "ok"; },
  };
  const requests = stub((body, _init, count) => !body.stream
    ? Response.json({ content: [{ type: "text", text: "resumed" }], stop_reason: "end_turn" })
    : count > 1 ? textReply("final 😀") : sse(
    start,
    { type: "ping" },
    startBlock(0, { type: "thinking", thinking: "", signature: "" }),
    delta(0, { type: "thinking_delta", thinking: think.thinking }),
    delta(0, { type: "signature_delta", signature: "abc" }),
    delta(0, { type: "signature_delta", signature: "123" }),
    blockStop(0),
    startBlock(1, redacted), blockStop(1),
    startBlock(2, { type: "text", text: "" }),
    delta(2, { type: "text_delta", text: "Checking." }), blockStop(2),
    startBlock(3, { type: "tool_use", id: "toolu_probe", name: "probe", input: {} }),
    delta(3, { type: "input_json_delta", partial_json: '{"id":' }),
    delta(3, { type: "input_json_delta", partial_json: "1}" }), blockStop(3),
    startBlock(4, { type: "tool_use", id: "toolu_other", name: "other", input: {} }), blockStop(4),
    messageDelta("tool_use"), stop,
  ));
  const client = createAnthropicClient(defaults);
  const history = [...user];
  const events = await collect(history, client.stream, [probe, second]);
  assert.deepEqual(events.filter((e) => e.kind === "delta").map((e) => e.text), ["Checking.", "final 😀"]);
  assert.equal(events.at(-1)?.kind, "done");
  assert.equal(requests.length, 2);
  assert.equal(requests[1].stream, true);
  assert.deepEqual(requests[1].messages.slice(1), [
    { role: "assistant", content: [
      think, redacted, { type: "text", text: "Checking." },
      { type: "tool_use", id: "toolu_probe", name: "probe", input: { id: 1 } },
      { type: "tool_use", id: "toolu_other", name: "other", input: {} },
    ] },
    { role: "user", content: [
      { type: "tool_result", tool_use_id: "toolu_probe", content: "denied", is_error: true },
      { type: "tool_result", tool_use_id: "toolu_other", content: "ok", is_error: false },
    ] },
  ]);
  const reply = history[1] as AssistantMessage;
  assert.deepEqual(reply.usage, { input: 48, output: 7, cached: 30, cacheWrite: 6 });
  assert.equal(reply.stopReason, "tool_calls");
  assert.equal(reply.toolCalls?.[0].args, '{"id":1}');
  const file = join(await mkdtemp(join(tmpdir(), "baton-anthropic-")), "session.json");
  await saveSession(file, history);
  const restored = await loadSession(file);
  assert.deepEqual(restored, history);
  assert.deepEqual((fromWire([reply])[0] as AssistantMessage).anthropicContent, reply.anthropicContent);
  assert.equal(toWire(reply)?.anthropicContent, undefined);
  await client.complete(restored!);
  assert.deepEqual(requests[2].messages.slice(1, 3), requests[1].messages.slice(1));
});

test("a max_tokens tool reply is refused and its malformed JSON is repaired for Anthropic replay", async () => {
  const requests = stub((_body, _init, count) => count > 1 ? textReply("fixed") : sse(
    start, startBlock(0, { type: "tool_use", id: "toolu_probe", name: "probe", input: {} }),
    delta(0, { type: "input_json_delta", partial_json: '{"id":' }), blockStop(0), messageDelta("max_tokens"), stop,
  ));
  let ran = false;
  const history = [...user];
  await collect(history, createAnthropicClient(defaults).stream, [{ ...probe, async run() { ran = true; return ""; } }]);
  assert.equal(ran, false);
  assert.equal((history[1] as AssistantMessage).toolCalls?.[0].args, '{"id":');
  assert.deepEqual(requests[1].messages[1].content[0].input, {});
  assert.equal(requests[1].messages[2].content[0].is_error, true);
});

test("Anthropic retries an overload before text and surfaces errors and early closes after text", async () => {
  const error = { type: "error", error: { type: "overloaded_error", message: "Anthropic is overloaded" } };
  const partial = [start, startBlock(0, { type: "text", text: "" }), delta(0, { type: "text_delta", text: "partial" })];
  const client = createAnthropicClient({ ...defaults, retry: { maxRetries: 1, baseDelayMs: 0 } });
  const recovered = stub((_body, _init, count) => count === 1 ? sse(error) : textReply("recovered"));
  const history = [...user];
  await collect(history, client.stream);
  assert.equal(recovered.length, 2);
  assert.equal(history.at(-1)?.content, "recovered");

  const failed = stub(() => sse(...partial, error));
  const gen = client.stream(user);
  assert.deepEqual(await gen.next(), { done: false, value: "partial" });
  await assert.rejects(gen.next(), (err: unknown) =>
    err instanceof ModelError && err.retryable && err.message === "Anthropic is overloaded");
  assert.equal(failed.length, 1);
  const ended = stub(() => sse(...partial));
  const early = client.stream(user);
  await early.next();
  await assert.rejects(early.next(), /ended before message_stop/);
  assert.equal(ended.length, 1);
});

test("Anthropic HTTP failures and caller cancellation use the model error and abort contracts", async () => {
  const client = createAnthropicClient(defaults);
  stub(() => Response.json({ error: { message: 'Rejected "input"' } }, { status: 400 }));
  await assert.rejects(client.complete(user), (err: unknown) =>
    err instanceof ModelError && err.status === 400 && !err.retryable && err.message === 'Anthropic API 400: Rejected "input"');
  const abort = new AbortController();
  let canceled = false;
  stub(() => new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('data: {"type":"ping"}\n\n'));
      setTimeout(() => abort.abort(), 5);
    },
    cancel() { canceled = true; },
  })));
  await assert.rejects(client.stream(user, [], { signal: abort.signal }).next(), { name: "AbortError" });
  assert.equal(canceled, true);
});
