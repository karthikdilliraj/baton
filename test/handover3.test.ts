// Handover 3 regression tests: provenance, native replay, system placement,
// refusals, max tokens, strict tools, binding controls, auth, usage, multi-turn.
import assert from "node:assert/strict";
import { afterEach, test } from "bun:test";
import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  complete,
  createAnthropicClient,
  fromComplete,
  fromWire,
  loadSession,
  ModelError,
  saveSession,
  stream,
  toWire,
  turn,
  type AnthropicContentBlock,
  type AssistantMessage,
  type Event,
  type Message,
  type Tool,
  type ToolDef,
} from "../src/index.js";

const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

interface Captured {
  url: string;
  body: any;
  headers: Headers;
}

function stubAnthropic(handler: (body: any, call: number) => Response | Promise<Response>) {
  const calls: Captured[] = [];
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body));
    const headers = new Headers(init?.headers);
    calls.push({ url: String(url), body, headers });
    return handler(body, calls.length);
  }) as typeof fetch;
  return calls;
}

function stubOpenAI(handler: (body: any, call: number) => Response | Promise<Response>) {
  const calls: Captured[] = [];
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body));
    const headers = new Headers(init?.headers);
    calls.push({ url: String(url), body, headers });
    return handler(body, calls.length);
  }) as typeof fetch;
  return calls;
}

const user = (content = "hi"): Message => ({ role: "user", content });
const sse = (...events: Array<Record<string, unknown>>) => {
  const content = events.map((event) => `event: ${event.type}\r\ndata: ${JSON.stringify(event)}\r\n\r\n`).join("");
  return new Response(content, { headers: { "content-type": "text/event-stream" } });
};
const start = (usage: Record<string, unknown> = {}) => ({
  type: "message_start",
  message: { content: [], stop_reason: null, usage },
});
const stop = { type: "message_stop" };
const startBlock = (index: number, content_block: Record<string, unknown>) => ({ type: "content_block_start", index, content_block });
const delta = (index: number, payload: Record<string, unknown>) => ({ type: "content_block_delta", index, delta: payload });
const blockStop = (index: number) => ({ type: "content_block_stop", index });
const messageDelta = (stop_reason: string, usage: Record<string, unknown> = { output_tokens: 7 }) => ({
  type: "message_delta", delta: { stop_reason }, usage,
});
const textReply = (text: string, reason = "end_turn") =>
  sse(start(), startBlock(0, { type: "text", text: "" }), delta(0, { type: "text_delta", text }), blockStop(0), messageDelta(reason), stop);
const jsonReply = (content: AnthropicContentBlock[], stop_reason = "end_turn", usage?: Record<string, unknown>) =>
  Response.json({ content, stop_reason, ...(usage ? { usage } : {}) });
const openaiSse = (chunks: unknown[]) =>
  new Response(chunks.map((chunk) => `data: ${typeof chunk === "string" ? chunk : JSON.stringify(chunk)}\n\n`).join(""), {
    headers: { "content-type": "text/event-stream" },
  });

async function collectStream(gen: AsyncGenerator<string, AssistantMessage>) {
  let text = "";
  for (;;) {
    const next = await gen.next();
    if (next.done) return { text, message: next.value };
    text += next.value;
  }
}

async function collectEvents(gen: AsyncGenerator<Event>) {
  const events: Event[] = [];
  for await (const event of gen) events.push(event);
  return events;
}

const defaults = { model: "claude-test", apiKey: "test-key", retry: { maxRetries: 0 } };
const probeDef: ToolDef = { name: "probe", description: "Probe", parameters: { type: "object", properties: {} } };

// ---------- 1. reasoning provenance ----------

test("OpenAI provenance gates generic thinking replay and populates request model in complete/stream", async () => {
  const history: Message[] = [
    user("q"),
    { role: "assistant", content: "a", model: "model-a", thinking: "secret-a", thinkingField: "reasoning_content" },
    user("next"),
  ];
  const body = { choices: [{ message: { role: "assistant", content: "ok", reasoning_content: "reasoned" }, finish_reason: "stop" }] };
  const calls = stubOpenAI(() => Response.json(body));
  const opts = { baseURL: "http://stub/v1", apiKey: "k", retry: { maxRetries: 0 } };

  const same = await complete(history, [], { ...opts, model: "model-a" });
  const sentSame = calls[0].body.messages;
  assert.equal(sentSame[1].reasoning_content, "secret-a");
  assert.equal(sentSame[1].model, undefined);
  assert.equal(sentSame[1].anthropicContent, undefined);
  assert.equal(same.model, "model-a");
  assert.equal(same.thinking, "reasoned");
  assert.equal(same.thinkingField, "reasoning_content");
  assert.equal(toWire(same, "model-a")?.reasoning_content, "reasoned");
  assert.equal(toWire(same, "model-b")?.reasoning_content, undefined);

  await complete(history, [], { ...opts, model: "model-b" });
  assert.equal(calls[1].body.messages[1].reasoning_content, undefined);
  assert.equal(calls[1].body.messages[1].reasoning, undefined);

  const legacy: Message = { role: "assistant", content: "a", thinking: "legacy", thinkingField: "reasoning" };
  assert.equal(toWire(legacy, "model-a")?.reasoning, undefined);
  assert.equal(toWire(history[1], "model-a")?.reasoning_content, "secret-a");
  assert.equal(toWire(history[1])?.reasoning_content, undefined);
  assert.equal(toWire(history[1], "model-a")?.model, undefined);
  assert.equal(toWire(history[1], "model-a")?.thinkingField, undefined);

  stubOpenAI(() => openaiSse([
    { choices: [{ delta: { reasoning_content: "stream-think" }, finish_reason: null }] },
    { choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] },
    "[DONE]",
  ]));
  const streamed = await collectStream(stream(history, [], { ...opts, model: "model-a" }));
  assert.equal(streamed.message.model, "model-a");
  assert.equal(streamed.message.thinking, "stream-think");
  assert.equal(streamed.message.thinkingField, "reasoning_content");

  stubOpenAI((request) => {
    assert.equal(request.messages[1].reasoning_content, undefined);
    return openaiSse([
      { choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] },
      "[DONE]",
    ]);
  });
  const other = await collectStream(stream(history, [], { ...opts, model: "model-b" }));
  assert.equal(other.message.model, "model-b");
});

test("OpenAI history and provenance use the model override in the actual request", async () => {
  const history: Message[] = [
    user("q"),
    { role: "assistant", content: "a", model: "model-a", thinking: "reasoned" },
    user("next"),
  ];
  const calls = stubOpenAI(() => Response.json({ choices: [{ message: { content: "ok" }, finish_reason: "stop" }] }));
  const reply = await complete(history, [], {
    baseURL: "http://stub/v1", apiKey: "k", model: "model-a", extraBody: { model: "model-b" },
    onRequest: (body) => { body.model = "trace-copy"; },
  });
  assert.equal(calls[0].body.model, "model-b");
  assert.equal(calls[0].body.messages[1].reasoning_content, undefined);
  assert.equal(reply.model, "model-b");
});

test("Anthropic provenance stays native and generic thinking never leaks to OpenAI wire", async () => {
  const thinkBlock = { type: "thinking", thinking: "native reasoning", signature: "sig-1" };
  const calls = stubAnthropic(() => jsonReply([thinkBlock, { type: "text", text: "hello" }]));
  const client = createAnthropicClient(defaults);
  const completed = await client.complete([user()]);
  assert.equal(completed.model, "claude-test");
  assert.equal(completed.thinking, undefined);
  assert.equal(completed.thinkingField, undefined);
  assert.deepEqual(completed.anthropicContent, [thinkBlock, { type: "text", text: "hello" }]);
  const openai = toWire(completed, "claude-test") as Record<string, unknown>;
  assert.equal(openai.anthropicContent, undefined);
  assert.equal(openai.reasoning_content, undefined);
  assert.equal(openai.model, undefined);

  stubAnthropic(() => sse(
    start(),
    startBlock(0, { type: "thinking", thinking: "", signature: "" }),
    delta(0, { type: "thinking_delta", thinking: "stream reasoning" }),
    delta(0, { type: "signature_delta", signature: "sig-s" }),
    blockStop(0),
    startBlock(1, { type: "text", text: "" }),
    delta(1, { type: "text_delta", text: "streamed" }),
    blockStop(1),
    messageDelta("end_turn"),
    stop,
  ));
  const streamed = await collectStream(client.stream([user()]));
  assert.equal(streamed.message.model, "claude-test");
  assert.equal(streamed.message.thinking, undefined);
  assert.deepEqual(streamed.message.anthropicContent?.[0], {
    type: "thinking", thinking: "stream reasoning", signature: "sig-s",
  });

  const history: Message[] = [
    user(),
    {
      role: "assistant", content: "hi", model: "claude-test", thinking: "generic", thinkingField: "reasoning_content",
      anthropicContent: [{ type: "text", text: "hi" }],
    },
  ];
  const historyCalls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  await client.complete(history);
  assert.deepEqual(historyCalls[0].body.messages[1], {
    role: "assistant", content: [{ type: "text", text: "hi" }],
  });

  const crossModel: Message[] = [
    user(),
    {
      role: "assistant", content: "native", model: "claude-old",
      anthropicContent: [{ type: "thinking", thinking: "old", signature: "sig-old" }, { type: "text", text: "native" }],
    },
    user("next"),
  ];
  const crossCalls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  await client.complete(crossModel);
  assert.deepEqual(crossCalls[0].body.messages[1].content, [
    { type: "thinking", thinking: "old", signature: "sig-old" },
    { type: "text", text: "native" },
  ]);
});

test("session load/save and fromWire preserve assistant model provenance off the wire", async () => {
  const history: Message[] = [
    user(),
    {
      role: "assistant", content: "a", model: "m1", thinking: "t", thinkingField: "reasoning_content",
      stopReason: "stop", rawStopReason: "end_turn", anthropicContent: [{ type: "text", text: "a" }],
    },
  ];
  const file = join(await mkdtemp(join(tmpdir(), "baton-h3-session-")), "session.json");
  await saveSession(file, history);
  assert.deepEqual(await loadSession(file), history);

  await writeFile(file, JSON.stringify({
    version: 1,
    messages: [{ role: "assistant", content: "a", model: 123 }],
  }));
  await assert.rejects(loadSession(file), /corrupt/);

  const rebuilt = fromWire([{
    role: "assistant", content: "a", model: "m1", thinking: "t", thinkingField: "reasoning_content",
    reasoning_content: undefined, anthropicContent: [{ type: "text", text: "a" }],
  }]);
  const assistant = rebuilt[0] as AssistantMessage;
  assert.equal(assistant.model, "m1");
  assert.equal(assistant.thinking, "t");
  assert.equal(assistant.thinkingField, "reasoning_content");
  assert.deepEqual(assistant.anthropicContent, [{ type: "text", text: "a" }]);
  const wire = toWire(assistant, "m1") as Record<string, unknown>;
  assert.equal(wire.model, undefined);
  assert.equal(wire.anthropicContent, undefined);
  assert.equal(wire.reasoning_content, "t");
  assert.equal(toWire(assistant, "m2")?.reasoning_content, undefined);
});

// ---------- 2. exact native blocks and fallback boundaries ----------

test("native exact replay preserves unknown blocks and semantic tool input; changes rebuild", async () => {
  const unknown = { type: "future_native_block", payload: { nested: [1, 2] } };
  const signed = { type: "thinking", thinking: "signed", signature: "sig-1" };
  const native: AnthropicContentBlock[] = [
    signed,
    unknown,
    { type: "text", text: "checking" },
    { type: "tool_use", id: "toolu_1", name: "probe", input: { b: 2, a: 1 } },
  ];
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "done" }]));
  const client = createAnthropicClient(defaults);
  const exactHistory: Message[] = [
    user("go"),
    {
      role: "assistant", content: "checking", model: "claude-test",
      toolCalls: [{ id: "toolu_1", name: "probe", args: '{"a": 1, "b": 2}' }], anthropicContent: native,
    },
    { role: "tool", toolCallId: "toolu_1", content: "ok" },
    user("again"),
  ];
  await client.complete(exactHistory);
  assert.deepEqual(calls[0].body.messages[1].content, native);

  const changedText: Message[] = [
    user("go"),
    {
      role: "assistant", content: "edited text", model: "claude-test",
      toolCalls: [{ id: "toolu_1", name: "probe", args: '{"a": 9, "b": 2}' }], anthropicContent: native,
    },
    { role: "tool", toolCallId: "toolu_1", content: "ok" },
    user("again"),
  ];
  await client.complete(changedText);
  assert.deepEqual(calls[1].body.messages[1].content, [
    signed,
    { type: "text", text: "edited text" },
    { type: "tool_use", id: "toolu_1", name: "probe", input: { a: 9, b: 2 } },
  ]);

  const normalized: Message[] = [
    user("go"),
    {
      role: "assistant", content: null, model: "claude-test",
      toolCalls: [
        { id: "dup", name: "probe", args: '{"n":1}' },
        { id: "dup_2", name: "probe", args: '{"n":2}' },
      ],
      anthropicContent: [
        { type: "tool_use", id: "dup", name: "probe", input: { n: 1 } },
        { type: "tool_use", id: "dup", name: "probe", input: { n: 2 } },
      ],
    },
    { role: "tool", toolCallId: "dup", content: "one" },
    { role: "tool", toolCallId: "dup_2", content: "two" },
    user("again"),
  ];
  await client.complete(normalized);
  assert.deepEqual(calls[2].body.messages[1].content, [
    { type: "tool_use", id: "dup", name: "probe", input: { n: 1 } },
    { type: "tool_use", id: "dup_2", name: "probe", input: { n: 2 } },
  ]);

  const stripped: Message[] = [
    user("go"),
    {
      role: "assistant", content: "final", model: "claude-test",
      anthropicContent: [
        signed,
        { type: "text", text: "final" },
        { type: "tool_use", id: "toolu_stripped", name: "probe", input: {} },
      ],
    },
    user("next"),
  ];
  await client.complete(stripped);
  assert.deepEqual(calls[3].body.messages[1].content, [
    signed,
    { type: "text", text: "final" },
  ]);
});

test("native fallback filters abandoned pre-marker blocks and stale calls, keeping markers and text", async () => {
  const fallback1 = {
    type: "fallback", from: { model: "primary" }, to: { model: "middle" },
    trigger: { type: "refusal", category: "cyber" },
  };
  const fallback2 = {
    type: "fallback", from: { model: "middle" }, to: { model: "fallback" },
    trigger: { type: "refusal", category: null },
  };
  const preThinking = { type: "thinking", thinking: "pre", signature: "pre-sig" };
  const betweenThinking = { type: "thinking", thinking: "between", signature: "mid-sig" };
  const preRedacted = { type: "redacted_thinking", data: "pre-redacted" };
  const preConnector = { type: "connector_text", text: "pre connector" };
  const preText = { type: "text", text: "pre text " };
  const serverKeep = { type: "server_tool_use", id: "srv_keep", name: "web_search", input: { q: "x" } };
  const serverResult = { type: "web_search_tool_result", tool_use_id: "srv_keep", content: [] };
  const serverDrop = { type: "server_tool_use", id: "srv_drop", name: "web_search", input: { q: "y" } };
  const staleCall = { type: "tool_use", id: "toolu_stale", name: "probe", input: { id: 99 } };
  const postThinking = { type: "thinking", thinking: "post", signature: "post-sig" };
  const postRedacted = { type: "redacted_thinking", data: "post-redacted" };
  const postConnector = { type: "connector_text", text: "post connector" };
  const postText = { type: "text", text: "post text" };
  const unknownPost = { type: "future_native_block", data: "keep me" };
  const liveCall = { type: "tool_use", id: "toolu_live", name: "probe", input: { id: 1 } };
  const raw: AnthropicContentBlock[] = [
    preThinking, fallback1, preText, betweenThinking, preRedacted, preConnector,
    serverKeep, serverResult, serverDrop, staleCall, fallback2,
    postThinking, postRedacted, postConnector, postText, unknownPost, liveCall,
  ];
  const ran: string[] = [];
  const probe: Tool = {
    def: probeDef,
    async run(args) {
      ran.push(`probe:${args.id}`);
      return `ok:${args.id}`;
    },
  };
  const calls = stubAnthropic((_body, call) => call === 1
    ? jsonReply(raw, "tool_use", { input_tokens: 5, output_tokens: 2 })
    : jsonReply([{ type: "text", text: "done" }]));
  const history: Message[] = [{ role: "system", content: "Lead" }, user("go")];
  const events = await collectEvents(turn(history, [probe], {
    call: fromComplete(createAnthropicClient(defaults).complete),
    maxNudges: 0,
    prepareMessages: (messages) => messages.slice(),
  }));
  assert.deepEqual(ran, ["probe:1"]);
  const results = events.filter((event): event is Extract<Event, { kind: "result" }> => event.kind === "result");
  assert.deepEqual(results.map((event) => [event.callId, event.isError]), [["toolu_live", false]]);
  assert.equal(events.filter((event) => event.kind === "call").length, 1);
  assert.equal(events.at(-1)?.kind, "done");
  assert.equal(events.at(-1)?.kind === "done" ? events.at(-1)?.text : "", "done");

  const assistant = history[2] as AssistantMessage;
  assert.equal(assistant.content, "pre text post text");
  assert.deepEqual(assistant.toolCalls, [{ id: "toolu_live", name: "probe", args: '{"id":1}' }]);
  assert.equal(assistant.stopReason, "tool_calls");
  assert.equal(assistant.rawStopReason, "tool_use");
  assert.equal(assistant.model, "claude-test");
  assert.deepEqual(assistant.anthropicContent, raw);

  assert.deepEqual(calls[1].body.messages[1].content, [
    fallback1,
    preText,
    serverKeep,
    serverResult,
    fallback2,
    postThinking,
    postRedacted,
    postConnector,
    postText,
    unknownPost,
    liveCall,
  ]);
  assert.deepEqual(calls[1].body.messages[2].content, [
    { type: "tool_result", tool_use_id: "toolu_live", content: "ok:1", is_error: false },
  ]);
});

// ---------- 3. system placement ----------

test("Anthropic keeps leading system top-level and later notices in-place after users/tool batches", async () => {
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const client = createAnthropicClient(defaults);

  await client.complete([
    { role: "system", content: "Lead" },
    { role: "system", content: "Extra" },
    user("u1"),
    { role: "assistant", content: "a1" },
    user("u2"),
    { role: "system", content: "Notice after user" },
  ]);
  assert.deepEqual(calls[0].body.system, [{ type: "text", text: "Lead" }, { type: "text", text: "Extra" }]);
  assert.deepEqual(calls[0].body.messages, [
    { role: "user", content: [{ type: "text", text: "u1" }] },
    { role: "assistant", content: [{ type: "text", text: "a1" }] },
    { role: "user", content: [{ type: "text", text: "u2" }] },
    { role: "system", content: [{ type: "text", text: "Notice after user" }] },
  ]);

  await client.complete([
    { role: "system", content: "Lead" },
    user("go"),
    {
      role: "assistant", content: null, model: "claude-test",
      toolCalls: [
        { id: "t1", name: "probe", args: "{}" },
        { id: "t2", name: "probe", args: "{}" },
      ],
    },
    { role: "tool", toolCallId: "t1", content: "one", isError: false },
    { role: "tool", toolCallId: "t2", content: "two", isError: false },
    { role: "system", content: "Notice after tool batch" },
    { role: "assistant", content: "done" },
  ]);
  assert.deepEqual(calls[1].body.system, [{ type: "text", text: "Lead" }]);
  assert.deepEqual(calls[1].body.messages.map((message: { role: string }) => message.role), [
    "user", "assistant", "user", "system", "assistant",
  ]);
  assert.deepEqual(calls[1].body.messages[2].content, [
    { type: "tool_result", tool_use_id: "t1", content: "one", is_error: false },
    { type: "tool_result", tool_use_id: "t2", content: "two", is_error: false },
  ]);
  assert.deepEqual(calls[1].body.messages[3], {
    role: "system", content: [{ type: "text", text: "Notice after tool batch" }],
  });

  await client.complete([
    { role: "system", content: "Lead" },
    user("go"),
    {
      role: "assistant", content: null, model: "claude-test",
      anthropicContent: [{ type: "web_search_tool_result", tool_use_id: "srv", content: [] }],
    },
    { role: "system", content: "Notice after paused result" },
  ]);
  assert.deepEqual(calls[2].body.messages.map((message: { role: string }) => message.role), [
    "user", "assistant", "system",
  ]);

  const before = calls.length;
  await assert.rejects(
    client.complete([
      { role: "system", content: "Lead" },
      user("u1"),
      { role: "assistant", content: "a1" },
      { role: "system", content: "Misplaced" },
      user("u2"),
    ]),
    (err: unknown) => err instanceof ModelError && !err.retryable && /mid-conversation system/.test(err.message),
  );
  assert.equal(calls.length, before);
});

// ---------- 4. refusal in loop ----------

test("Anthropic refusal carrying a tool call never runs it and continues with flagged paired errors", async () => {
  const refusalContent: AnthropicContentBlock[] = [
    { type: "thinking", thinking: "interrupted thinking", signature: "" },
    { type: "text", text: "I cannot help with that." },
    { type: "tool_use", id: "toolu_refused", name: "probe", input: { id: 7 } },
  ];
  const calls = stubAnthropic((_body, call) => call === 1
    ? Response.json({
      content: refusalContent,
      stop_reason: "refusal",
      stop_details: { type: "refusal", category: "cyber" },
      usage: { input_tokens: 10, output_tokens: 2 },
    })
    : jsonReply([{ type: "text", text: "safe final" }]));
  let runs = 0;
  const probe: Tool = {
    def: probeDef,
    async run() { runs++; return "SHOULD NOT RUN"; },
  };
  const history: Message[] = [user("dangerous request")];
  const events = await collectEvents(turn(history, [probe], {
    call: fromComplete(createAnthropicClient(defaults).complete),
    maxNudges: 0,
    prepareMessages: (messages) => messages.slice(),
  }));
  assert.equal(runs, 0);
  const callEvents = events.filter((event): event is Extract<Event, { kind: "call" }> => event.kind === "call");
  const resultEvents = events.filter((event): event is Extract<Event, { kind: "result" }> => event.kind === "result");
  assert.deepEqual(callEvents.map((event) => [event.callId, event.name]), [["toolu_refused", "probe"]]);
  assert.equal(resultEvents.length, 1);
  assert.equal(resultEvents[0].callId, "toolu_refused");
  assert.equal(resultEvents[0].isError, true);
  assert.match(resultEvents[0].output, /provider safety filter/);
  assert.match(resultEvents[0].output, /not executed/);
  assert.match(resultEvents[0].output, /toolu_refused/);
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.equal(done.text, "safe final");
  assert.equal(calls.length, 2);

  assert.deepEqual(history.map((message) => message.role), ["user", "assistant", "tool", "assistant"]);
  const refused = history[1] as AssistantMessage;
  assert.equal(refused.stopReason, "content_filter");
  assert.equal(refused.rawStopReason, "refusal");
  assert.equal(refused.model, "claude-test");
  assert.deepEqual(refused.anthropicContent, refusalContent);
  assert.deepEqual(calls[1].body.messages[1].content, refusalContent.slice(1));
  const toolMsg = history[2];
  assert.ok(toolMsg.role === "tool");
  assert.equal(toolMsg.toolCallId, "toolu_refused");
  assert.equal(toolMsg.toolName, "probe");
  assert.equal(toolMsg.isError, true);
  assert.equal(toolMsg.content, resultEvents[0].output);
  assert.deepEqual(calls[1].body.messages.at(-1).content, [
    { type: "tool_result", tool_use_id: "toolu_refused", content: toolMsg.content, is_error: true },
  ]);
});

test("shared loop refuses content_filter tool calls generically and keeps length wording", async () => {
  let runs = 0;
  const tool: Tool = { def: probeDef, async run() { runs++; return "no"; } };
  const reply: AssistantMessage = {
    role: "assistant", content: null, stopReason: "content_filter", rawStopReason: "content_filter",
    toolCalls: [{ id: "c1", name: "probe", args: "{}" }],
  };
  const final: AssistantMessage = { role: "assistant", content: "safe" };
  let step = 0;
  const call = async function* () {
    step++;
    return step === 1 ? reply : final;
  };
  const history: Message[] = [user("go")];
  const events = await collectEvents(turn(history, [tool], { call, maxNudges: 0 }));
  assert.equal(runs, 0);
  const result = events.find((event): event is Extract<Event, { kind: "result" }> => event.kind === "result");
  assert.equal(result?.isError, true);
  assert.match(result?.output ?? "", /provider safety filter/);
  const toolMsg = history[2];
  assert.ok(toolMsg.role === "tool");
  assert.equal(toolMsg.isError, true);
  assert.equal(toolMsg.toolName, "probe");

  let lengthStep = 0;
  const lengthCall = async function* () {
    lengthStep++;
    return lengthStep === 1
      ? {
        role: "assistant" as const, content: null, stopReason: "length" as const, rawStopReason: "length",
        toolCalls: [{ id: "c2", name: "probe", args: "{}" }],
      }
      : final;
  };
  const lengthEvents = await collectEvents(turn([user("go")], [tool], { call: lengthCall, maxNudges: 0 }));
  const lengthResult = lengthEvents.find((event): event is Extract<Event, { kind: "result" }> => event.kind === "result");
  assert.equal(
    lengthResult?.output,
    'Error: the model reply was truncated (finish_reason=length), so tool call "probe" was not executed. Please resend the complete tool call.',
  );
});

// ---------- 5. Anthropic max_tokens defaults ----------

test("Anthropic max_tokens defaults to 64k streaming and 16k complete, respecting explicit and legacy caps", async () => {
  const calls = stubAnthropic((body) => body.stream
    ? textReply("ok")
    : jsonReply([{ type: "text", text: "ok" }]));
  const client = createAnthropicClient({ apiKey: "k", model: "claude-opus-5-5", retry: { maxRetries: 0 } });
  await client.complete([user()]);
  assert.equal(calls[0].body.max_tokens, 16_000);
  assert.equal(calls[0].body.stream, undefined);
  await collectStream(client.stream([user()]));
  assert.equal(calls[1].body.max_tokens, 64_000);
  assert.equal(calls[1].body.stream, true);
  await client.complete([user()], [], { maxTokens: 1234 });
  assert.equal(calls[2].body.max_tokens, 1234);
  await collectStream(client.stream([user()], [], { maxTokens: 4321 }));
  assert.equal(calls[3].body.max_tokens, 4321);

  const legacy = createAnthropicClient({ apiKey: "k", model: "claude-opus-4-1-20250805", retry: { maxRetries: 0 } });
  await collectStream(legacy.stream([user()]));
  assert.equal(calls[4].body.max_tokens, 32_000);
  await legacy.complete([user()]);
  assert.equal(calls[5].body.max_tokens, 16_000);
  await legacy.complete([user()], [], { maxTokens: 2000 });
  assert.equal(calls[6].body.max_tokens, 2000);

  const old35 = createAnthropicClient({ apiKey: "k", model: "claude-3-5-sonnet-20241022", retry: { maxRetries: 0 } });
  await collectStream(old35.stream([user()]));
  assert.equal(calls[7].body.max_tokens, 8_192);
  await old35.complete([user()]);
  assert.equal(calls[8].body.max_tokens, 8_192);

  const old4 = createAnthropicClient({ apiKey: "k", model: "claude-opus-4-20250514", retry: { maxRetries: 0 } });
  await collectStream(old4.stream([user()]));
  assert.equal(calls[9].body.max_tokens, 32_000);
});

// ---------- 6. forced tool choice and strict tools ----------

test("forced tool choice stays any on supported models and errors early on rejecting models", async () => {
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const supported = createAnthropicClient({ apiKey: "k", model: "claude-sonnet-4-5", retry: { maxRetries: 0 } });
  await supported.complete([user()], [probeDef], { toolChoice: "required" });
  assert.deepEqual(calls[0].body.tool_choice, { type: "any" });
  assert.deepEqual(calls[0].body.tools, [{
    name: "probe", description: "Probe", input_schema: probeDef.parameters,
  }]);

  for (const model of ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-mythos-5-1"]) {
    let fetched = 0;
    globalThis.fetch = (async () => { fetched++; return jsonReply([{ type: "text", text: "ok" }]); }) as typeof fetch;
    const client = createAnthropicClient({ apiKey: "k", model });
    await assert.rejects(
      client.complete([user()], [probeDef], { toolChoice: "required" }),
      (err: unknown) => err instanceof ModelError && !err.retryable &&
        /forced tool choice/.test(err.message) && /auto/.test(err.message),
    );
    assert.equal(fetched, 0, model);
  }

  stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const rejecting = createAnthropicClient({ apiKey: "k", model: "claude-opus-5-5", retry: { maxRetries: 0 } });
  await rejecting.complete([user()], [probeDef], { toolChoice: "auto" });
  await rejecting.complete([user()], [probeDef], { toolChoice: "none" });
});

test("ToolDef strict serializes top-level for Anthropic and leaves unset wire shapes unchanged", async () => {
  const strictDef: ToolDef = {
    name: "probe",
    description: "Probe",
    parameters: { type: "object", properties: { id: { type: "integer" } }, additionalProperties: false },
    strict: true,
  };
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const client = createAnthropicClient(defaults);
  await client.complete([user()], [strictDef]);
  assert.deepEqual(calls[0].body.tools, [{
    name: "probe",
    description: "Probe",
    input_schema: strictDef.parameters,
    strict: true,
  }]);
  assert.equal("strict" in calls[0].body.tools[0].input_schema, false);
  await client.complete([user()], [probeDef]);
  assert.equal(Object.hasOwn(calls[1].body.tools[0], "strict"), false);
  await client.complete([user()], [{ ...probeDef, strict: false }]);
  assert.equal(calls[2].body.tools[0].strict, false);

  const openai = stubOpenAI(() => Response.json({ choices: [{ message: { role: "assistant", content: "ok" }, finish_reason: "stop" }] }));
  const base = { baseURL: "http://stub/v1", apiKey: "k", model: "m" };
  await complete([user()], [probeDef], base);
  assert.deepEqual(openai[0].body.tools, [{
    type: "function",
    function: { name: "probe", description: "Probe", parameters: probeDef.parameters },
  }]);
  assert.equal(Object.hasOwn(openai[0].body.tools[0].function, "strict"), false);
  await complete([user()], [strictDef], base);
  assert.equal(openai[1].body.tools[0].function.strict, true);
});

// ---------- 7. adaptive thinking block_binding and append-only prefixes ----------

test("adaptive thinking block_binding passes through untouched with its beta header", async () => {
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const dropBinding = { type: "adaptive" as const, block_binding: { prefix_mismatch_behavior: "drop_block" as const } };
  const client = createAnthropicClient({
    ...defaults,
    thinking: dropBinding,
    beta: ["thinking-binding-controls-2026-08-01"],
  });
  await client.complete([user()]);
  assert.deepEqual(calls[0].body.thinking, dropBinding);
  assert.equal(calls[0].headers.get("anthropic-beta"), "thinking-binding-controls-2026-08-01");

  const errorBinding = { type: "adaptive" as const, block_binding: { prefix_mismatch_behavior: "error" as const } };
  await client.complete([user()], [], { thinking: errorBinding });
  assert.deepEqual(calls[1].body.thinking, errorBinding);

  const plain = createAnthropicClient(defaults);
  await plain.complete([user()], [], { thinking: { type: "adaptive" } });
  assert.deepEqual(calls[2].body.thinking, { type: "adaptive" });
  assert.equal(calls[2].headers.get("anthropic-beta"), null);
});

test("multi-turn turn() with append-only prepareMessages keeps system, tools, and message prefixes identical", async () => {
  const echo: Tool = {
    def: { name: "echo", description: "Echo", parameters: { type: "object", properties: { text: { type: "string" } } } },
    async run() { return "L".repeat(700); },
  };
  const responses: AnthropicContentBlock[][] = [
    [
      { type: "thinking", thinking: "t1", signature: "sig-t1" },
      { type: "tool_use", id: "toolu_echo", name: "echo", input: { text: "long" } },
    ],
    [
      { type: "thinking", thinking: "t1b", signature: "sig-t1b" },
      { type: "text", text: "first done" },
    ],
    [
      { type: "thinking", thinking: "t2", signature: "sig-t2" },
      { type: "text", text: "second done" },
    ],
  ];
  const stops = ["tool_use", "end_turn", "end_turn"];
  const calls = stubAnthropic((_body, call) => jsonReply(responses[call - 1], stops[call - 1]));
  const client = createAnthropicClient({ ...defaults, model: "claude-sonnet-5-5" });
  const history: Message[] = [{ role: "system", content: "Fixed system" }, user("turn one")];
  const prepareMessages = (messages: readonly Message[]) => messages.slice();
  const events1 = await collectEvents(turn(history, [echo], {
    call: fromComplete(client.complete), maxNudges: 0, prepareMessages,
  }));
  const done1 = events1.at(-1);
  assert.ok(done1?.kind === "done");
  assert.equal(done1.text, "first done");
  history.push(user("turn two"));
  const events2 = await collectEvents(turn(history, [echo], {
    call: fromComplete(client.complete), maxNudges: 0, prepareMessages,
  }));
  const done2 = events2.at(-1);
  assert.ok(done2?.kind === "done");
  assert.equal(done2.text, "second done");
  assert.equal(calls.length, 3);

  for (const index of [1, 2]) {
    assert.deepEqual(calls[index].body.system, calls[0].body.system);
    assert.deepEqual(calls[index].body.tools, calls[0].body.tools);
  }
  assert.deepEqual(calls[1].body.messages.slice(0, calls[0].body.messages.length), calls[0].body.messages);
  assert.deepEqual(calls[2].body.messages.slice(0, calls[1].body.messages.length), calls[1].body.messages);
  assert.ok(calls[2].body.messages.length > calls[1].body.messages.length);
  const oldToolResult = calls[2].body.messages[2].content[0];
  assert.equal(oldToolResult.type, "tool_result");
  assert.equal(oldToolResult.content.length, 700);
  assert.deepEqual(calls[2].body.messages[1].content[0], responses[0][0]);
  assert.deepEqual(calls[2].body.messages[1].content[1], responses[0][1]);
  assert.deepEqual(calls[2].body.tools, calls[0].body.tools);
});

test("tool-budget synthesis is a tools-prefix transition distinct from append-only history", async () => {
  const echo: Tool = {
    def: { name: "echo", description: "Echo", parameters: { type: "object", properties: { text: { type: "string" } } } },
    async run() { return "ok"; },
  };
  const calls = stubAnthropic((body, call) => call === 1
    ? jsonReply([{ type: "tool_use", id: "toolu_1", name: "echo", input: { text: "one" } }], "tool_use")
    : jsonReply([{ type: "text", text: body.tools ? "unexpected" : "synthesized" }]));
  const client = createAnthropicClient(defaults);
  const history: Message[] = [{ role: "system", content: "Fixed" }, user("go")];
  const events = await collectEvents(turn(history, [echo], {
    call: fromComplete(client.complete),
    maxNudges: 0,
    maxToolCalls: 1,
    prepareMessages: (messages) => messages.slice(),
  }));
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.equal(done.text, "synthesized");
  assert.deepEqual(done.exhaustedBudget, { kind: "tool_calls", limit: 1 });
  assert.equal(calls.length, 2);
  assert.ok(calls[0].body.tools?.length === 1);
  assert.equal(calls[1].body.tools, undefined);
  assert.deepEqual(calls[1].body.messages.slice(0, calls[0].body.messages.length), calls[0].body.messages);
});

// ---------- 8. Anthropic auth precedence ----------

const ENV_KEYS = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_VERSION"] as const;

async function withAnthropicEnv<T>(values: Partial<Record<(typeof ENV_KEYS)[number], string>>, fn: () => Promise<T>): Promise<T> {
  const saved = new Map<string, string | undefined>();
  for (const key of ENV_KEYS) {
    saved.set(key, process.env[key]);
    delete process.env[key];
  }
  for (const [key, value] of Object.entries(values)) {
    if (value !== undefined) process.env[key] = value;
  }
  try {
    return await fn();
  } finally {
    for (const key of ENV_KEYS) {
      const value = saved.get(key);
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

test("Anthropic credential precedence uses Bearer auth token fallback and never leaks headers to onRequest", async () => {
  await withAnthropicEnv({}, async () => {
    const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
    const traced: Record<string, unknown>[] = [];
    const client = createAnthropicClient({ model: "claude-test", retry: { maxRetries: 0 }, onRequest: (body) => traced.push(body) });
    await client.complete([user()]);
    assert.equal(calls[0].headers.get("x-api-key"), null);
    assert.equal(calls[0].headers.get("authorization"), null);
    assert.equal(Object.hasOwn(traced[0], "apiKey"), false);
    assert.equal(Object.hasOwn(traced[0], "authorization"), false);
  });

  await withAnthropicEnv({ ANTHROPIC_API_KEY: "env-key", ANTHROPIC_AUTH_TOKEN: "env-token" }, async () => {
    const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
    const traced: Record<string, unknown>[] = [];
    const client = createAnthropicClient({ model: "claude-test", retry: { maxRetries: 0 }, onRequest: (body) => traced.push(body) });
    await client.complete([user()]);
    assert.equal(calls[0].headers.get("x-api-key"), "env-key");
    assert.equal(calls[0].headers.get("authorization"), null);
    assert.equal(JSON.stringify(traced[0]).includes("env-key"), false);
    assert.equal(JSON.stringify(traced[0]).includes("env-token"), false);

    await client.complete([user()], [], { apiKey: "explicit-key" });
    assert.equal(calls[1].headers.get("x-api-key"), "explicit-key");
    assert.equal(calls[1].headers.get("authorization"), null);
    assert.equal(JSON.stringify(traced[1]).includes("explicit-key"), false);

    const bound = createAnthropicClient({ model: "claude-test", apiKey: "bound-key", retry: { maxRetries: 0 } });
    await bound.complete([user()]);
    assert.equal(calls[2].headers.get("x-api-key"), "bound-key");
    assert.equal(calls[2].headers.get("authorization"), null);
    await bound.complete([user()], [], { apiKey: "call-key" });
    assert.equal(calls[3].headers.get("x-api-key"), "call-key");
    assert.equal(calls[3].headers.get("authorization"), null);
  });

  await withAnthropicEnv({ ANTHROPIC_AUTH_TOKEN: "env-token" }, async () => {
    const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
    const traced: Record<string, unknown>[] = [];
    const client = createAnthropicClient({ model: "claude-test", retry: { maxRetries: 0 }, onRequest: (body) => traced.push(body) });
    await client.complete([user()]);
    assert.equal(calls[0].headers.get("x-api-key"), null);
    assert.equal(calls[0].headers.get("authorization"), "Bearer env-token");
    assert.equal(JSON.stringify(traced[0]).includes("env-token"), false);
    assert.equal(Object.hasOwn(traced[0], "authorization"), false);
    assert.equal(Object.hasOwn(traced[0], "headers"), false);

    await client.complete([user()], [], { apiKey: "call-over-env" });
    assert.equal(calls[1].headers.get("x-api-key"), "call-over-env");
    assert.equal(calls[1].headers.get("authorization"), null);
    assert.equal(JSON.stringify(traced[1]).includes("call-over-env"), false);
  });
});

// ---------- 9. Usage.cacheWrite ----------

test("Anthropic Usage.cacheWrite reports cache_creation_input_tokens for complete and streamed cumulative counts", async () => {
  const client = createAnthropicClient(defaults);
  stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }], "end_turn", {
    input_tokens: 7, output_tokens: 2, cache_read_input_tokens: 11, cache_creation_input_tokens: 3,
  }));
  const completeWithCache = await client.complete([user()]);
  assert.deepEqual(completeWithCache.usage, { input: 21, output: 2, cached: 11, cacheWrite: 3 });

  stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }], "end_turn", {
    input_tokens: 7, output_tokens: 2, cache_read_input_tokens: 11,
  }));
  const completeNoCacheWrite = await client.complete([user()]);
  assert.deepEqual(completeNoCacheWrite.usage, { input: 18, output: 2, cached: 11 });
  assert.equal(Object.hasOwn(completeNoCacheWrite.usage!, "cacheWrite"), false);

  stubAnthropic(() => sse(
    start({ input_tokens: 10, cache_read_input_tokens: 20, cache_creation_input_tokens: 5, output_tokens: 1 }),
    startBlock(0, { type: "text", text: "" }),
    delta(0, { type: "text_delta", text: "ok" }),
    blockStop(0),
    messageDelta("end_turn", { output_tokens: 7, cache_creation_input_tokens: 9 }),
    stop,
  ));
  const streamed = await collectStream(client.stream([user()]));
  assert.deepEqual(streamed.message.usage, { input: 39, output: 7, cached: 20, cacheWrite: 9 });

  stubAnthropic(() => sse(
    start({ input_tokens: 10, cache_read_input_tokens: 20, output_tokens: 1 }),
    startBlock(0, { type: "text", text: "" }),
    delta(0, { type: "text_delta", text: "ok" }),
    blockStop(0),
    messageDelta("end_turn", { output_tokens: 7 }),
    stop,
  ));
  const streamedAbsent = await collectStream(client.stream([user()]));
  assert.deepEqual(streamedAbsent.message.usage, { input: 30, output: 7, cached: 20 });
  assert.equal(Object.hasOwn(streamedAbsent.message.usage!, "cacheWrite"), false);
});

// ---------- 11. multi-turn native regression ----------

test("multi-turn fake Anthropic server preserves prefixes, fallback filtering, stop status, grouping, and persistence", async () => {
  const t1a = { type: "thinking", thinking: "turn 1 parallel reasoning", signature: "sig-t1a" };
  const t1b = { type: "thinking", thinking: "turn 1 done reasoning", signature: "sig-t1b" };
  const fallback = {
    type: "fallback",
    from: { model: "claude-primary" },
    to: { model: "claude-fallback" },
    trigger: { type: "refusal", category: "cyber" },
  };
  const preThinking = { type: "thinking", thinking: "pre fallback reasoning", signature: "sig-pre" };
  const preRedacted = { type: "redacted_thinking", data: "pre-redacted" };
  const preConnector = { type: "connector_text", text: "pre connector" };
  const preText = { type: "text", text: "turn 2 pre " };
  const preText2 = { type: "text", text: "more pre " };
  const serverUse = { type: "server_tool_use", id: "srv_1", name: "web_search", input: { query: "q" } };
  const serverResult = { type: "web_search_tool_result", tool_use_id: "srv_1", content: [] };
  const staleCall = { type: "tool_use", id: "toolu_stale", name: "probe_a", input: { id: 99 } };
  const postThinking = { type: "thinking", thinking: "post fallback reasoning", signature: "sig-post" };
  const postText = { type: "text", text: "turn 2 post " };
  const unknownPost = { type: "future_native_block", value: "keep" };
  const liveCallA = { type: "tool_use", id: "toolu_2a", name: "probe_a", input: { id: 3 } };
  const liveCallB = { type: "tool_use", id: "toolu_2b", name: "probe_b", input: { id: 4 } };
  const t2a = { type: "thinking", thinking: "turn 2 parallel reasoning", signature: "sig-t2a" };
  const t2b = { type: "thinking", thinking: "turn 2 done reasoning", signature: "sig-t2b" };

  const turn1Parallel: AnthropicContentBlock[] = [
    t1a,
    { type: "text", text: "turn 1 checking both " },
    { type: "tool_use", id: "toolu_1a", name: "probe_a", input: { id: 1 } },
    { type: "tool_use", id: "toolu_1b", name: "probe_b", input: { id: 2 } },
  ];
  const turn1Done: AnthropicContentBlock[] = [t1b, { type: "text", text: "turn 1 done" }];
  const turn2Parallel: AnthropicContentBlock[] = [
    preThinking, preRedacted, preConnector, preText, serverUse, serverResult,
    preText2, staleCall, fallback, postThinking, postText, unknownPost, liveCallA, liveCallB,
  ];
  const turn2Done: AnthropicContentBlock[] = [t2b, { type: "text", text: "turn 2 done" }];
  const turn3Done: AnthropicContentBlock[] = [{ type: "text", text: "turn 3 done" }];
  const responses: Array<{ content: AnthropicContentBlock[]; stop_reason: string; usage?: Record<string, unknown> }> = [
    {
      content: turn1Parallel, stop_reason: "tool_use",
      usage: { input_tokens: 10, cache_read_input_tokens: 2, cache_creation_input_tokens: 3, output_tokens: 4 },
    },
    { content: turn1Done, stop_reason: "end_turn" },
    { content: turn2Parallel, stop_reason: "tool_use" },
    { content: turn2Done, stop_reason: "end_turn" },
    { content: turn3Done, stop_reason: "end_turn" },
  ];
  const calls = stubAnthropic((_body, call) => {
    const reply = responses[call - 1];
    assert.ok(reply, `unexpected call ${call}`);
    return Response.json(reply);
  });
  const ran: string[] = [];
  const mkTool = (name: string): Tool => ({
    def: { name, description: `${name} tool`, parameters: { type: "object", properties: { id: { type: "number" } } } },
    async run(args) {
      ran.push(`${name}:${args.id}`);
      return `${name} result ${args.id}`;
    },
  });
  const probeA = mkTool("probe_a");
  const probeB = mkTool("probe_b");
  const tools = [probeA, probeB];
  const client = createAnthropicClient({
    ...defaults, model: "claude-sonnet-5-5", thinking: { type: "adaptive" },
  });
  const prepareMessages = (messages: readonly Message[]) => messages.slice();
  const history: Message[] = [
    { role: "system", content: "Lead system" },
    user("turn 1: run both probes"),
  ];

  const events1 = await collectEvents(turn(history, tools, {
    call: fromComplete(client.complete), maxNudges: 0, prepareMessages,
  }));
  const done1 = events1.at(-1);
  assert.ok(done1?.kind === "done");
  assert.equal(done1.text, "turn 1 done");
  assert.deepEqual(history.map((message) => message.role), ["system", "user", "assistant", "tool", "tool", "assistant"]);
  const a1a = history[2] as AssistantMessage;
  const a1b = history[5] as AssistantMessage;
  assert.equal(a1a.stopReason, "tool_calls");
  assert.equal(a1a.rawStopReason, "tool_use");
  assert.equal(a1a.model, "claude-sonnet-5-5");
  assert.deepEqual(a1a.usage, { input: 15, output: 4, cached: 2, cacheWrite: 3 });
  assert.deepEqual(a1a.anthropicContent, turn1Parallel);
  assert.equal(a1b.stopReason, "stop");
  assert.equal(a1b.rawStopReason, "end_turn");
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[1].body.messages.slice(0, calls[0].body.messages.length), calls[0].body.messages);
  assert.deepEqual(calls[1].body.messages[1].content, turn1Parallel);
  assert.deepEqual(calls[1].body.messages[2].content, [
    { type: "tool_result", tool_use_id: "toolu_1a", content: "probe_a result 1", is_error: false },
    { type: "tool_result", tool_use_id: "toolu_1b", content: "probe_b result 2", is_error: false },
  ]);
  assert.deepEqual([...ran].sort(), ["probe_a:1", "probe_b:2"]);

  history.push(user("turn 2: parallel tools with fallback"));
  history.push({ role: "system", content: "Mid-conversation policy notice" });
  const events2 = await collectEvents(turn(history, tools, {
    call: fromComplete(client.complete), maxNudges: 0, prepareMessages,
  }));
  const done2 = events2.at(-1);
  assert.ok(done2?.kind === "done");
  assert.equal(done2.text, "turn 2 done");
  assert.deepEqual([...ran].sort(), ["probe_a:1", "probe_a:3", "probe_b:2", "probe_b:4"]);
  assert.equal(calls.length, 4);

  const call1Body = calls[0].body;
  const call2Body = calls[1].body;
  const call3Body = calls[2].body;
  const call4Body = calls[3].body;
  for (const body of [call2Body, call3Body, call4Body]) {
    assert.deepEqual(body.system, call1Body.system);
    assert.deepEqual(body.tools, call1Body.tools);
  }
  assert.equal(call1Body.system.length, 1);
  assert.equal(call1Body.system[0].text, "Lead system");
  assert.deepEqual(call3Body.messages.slice(0, call2Body.messages.length), call2Body.messages);
  assert.deepEqual(call4Body.messages.slice(0, call3Body.messages.length), call3Body.messages);
  assert.ok(call4Body.messages.length > call3Body.messages.length);
  assert.deepEqual(call3Body.messages.at(-1), {
    role: "system", content: [{ type: "text", text: "Mid-conversation policy notice" }],
  });
  assert.deepEqual(call3Body.messages.at(-2), {
    role: "user", content: [{ type: "text", text: "turn 2: parallel tools with fallback" }],
  });
  assert.deepEqual(call3Body.messages.at(-3).content, turn1Done);

  const expectedFiltered: AnthropicContentBlock[] = [
    preText,
    serverUse,
    serverResult,
    preText2,
    fallback,
    postThinking,
    postText,
    unknownPost,
    liveCallA,
    liveCallB,
  ];
  assert.deepEqual(call4Body.messages[call3Body.messages.length].content, expectedFiltered);
  assert.deepEqual(call4Body.messages[call3Body.messages.length + 1].content, [
    { type: "tool_result", tool_use_id: "toolu_2a", content: "probe_a result 3", is_error: false },
    { type: "tool_result", tool_use_id: "toolu_2b", content: "probe_b result 4", is_error: false },
  ]);
  assert.deepEqual(history.map((message) => message.role), [
    "system", "user", "assistant", "tool", "tool", "assistant",
    "user", "system", "assistant", "tool", "tool", "assistant",
  ]);
  const a2a = history[8] as AssistantMessage;
  const a2b = history[11] as AssistantMessage;
  assert.equal(a2a.stopReason, "tool_calls");
  assert.equal(a2a.rawStopReason, "tool_use");
  assert.equal(a2a.content, "turn 2 pre more pre turn 2 post ");
  assert.deepEqual(a2a.toolCalls?.map((call) => call.id), ["toolu_2a", "toolu_2b"]);
  assert.deepEqual(a2a.anthropicContent, turn2Parallel);
  assert.equal(a2b.stopReason, "stop");
  assert.equal(a2b.rawStopReason, "end_turn");
  const events2Calls = events2
    .filter((event): event is Extract<Event, { kind: "call" }> => event.kind === "call")
    .map((event) => event.callId);
  assert.deepEqual(events2Calls, ["toolu_2a", "toolu_2b"]);
  const events2Results = events2
    .filter((event): event is Extract<Event, { kind: "result" }> => event.kind === "result")
    .map((event) => [event.callId, event.isError]);
  assert.deepEqual(events2Results, [["toolu_2a", false], ["toolu_2b", false]]);
  assert.equal(history.some((message) => message.role === "tool" && message.toolCallId === "toolu_stale"), false);
  assert.equal(JSON.stringify(call4Body).includes("toolu_stale"), false);

  const file = join(await mkdtemp(join(tmpdir(), "baton-h3-multi-")), "session.json");
  await saveSession(file, history);
  const restored = await loadSession(file);
  assert.deepEqual(restored, history);
  const restoredAssistant = restored!.find(
    (message): message is AssistantMessage => message.role === "assistant" && message.toolCalls?.[0]?.id === "toolu_2a",
  );
  assert.deepEqual(restoredAssistant?.anthropicContent, turn2Parallel);
  const rebuilt = fromWire(restored!);
  const rebuiltAssistant = rebuilt.find(
    (message): message is AssistantMessage => message.role === "assistant" && message.toolCalls?.[0]?.id === "toolu_2a",
  );
  assert.deepEqual(rebuiltAssistant?.anthropicContent, turn2Parallel);
  assert.equal(rebuiltAssistant?.model, "claude-sonnet-5-5");

  restored!.push(user("turn 3: restored history"));
  const events3 = await collectEvents(turn(restored!, tools, {
    call: fromComplete(client.complete), maxNudges: 0, prepareMessages,
  }));
  const done3 = events3.at(-1);
  assert.ok(done3?.kind === "done");
  assert.equal(done3.text, "turn 3 done");
  assert.equal(calls.length, 5);
  assert.deepEqual(calls[4].body.messages.slice(0, call4Body.messages.length), call4Body.messages);
  assert.deepEqual(calls[4].body.messages[call3Body.messages.length].content, expectedFiltered);
  assert.deepEqual(calls[4].body.system, call1Body.system);
  assert.deepEqual(calls[4].body.tools, call1Body.tools);
});

test("edited native reply rebuilds blocks instead of exact replay", async () => {
  const signed = { type: "thinking", thinking: "signed", signature: "sig-edit" };
  const raw: AnthropicContentBlock[] = [
    signed,
    { type: "future_native_block", value: 1 },
    { type: "text", text: "original text" },
    { type: "tool_use", id: "toolu_1", name: "probe", input: { a: 1 } },
  ];
  const calls = stubAnthropic(() => jsonReply([{ type: "text", text: "ok" }]));
  const history: Message[] = [
    user("go"),
    {
      role: "assistant", content: "edited text", model: "claude-test",
      toolCalls: [{ id: "toolu_1", name: "probe", args: '{"a": 2}' }], anthropicContent: raw,
    },
    { role: "tool", toolCallId: "toolu_1", content: "result", isError: false },
    user("next"),
  ];
  await createAnthropicClient(defaults).complete(history);
  assert.deepEqual(calls[0].body.messages[1].content, [
    signed,
    { type: "text", text: "edited text" },
    { type: "tool_use", id: "toolu_1", name: "probe", input: { a: 2 } },
  ]);
  assert.deepEqual(calls[0].body.messages[2].content, [
    { type: "tool_result", tool_use_id: "toolu_1", content: "result", is_error: false },
  ]);
});
