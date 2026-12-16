// v0.3 model-layer tests: stop reasons, ModelError, sanitize, fragments,
// retries, idle/total timeouts, request hook, session preservation.
import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, test } from "bun:test";
import {
  complete,
  createClient,
  fromWire,
  ModelError,
  stream,
  toWire,
  type AssistantMessage,
  type CallOptions,
  type Message,
  type StopReason,
} from "../src/llm.ts";
import { loadSession, saveSession } from "../src/session.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

interface Captured {
  url: string;
  body: Record<string, unknown>;
  headers: Record<string, string>;
  signal?: AbortSignal;
}

function stubFetch(responder: (call: Captured, attempt: number, init: { signal?: AbortSignal }) => Response | Promise<Response>) {
  const calls: Captured[] = [];
  globalThis.fetch = (async (url: unknown, init: { body: string; headers: Record<string, string>; signal?: AbortSignal }) => {
    if (init.signal?.aborted) {
      const reason = init.signal.reason;
      throw reason instanceof Error ? reason : new DOMException("This operation was aborted", "AbortError");
    }
    const captured = { url: String(url), body: JSON.parse(init.body), headers: init.headers, signal: init.signal };
    calls.push(captured);
    return await responder(captured, calls.length, init);
  }) as typeof fetch;
  return calls;
}

const ok = (message: Record<string, unknown>, finish?: string, usage?: Record<string, unknown>) =>
  new Response(JSON.stringify({ choices: [{ message, finish_reason: finish }], usage }), { status: 200 });

const sseBody = (chunks: unknown[]): string =>
  chunks.map((c) => `data: ${typeof c === "string" ? c : JSON.stringify(c)}\n\n`).join("");

const sseResponse = (chunks: unknown[], status = 200) =>
  new Response(sseBody(chunks), { status, headers: { "content-type": "text/event-stream" } });

const userMsg: Message[] = [{ role: "user", content: "hi" }];
const base = { baseURL: "http://stub/v1", apiKey: "sk-secret-key" };

async function collectStream(gen: AsyncGenerator<string, AssistantMessage>): Promise<{ text: string; message: AssistantMessage }> {
  const out: string[] = [];
  for (;;) {
    const { value, done } = await gen.next();
    if (done) return { text: out.join(""), message: value };
    out.push(value);
  }
}

// ---------- 1. stop reasons ----------

test("complete maps common finish_reason values and preserves unknown raw values", async () => {
  const cases: Array<[string, StopReason]> = [
    ["stop", "stop"],
    ["length", "length"],
    ["tool_calls", "tool_calls"],
    ["content_filter", "content_filter"],
    ["some_new_reason", "unknown"],
  ];
  for (const [raw, expected] of cases) {
    stubFetch(() => ok({ role: "assistant", content: "ok" }, raw));
    const reply = await complete(userMsg, [], base);
    assert.equal(reply.stopReason, expected);
    assert.equal(reply.rawStopReason, raw);
    const wire = toWire(reply) as Record<string, unknown>;
    assert.equal("stopReason" in wire, false);
    assert.equal("rawStopReason" in wire, false);
  }
});

test("stream maps common finish_reason values and preserves unknown raw values", async () => {
  const cases: Array<[string, StopReason]> = [
    ["stop", "stop"],
    ["length", "length"],
    ["tool_calls", "tool_calls"],
    ["content_filter", "content_filter"],
    ["brand_new", "unknown"],
  ];
  for (const [raw, expected] of cases) {
    stubFetch(() =>
      sseResponse([
        { choices: [{ delta: { content: "ok" }, finish_reason: null }] },
        { choices: [{ delta: {}, finish_reason: raw }] },
        "[DONE]",
      ]),
    );
    const { message } = await collectStream(stream(userMsg, [], base));
    assert.equal(message.stopReason, expected);
    assert.equal(message.rawStopReason, raw);
    assert.equal(message.content, "ok");
  }
});

test("sessions preserve stopReason/rawStopReason; fromWire does too and invalid values reject", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "baton-v03-session-"));
  const file = path.join(dir, "s.json");
  const history: Message[] = [
    { role: "user", content: "hi" },
    { role: "assistant", content: "done", stopReason: "length", rawStopReason: "length", usage: { input: 1, output: 2, cached: 0 } },
  ];
  await saveSession(file, history);
  const loaded = await loadSession(file);
  assert.deepEqual(loaded, history);
  await fs.writeFile(
    file,
    JSON.stringify({ version: 1, messages: [{ role: "assistant", content: "x", stopReason: "made_up" }] }),
    "utf8",
  );
  await assert.rejects(loadSession(file), /corrupt/);

  const rebuilt = fromWire([{ role: "assistant", content: "x", stopReason: "unknown", rawStopReason: "mystery" }]);
  assert.equal(rebuilt[0].role === "assistant" && rebuilt[0].stopReason, "unknown");
  assert.equal(rebuilt[0].role === "assistant" && rebuilt[0].rawStopReason, "mystery");
  const wire = toWire(rebuilt[0]) as Record<string, unknown>;
  assert.equal(wire.stopReason, undefined);
  assert.equal(wire.rawStopReason, undefined);
});

// ---------- 2. ModelError / completion ----------

test("HTTP failures throw typed ModelError with status and retryability", async () => {
  stubFetch(() => new Response("bad request", { status: 400 }));
  await assert.rejects(complete(userMsg, [], { ...base, retry: { maxRetries: 0 } }), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.status, 400);
    assert.equal(err.retryable, false);
    assert.match(err.message, /400/);
    return true;
  });

  stubFetch(() => new Response("server down", { status: 503 }));
  await assert.rejects(collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 0 } })), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.status, 503);
    assert.equal(err.retryable, true);
    return true;
  });
});

test("SSE error chunk preserves server message verbatim and fails even after text", async () => {
  const serverMessage = "  upstream exploded: bad things  ";
  const encoder = new TextEncoder();
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "hello" } }] }])));
        controller.enqueue(encoder.encode(sseBody([{ error: { message: serverMessage } }])));
        controller.close();
      },
    });
    return new Response(body, { status: 200 });
  });
  const gen = stream(userMsg, [], { ...base, retry: { maxRetries: 0 } });
  const first = await gen.next();
  assert.equal(first.done, false);
  assert.equal(first.value, "hello");
  await assert.rejects(gen.next(), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.message, serverMessage);
    assert.equal(err.retryable, false);
    return true;
  });
});

test("streams ending early throw retryable ModelError; finish_reason or [DONE] individually complete", async () => {
  stubFetch(() => sseResponse([{ choices: [{ delta: { content: "partial" } }] }]));
  await assert.rejects(
    collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 0 } })),
    (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.equal(err.retryable, true);
      return true;
    },
  );

  stubFetch(() => sseResponse([{ choices: [{ delta: { content: "with finish" }, finish_reason: "stop" }] }]));
  const finishOnly = await collectStream(stream(userMsg, [], base));
  assert.equal(finishOnly.message.content, "with finish");
  assert.equal(finishOnly.message.stopReason, "stop");

  stubFetch(() => sseResponse([{ choices: [{ delta: { content: "with done" } }] }, "[DONE]"]));
  const doneOnly = await collectStream(stream(userMsg, [], base));
  assert.equal(doneOnly.message.content, "with done");
  assert.equal(doneOnly.message.stopReason, undefined);
});

// ---------- 3. sanitize ----------

test("sanitize:false returns raw text and preserves textual-only tool calls", async () => {
  const raw = '  raw reply  \n```tool_call\n{"name":"x"}\n```';
  const only = '```tool_call\n{"name":"x"}\n```';
  stubFetch(() => ok({ role: "assistant", content: raw }));

  const cleaned = await complete(userMsg, [], base);
  assert.equal(cleaned.content, "raw reply");
  const exact = await complete(userMsg, [], { ...base, sanitize: false });
  assert.equal(exact.content, raw);

  stubFetch(() => ok({ role: "assistant", content: only }));
  await assert.rejects(complete(userMsg, [], base), /only textual tool calls/);
  const preserved = await complete(userMsg, [], { ...base, sanitize: false });
  assert.equal(preserved.content, only);

  const client = createClient({ ...base, sanitize: false });
  stubFetch(() => ok({ role: "assistant", content: raw }));
  assert.equal((await client.complete(userMsg)).content, raw);
  const forced = await client.complete(userMsg, [], { sanitize: true });
  assert.equal(forced.content, "raw reply");
});

test("stream sanitize:false returns raw text exactly", async () => {
  const raw = '  raw stream  \n<tool_call>{"name":"x"}</tool_call>';
  stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { content: '<tool_call>{"name":"x"}</tool_call>' }, finish_reason: "stop" }] },
      "[DONE]",
    ]),
  );
  await assert.rejects(collectStream(stream(userMsg, [], base)), /only textual tool calls/);
  stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { content: "  raw stream  \n" } }] },
      { choices: [{ delta: { content: '<tool_call>{"name":"x"}</tool_call>' }, finish_reason: "stop" }] },
      "[DONE]",
    ]),
  );
  const { text, message } = await collectStream(stream(userMsg, [], { ...base, sanitize: false }));
  assert.equal(text, raw);
  assert.equal(message.content, raw);
});

// ---------- 4. tool-call fragment assembly ----------

test("stream assembles indexed tool fragments in index order", async () => {
  stubFetch(() =>
    sseResponse([
      {
        choices: [{
          delta: {
            tool_calls: [
              { index: 1, id: "call_b", function: { name: "write", arguments: '{"x":' } },
              { index: 0, id: "call_a", function: { name: "read", arguments: '{"pa' } },
            ],
          },
        }],
      },
      {
        choices: [{
          delta: {
            tool_calls: [
              { index: 1, function: { arguments: "1}" } },
              { index: 0, function: { arguments: 'th":"a"}' } },
            ],
          },
          finish_reason: "tool_calls",
        }],
      },
      "[DONE]",
    ]),
  );
  const { message } = await collectStream(stream(userMsg, [], base));
  assert.deepEqual(message.toolCalls, [
    { id: "call_a", name: "read", args: '{"path":"a"}' },
    { id: "call_b", name: "write", args: '{"x":1}' },
  ]);
});

test("stream assembles unindexed parallel calls by id and resumes seen ids", async () => {
  stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { tool_calls: [{ id: "a", function: { name: "f", arguments: "" } }] } }] },
      { choices: [{ delta: { tool_calls: [{ id: "b", function: { name: "g", arguments: '{"y":1}' } }] } }] },
      { choices: [{ delta: { tool_calls: [{ id: "a", function: { arguments: '{"x":1}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
      "[DONE]",
    ]),
  );
  const { message } = await collectStream(stream(userMsg, [], base));
  assert.deepEqual(message.toolCalls, [
    { id: "a", name: "f", args: '{"x":1}' },
    { id: "b", name: "g", args: '{"y":1}' },
  ]);
});

test("unindexed fragments follow the identified call even after another call started", async () => {
  stubFetch(() => sseResponse([
    { choices: [{ delta: { tool_calls: [
      { index: 0, id: "a", function: { name: "first", arguments: '{"x":' } },
      { index: 1, id: "b", function: { name: "second", arguments: "{}" } },
    ] } }] },
    { choices: [{ delta: { tool_calls: [
      { id: "a", function: { arguments: "1" } },
      { function: { arguments: "}" } },
    ] }, finish_reason: "tool_calls" }] },
  ]));
  const { message } = await collectStream(stream(userMsg, [], base));
  assert.deepEqual(message.toolCalls, [
    { id: "a", name: "first", args: '{"x":1}' },
    { id: "b", name: "second", args: "{}" },
  ]);
});

test("stream appends id-less fragments to the latest call and generates unique ids", async () => {
  stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { tool_calls: [{ function: { name: "echo", arguments: '{"t":' } }] } }] },
      { choices: [{ delta: { tool_calls: [{ function: { arguments: '"hi"}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
      "[DONE]",
    ]),
  );
  const one = await collectStream(stream(userMsg, [], base));
  assert.equal(one.message.toolCalls?.length, 1);
  assert.equal(one.message.toolCalls?.[0].name, "echo");
  assert.equal(one.message.toolCalls?.[0].args, '{"t":"hi"}');
  assert.match(one.message.toolCalls?.[0].id ?? "", /^call_/);

  stubFetch(() =>
    sseResponse([
      {
        choices: [{
          delta: {
            tool_calls: [
              { index: 0, function: { name: "a", arguments: "{}" } },
              { index: 1, id: "call_1", function: { name: "b", arguments: "{}" } },
              { index: 2, function: { name: "c", arguments: "{}" } },
            ],
          },
          finish_reason: "tool_calls",
        }],
      },
      "[DONE]",
    ]),
  );
  const many = await collectStream(stream(userMsg, [], base));
  const ids = many.message.toolCalls?.map((c) => c.id) ?? [];
  assert.equal(new Set(ids).size, 3);
  assert.ok(ids.includes("call_1"));
  assert.ok(ids.every((id) => typeof id === "string" && id.length > 0));
});

// ---------- 8. decoder flush + trailing line ----------

test("stream flushes TextDecoder and processes final buffered line without newline", async () => {
  const payload =
    sseBody([{ choices: [{ delta: { content: "héllo 🌍" } }] }]).slice(0, -1) +
    sseBody([{ choices: [{ delta: { content: "!" } }] }]).slice(0, -1) +
    'data: {"choices":[{"delta":{"content":" fin"},"finish_reason":"stop"}]}';
  const bytes = new TextEncoder().encode(payload);
  const emojiAt = payload.indexOf("🌍");
  const splitAt = new TextEncoder().encode(payload.slice(0, emojiAt + 1)).length;
  const cuts = [0, splitAt, splitAt + 3, bytes.length];
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (let i = 0; i < cuts.length - 1; i++) controller.enqueue(bytes.slice(cuts[i], cuts[i + 1]));
        controller.close();
      },
    });
    return new Response(body, { status: 200 });
  });
  const { text, message } = await collectStream(stream(userMsg, [], base));
  assert.equal(text, "héllo 🌍! fin");
  assert.equal(message.content, "héllo 🌍! fin");
  assert.equal(message.stopReason, "stop");
});

// ---------- 9. retries ----------

test("retry 429 then 200 (complete) and retry 500 then 200 (stream)", async () => {
  let calls = stubFetch((_c, attempt) =>
    attempt === 1 ? new Response("slow down", { status: 429, headers: { "retry-after": "0" } }) : ok({ role: "assistant", content: "ok" }),
  );
  const reply = await complete(userMsg, [], { ...base, retry: { maxRetries: 1, baseDelayMs: 5 } });
  assert.equal(reply.content, "ok");
  assert.equal(calls.length, 2);

  calls = stubFetch((_c, attempt) =>
    attempt === 1
      ? new Response("oops", { status: 500, headers: { "retry-after": "0" } })
      : sseResponse([{ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }, "[DONE]"]),
  );
  const streamed = await collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 1, baseDelayMs: 5 } }));
  assert.equal(streamed.message.content, "ok");
  assert.equal(calls.length, 2);
});

test("retry handles 408, network failures, and configurable maxRetries", async () => {
  let calls = stubFetch((_c, attempt) => {
    if (attempt === 1) return new Response("timeout", { status: 408 });
    return ok({ role: "assistant", content: "ok" });
  });
  await complete(userMsg, [], { ...base, retry: { maxRetries: 2, baseDelayMs: 1 } });
  assert.equal(calls.length, 2);

  calls = stubFetch(() => new Response("still down", { status: 503 }));
  await assert.rejects(complete(userMsg, [], { ...base, retry: { maxRetries: 2, baseDelayMs: 1 } }), ModelError);
  assert.equal(calls.length, 3);

  calls = stubFetch((_c, attempt) => {
    if (attempt === 1) throw new TypeError("network down");
    return ok({ role: "assistant", content: "ok" });
  });
  await complete(userMsg, [], { ...base, retry: { maxRetries: 1, baseDelayMs: 1 } });
  assert.equal(calls.length, 2);
});

test("abort during retry backoff rejects promptly and never retries again", async () => {
  const calls = stubFetch(() => new Response("busy", { status: 503, headers: { "retry-after": "5" } }));
  const ac = new AbortController();
  const started = Date.now();
  setTimeout(() => ac.abort(), 25);
  await assert.rejects(
    complete(userMsg, [], { ...base, signal: ac.signal, retry: { maxRetries: 3, baseDelayMs: 1000 } }),
    (err: Error) => err.name === "AbortError",
  );
  assert.equal(calls.length, 1);
  assert.ok(Date.now() - started < 1000, "wait was interrupted");
});

test("stream failure after first delta does not retry even when retryable", async () => {
  const encoder = new TextEncoder();
  let calls = stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "hi" } }] }])));
        controller.close();
      },
    });
    return new Response(body, { status: 200 });
  });
  const gen = stream(userMsg, [], { ...base, retry: { maxRetries: 3, baseDelayMs: 1 } });
  assert.equal((await gen.next()).value, "hi");
  await assert.rejects(gen.next(), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.retryable, true);
    return true;
  });
  assert.equal(calls.length, 1);

  calls = stubFetch((_c, attempt) =>
    attempt === 1
      ? sseResponse([])
      : sseResponse([{ choices: [{ delta: { content: "recovered" }, finish_reason: "stop" }] }, "[DONE]"]),
  );
  const recovered = await collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 1, baseDelayMs: 1 } }));
  assert.equal(recovered.message.content, "recovered");
  assert.equal(calls.length, 2, "pre-text stream failure is eligible for retry");
});

// ---------- 10. streaming idle vs total timeout ----------

test("streaming idle timeout resets on each chunk (slow but steady succeeds)", async () => {
  const encoder = new TextEncoder();
  const chunks = [
    sseBody([{ choices: [{ delta: { content: "a" } }] }]),
    sseBody([{ choices: [{ delta: { content: "b" } }] }]),
    sseBody([{ choices: [{ delta: { content: "c" } }] }]),
    sseBody([{ choices: [{ delta: { content: "d" }, finish_reason: "stop" }] }, "[DONE]"]),
  ];
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      async start(controller) {
        for (const c of chunks) {
          await new Promise((r) => setTimeout(r, 30));
          controller.enqueue(encoder.encode(c));
        }
        controller.close();
      },
    });
    return new Response(body, { status: 200 });
  });
  const started = Date.now();
  const { message } = await collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 90 }));
  assert.equal(message.content, "abcd");
  assert.ok(Date.now() - started >= 100, "total stream lasted longer than idle timeout");
});

test("silent stream fails on idle timeout and total timeout still applies when set", async () => {
  stubFetch(() => new Response(new ReadableStream<Uint8Array>({ start() {} }), { status: 200 }));
  const started = Date.now();
  await assert.rejects(
    collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 35, retry: { maxRetries: 0 } })),
    (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.equal(err.retryable, true);
      assert.match(err.message, /idle timeout/);
      return true;
    },
  );
  assert.ok(Date.now() - started < 1000);

  const encoder = new TextEncoder();
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      async start(controller) {
        for (const text of ["a", "b", "c"]) {
          await new Promise((r) => setTimeout(r, 40));
          controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: text } }] }])));
        }
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: {}, finish_reason: "stop" }] }, "[DONE]"])));
        controller.close();
      },
    });
    return new Response(body, { status: 200 });
  });
  await assert.rejects(
    collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 500, timeoutMs: 70, retry: { maxRetries: 0 } })),
    (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.match(err.message, /timed out/);
      return true;
    },
  );
});

// ---------- 12. onRequest ----------

test("onRequest receives final request body without credentials", async () => {
  const seen: Record<string, unknown>[] = [];
  stubFetch(() => ok({ role: "assistant", content: "ok" }));
  const opts: CallOptions = {
    ...base,
    model: "hooked-model",
    maxTokens: 77,
    extraBody: { custom_flag: true },
    onRequest: (body) => seen.push(body),
  };
  await complete(userMsg, [], opts);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].model, "hooked-model");
  assert.equal(seen[0].max_tokens, 77);
  assert.equal(seen[0].custom_flag, true);
  assert.equal(seen[0].stream, undefined);
  const serialized = JSON.stringify(seen[0]);
  assert.equal(serialized.includes("sk-secret-key"), false);
  assert.equal("apiKey" in seen[0], false);
  assert.equal("authorization" in seen[0], false);

  stubFetch(() => sseResponse([{ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }, "[DONE]"]));
  await collectStream(stream(userMsg, [], opts));
  assert.equal(seen.length, 2);
  assert.equal(seen[1].stream, true);
  assert.deepEqual(seen[1].stream_options, { include_usage: true });
  assert.equal(JSON.stringify(seen[1]).includes("sk-secret-key"), false);
});
