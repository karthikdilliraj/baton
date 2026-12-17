// Handover 2 regression tests: tool args, HTTP/SSE errors, terminal streams,
// tool metadata, and resumable turns — all offline.
import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, test } from "bun:test";
import { manageContext } from "../src/context.ts";
import {
  complete,
  fromWire,
  ModelError,
  stream,
  toWire,
  type AssistantMessage,
  type Message,
  type ToolDef,
} from "../src/llm.ts";
import {
  fromComplete,
  turn,
  type Event,
  type ModelCall,
  type Tool,
  type ToolOutput,
} from "../src/loop.ts";
import { loadSession, saveSession } from "../src/session.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

interface Captured {
  url: string;
  body: Record<string, unknown>;
  rawBody: string;
  headers: Record<string, string>;
}

function stubFetch(responder: (call: Captured, attempt: number) => Response | Promise<Response>) {
  const calls: Captured[] = [];
  globalThis.fetch = (async (url: unknown, init: { body: string; headers: Record<string, string>; signal?: AbortSignal }) => {
    if (init.signal?.aborted) {
      const reason = init.signal.reason;
      throw reason instanceof Error ? reason : new DOMException("This operation was aborted", "AbortError");
    }
    const captured = { url: String(url), body: JSON.parse(init.body), rawBody: init.body, headers: init.headers };
    calls.push(captured);
    return await responder(captured, calls.length);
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

async function collect(gen: AsyncGenerator<Event>): Promise<Event[]> {
  const out: Event[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

function scripted(...replies: AssistantMessage[]) {
  const queue = [...replies];
  const calls: Message[][] = [];
  const fn = async (messages: Message[]) => {
    calls.push(structuredClone(messages));
    const next = queue.shift();
    if (!next) throw new Error("script exhausted");
    return next;
  };
  return { fn, calls };
}

const say = (text: string): AssistantMessage => ({ role: "assistant", content: text });
const sys = (): Message => ({ role: "system", content: "sys" });
const toolDef = (name: string): ToolDef => ({ name, description: "", parameters: { type: "object", properties: {} } });

// ---------- 1. shared tool-argument parsing + wire replay ----------

test("tool-arg table: loop refuses bad shapes, runs blank/valid, toWire replays {} or exact objects", async () => {
  const cases: Array<{ label: string; args: string; error?: RegExp; parsed?: Record<string, unknown>; wire: string }> = [
    { label: "cut-off JSON", args: '{"path": "a', error: /invalid JSON/, wire: "{}" },
    { label: "empty", args: "", parsed: {}, wire: "{}" },
    { label: "blank", args: "  \n\t", parsed: {}, wire: "{}" },
    { label: "array", args: "[1,2]", error: /expected a JSON object/, wire: "{}" },
    { label: "primitive string", args: '"text"', error: /expected a JSON object/, wire: "{}" },
    { label: "primitive number", args: "42", error: /expected a JSON object/, wire: "{}" },
    { label: "primitive bool", args: "true", error: /expected a JSON object/, wire: "{}" },
    { label: "null", args: "null", error: /expected a JSON object/, wire: "{}" },
    { label: "valid", args: ' {\n  "b": 2,\n  "a": 1\n} ', parsed: { b: 2, a: 1 }, wire: ' {\n  "b": 2,\n  "a": 1\n} ' },
  ];

  for (const c of cases) {
    const assistant: AssistantMessage = { role: "assistant", content: null, toolCalls: [{ id: "c1", name: "probe", args: c.args }] };
    const wire = toWire(assistant) as Record<string, unknown>;
    const wireCalls = wire.tool_calls as Array<{ function: { arguments: string } }>;
    assert.equal(wireCalls[0].function.arguments, c.wire, `${c.label}: wire arguments`);
    assert.equal(assistant.toolCalls![0].args, c.args, `${c.label}: stored args unchanged`);
  }

  const toolCalls = cases.map((c, i) => ({ id: `c${i}`, name: "probe", args: c.args }));
  const seen = new Map<string, Record<string, unknown>>();
  const probe: Tool = {
    def: { name: "probe", description: "", parameters: { type: "object", properties: {} } },
    async run(args, ctx) {
      seen.set(ctx!.callId, args);
      return "ok";
    },
  };
  const s = scripted({ role: "assistant", content: null, toolCalls }, say("done"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [probe], { call: fromComplete(s.fn) }));
  const results = new Map(
    events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result").map((r) => [r.callId, r]),
  );
  for (let i = 0; i < cases.length; i++) {
    const c = cases[i];
    const id = `c${i}`;
    if (c.error) {
      assert.equal(results.get(id)?.isError, true, `${c.label}: loop refuses`);
      assert.match(results.get(id)!.output, c.error, `${c.label}: loop error`);
      assert.equal(seen.has(id), false, `${c.label}: refused tool does not run`);
    } else {
      assert.equal(results.get(id)?.isError, false, `${c.label}: runs`);
      assert.deepEqual(seen.get(id), c.parsed, `${c.label}: parsed args`);
    }
  }
  const storedAssistant = history.find((m) => m.role === "assistant" && m.toolCalls?.length);
  assert.ok(storedAssistant && storedAssistant.role === "assistant");
  assert.deepEqual(storedAssistant.toolCalls?.map((c) => c.args), cases.map((c) => c.args));
});

function serverArgValidator(body: Record<string, unknown>): boolean {
  const messages = body.messages as Array<Record<string, unknown>>;
  for (const m of messages) {
    if (m.role !== "assistant" || !Array.isArray(m.tool_calls)) continue;
    for (const tc of m.tool_calls as Array<Record<string, unknown>>) {
      const fn = tc.function as Record<string, unknown> | undefined;
      try {
        const parsed: unknown = JSON.parse(String(fn?.arguments));
        if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return false;
      } catch {
        return false;
      }
    }
  }
  return true;
}

test("fake server: broken call wire args are fixed for its continuation and a later turn (complete + stream)", async () => {
  for (const mode of ["complete", "stream"] as const) {
    let step = 0;
    let invalidRequests = 0;
    const calls = stubFetch((captured) => {
      if (!serverArgValidator(captured.body)) {
        invalidRequests++;
        return new Response(JSON.stringify({ error: { message: "invalid wire tool arguments" } }), { status: 400 });
      }
      step++;
      const isStream = captured.body.stream === true;
      if (step === 1) {
        if (isStream) {
          return sseResponse([
            { choices: [{ delta: { tool_calls: [{ index: 0, id: "bad1", function: { name: "probe", arguments: '{"cut off' } }] } }] },
            { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
            "[DONE]",
          ]);
        }
        return ok(
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "bad1", type: "function", function: { name: "probe", arguments: '{"cut off' } }],
          },
          "tool_calls",
        );
      }
      const text = step === 2 ? "recovered" : "later";
      if (isStream) {
        return sseResponse([{ choices: [{ delta: { content: text }, finish_reason: "stop" }] }, "[DONE]"]);
      }
      return ok({ role: "assistant", content: text }, "stop");
    });
    const probe: Tool = {
      def: { name: "probe", description: "", parameters: { type: "object", properties: {} } },
      async run() {
        return "should not run";
      },
    };
    const call: ModelCall =
      mode === "complete"
        ? fromComplete((m, t, o) => complete(m, t, { ...base, ...o }))
        : (m, t, o) => stream(m, t, { ...base, ...o });
    const history: Message[] = [sys(), { role: "user", content: "go" }];
    const first = await collect(turn(history, [probe], { call }));
    assert.equal((first.at(-1) as { text: string }).text, "recovered", `${mode}: continuation accepted`);
    const brokenAssistant = history.find((m) => m.role === "assistant" && m.toolCalls?.length);
    assert.ok(brokenAssistant && brokenAssistant.role === "assistant");
    assert.equal(brokenAssistant.toolCalls?.[0].args, '{"cut off', `${mode}: stored args unchanged`);
    const firstTool = history.find((m) => m.role === "tool");
    assert.ok(firstTool && firstTool.role === "tool" && /invalid JSON/.test(firstTool.content));

    history.push({ role: "user", content: "again" });
    const second = await collect(turn(history, [probe], { call }));
    assert.equal((second.at(-1) as { text: string }).text, "later", `${mode}: later turn accepted`);
    assert.equal(brokenAssistant.toolCalls?.[0].args, '{"cut off', `${mode}: stored args still unchanged`);
    assert.equal(invalidRequests, 0, `${mode}: server never saw invalid wire args`);
    assert.equal(calls.length, 3, `${mode}: continuation + later requests`);
  }
});

test("wire fix applies after session load and compaction through shared toWire", async () => {
  const broken: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [{ id: "b1", name: "probe", args: "[1,2]" }],
  };
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "baton-args-"));
  const file = path.join(dir, "session.json");
  const history: Message[] = [sys(), { role: "user", content: "go" }, broken, { role: "tool", toolCallId: "b1", content: "Error: bad shape", isError: true, toolName: "probe" }];
  await saveSession(file, history);
  const loaded = (await loadSession(file))!;
  assert.equal((loaded[2] as AssistantMessage).toolCalls?.[0].args, "[1,2]");

  const compacted: Message[] = [
    sys(),
    { role: "user", content: "old" },
    { role: "assistant", content: "old done" },
    { role: "user", content: "new" },
    broken,
    { role: "tool", toolCallId: "b1", content: "Error: bad shape" },
  ];
  const summary = await manageContext(
    compacted,
    { maxTokens: 25, compactAt: 0.5, keepTurns: 1 },
    async () => say("summary"),
  );
  assert.equal(summary.compacted, true);
  assert.equal((compacted.find((m) => m.role === "assistant" && m.toolCalls?.length) as AssistantMessage).toolCalls?.[0].args, "[1,2]");

  for (const mode of ["complete", "stream"] as const) {
    for (const candidate of [loaded, compacted]) {
      let invalid = 0;
      const calls = stubFetch((captured) => {
        if (!serverArgValidator(captured.body)) {
          invalid++;
          return new Response(JSON.stringify({ error: { message: "invalid wire tool arguments" } }), { status: 400 });
        }
        if (captured.body.stream === true) {
          return sseResponse([{ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }, "[DONE]"]);
        }
        return ok({ role: "assistant", content: "ok" }, "stop");
      });
      if (mode === "complete") await complete(candidate, [], base);
      else await collectStream(stream(candidate, [], base));
      assert.equal(invalid, 0, `${mode}: server accepted candidate history`);
      assert.equal(calls.length, 1);
    }
  }
});

// ---------- 2. HTTP error extraction ----------

test("HTTP errors extract JSON error.message, string error, top-level message, and plain-text fallback", async () => {
  const long = "a".repeat(350);
  const cases: Array<{ body: string; message: string; status?: number; retryable?: boolean }> = [
    {
      body: JSON.stringify({ error: { message: 'bad "quoted" value and "more"' } }),
      message: 'Model API 400: bad "quoted" value and "more"',
    },
    { body: JSON.stringify({ error: "plain string error" }), message: "Model API 400: plain string error" },
    { body: JSON.stringify({ message: "top level message" }), message: "Model API 400: top level message" },
    { body: "gateway says no", message: "Model API 400: gateway says no" },
    { body: JSON.stringify({ unexpected: true }), message: 'Model API 400: {"unexpected":true}' },
    { body: JSON.stringify({ error: { message: long } }), message: `Model API 400: ${long.slice(0, 300)}` },
    {
      body: JSON.stringify({ padding: "p".repeat(400), message: "short after padding" }),
      message: "Model API 400: short after padding",
    },
    {
      body: JSON.stringify({ error: { message: "busy server" } }),
      message: "Model API 503: busy server",
      status: 503,
      retryable: true,
    },
    { body: JSON.stringify({ error: "bad request" }), message: "Model API 400: bad request", status: 400, retryable: false },
  ];

  for (const mode of ["complete", "stream"] as const) {
    for (const c of cases) {
      const status = c.status ?? 400;
      stubFetch(() => new Response(c.body, { status }));
      let caught: unknown;
      try {
        if (mode === "complete") await complete(userMsg, [], { ...base, retry: { maxRetries: 0 } });
        else await collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 0 } }));
      } catch (err) {
        caught = err;
      }
      assert.ok(caught instanceof ModelError, `${mode}: ModelError for ${c.body.slice(0, 40)}`);
      assert.equal(caught.message, c.message, `${mode}: formatted message`);
      assert.equal(caught.status, status, `${mode}: status`);
      assert.equal(caught.retryable, c.retryable ?? false, `${mode}: retryable`);
    }
  }
});

// ---------- 3. terminal stream recovery ----------

test("terminal silence after finish_reason recovers the reply and cancels the reader", async () => {
  const encoder = new TextEncoder();
  let cancelled = false;
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "done" }, finish_reason: "stop" }] }])));
      },
      cancel() {
        cancelled = true;
      },
    });
    return new Response(body, { status: 200 });
  });
  const started = Date.now();
  const { text, message } = await collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 40 }));
  assert.equal(text, "done");
  assert.equal(message.content, "done");
  assert.equal(message.stopReason, "stop");
  assert.ok(Date.now() - started < 1000);
  assert.equal(cancelled, true, "reader cancelled after terminal recovery");
});

test("abrupt transport failure after finish_reason recovers without retrying", async () => {
  const encoder = new TextEncoder();
  const calls = stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "almost all" }, finish_reason: "stop" }] }])));
        setTimeout(() => {
          try {
            controller.error(new Error("socket reset"));
          } catch {
            /* stream already closed */
          }
        }, 15);
      },
    });
    return new Response(body, { status: 200 });
  });
  const { message } = await collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 500, retry: { maxRetries: 2, baseDelayMs: 1 } }));
  assert.equal(message.content, "almost all");
  assert.equal(message.stopReason, "stop");
  assert.equal(calls.length, 1);
});

test("a shorter total timeout returns a finished reply without waiting for reader cancellation", async () => {
  const encoder = new TextEncoder();
  let cancelled = false;
  let finishCancellation: (() => void) | undefined;
  stubFetch(() => new Response(new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "done" }, finish_reason: "stop" }] }])));
    },
    cancel() {
      cancelled = true;
      return new Promise<void>((resolve) => { finishCancellation = resolve; });
    },
  })));
  try {
    const { message } = await collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 5000, timeoutMs: 100 }));
    assert.equal(message.content, "done");
    assert.equal(cancelled, true);
  } finally {
    finishCancellation?.();
  }
}, 1000);

test("delayed usage chunk and [DONE] are collected during the terminal grace period", async () => {
  const encoder = new TextEncoder();
  const calls = stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "with usage" }, finish_reason: "stop" }] }])));
        setTimeout(() => {
          controller.enqueue(
            encoder.encode(sseBody([
              { choices: [], usage: { prompt_tokens: 11, completion_tokens: 7, prompt_tokens_details: { cached_tokens: 2 } } },
              "[DONE]",
            ])),
          );
          controller.close();
        }, 20);
      },
    });
    return new Response(body, { status: 200 });
  });
  const { message } = await collectStream(stream(userMsg, [], { ...base, idleTimeoutMs: 500, retry: { maxRetries: 0 } }));
  assert.equal(message.content, "with usage");
  assert.equal(message.stopReason, "stop");
  assert.deepEqual(message.usage, { input: 11, output: 7, cached: 2 });
  assert.equal(calls.length, 1);
});

test("silence before finish_reason keeps the retryable idle-timeout behavior", async () => {
  const encoder = new TextEncoder();
  const calls = stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "before" } }] }])));
      },
    });
    return new Response(body, { status: 200 });
  });
  const gen = stream(userMsg, [], { ...base, idleTimeoutMs: 35, retry: { maxRetries: 2, baseDelayMs: 1 } });
  assert.equal((await gen.next()).value, "before");
  await assert.rejects(gen.next(), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.retryable, true);
    assert.match(err.message, /idle timeout/);
    return true;
  });
  assert.equal(calls.length, 1, "text already yielded, so no retry");
});

test("caller abort during terminal grace still throws AbortError", async () => {
  const encoder = new TextEncoder();
  stubFetch(() => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "complete" }, finish_reason: "stop" }] }])));
        // keep open
      },
    });
    return new Response(body, { status: 200 });
  });
  const ac = new AbortController();
  setTimeout(() => ac.abort(), 20);
  const started = Date.now();
  await assert.rejects(
    collectStream(stream(userMsg, [], { ...base, signal: ac.signal, idleTimeoutMs: 5000 })),
    (err: Error) => err.name === "AbortError",
  );
  assert.ok(Date.now() - started < 1000);
});

test("explicit SSE error after finish_reason remains an error", async () => {
  const calls = stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { content: "visible" }, finish_reason: "stop" }] },
      { error: { type: "server_error", message: "explicit failure after finish" } },
    ]),
  );
  const gen = stream(userMsg, [], { ...base, retry: { maxRetries: 0 } });
  assert.equal((await gen.next()).value, "visible");
  await assert.rejects(gen.next(), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.message, "explicit failure after finish");
    assert.equal(err.retryable, false);
    return true;
  });
  assert.equal(calls.length, 1);
});

test("default terminal grace is bounded at 5s and further chunks cannot extend it", async () => {
  const encoder = new TextEncoder();
  const realSetTimeout = globalThis.setTimeout;
  let sawGraceDelay = false;
  let cancelled = false;
  let interval: ReturnType<typeof setInterval> | undefined;
  globalThis.setTimeout = ((fn: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => {
    if (ms !== undefined && ms >= 4000 && ms <= 5000) {
      sawGraceDelay = true;
      return realSetTimeout(fn, 80, ...args);
    }
    return realSetTimeout(fn, ms, ...args);
  }) as typeof setTimeout;
  try {
    stubFetch(() => {
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "bounded" }, finish_reason: "stop" }] }])));
          let sent = 0;
          interval = setInterval(() => {
            sent++;
            try {
              controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: {} }] }])));
              if (sent >= 40) {
                clearInterval(interval);
                controller.close();
              }
            } catch {
              if (interval) clearInterval(interval);
            }
          }, 15);
        },
        cancel() {
          cancelled = true;
          if (interval) clearInterval(interval);
        },
      });
      return new Response(body, { status: 200 });
    });
    const started = Date.now();
    const { message } = await collectStream(stream(userMsg, [], base));
    assert.equal(message.content, "bounded");
    assert.ok(sawGraceDelay, "default grace timer delay was between 4s and 5s");
    assert.ok(Date.now() - started < 400, "stream ended within the bounded grace despite later chunks");
    assert.equal(cancelled, true);
  } finally {
    if (interval) clearInterval(interval);
    globalThis.setTimeout = realSetTimeout;
  }
});

// ---------- 4. temporary SSE errors ----------

test("overloaded SSE error before text retries and succeeds; after text throws retryable without retry", async () => {
  const calls = stubFetch((_c, attempt) =>
    attempt === 1
      ? sseResponse([{ error: { type: "overloaded_error", message: "Overloaded" } }])
      : sseResponse([{ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }, "[DONE]"]),
  );
  const recovered = await collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 1, baseDelayMs: 1 } }));
  assert.equal(recovered.message.content, "ok");
  assert.equal(calls.length, 2);

  const one = stubFetch(() =>
    sseResponse([
      { choices: [{ delta: { content: "partial" } }] },
      { error: { type: "overloaded_error", message: "Overloaded" } },
    ]),
  );
  const gen = stream(userMsg, [], { ...base, retry: { maxRetries: 3, baseDelayMs: 1 } });
  assert.equal((await gen.next()).value, "partial");
  await assert.rejects(gen.next(), (err: unknown) => {
    assert.ok(err instanceof ModelError);
    assert.equal(err.message, "Overloaded");
    assert.equal(err.retryable, true);
    return true;
  });
  assert.equal(one.length, 1, "retry never happens after text was yielded");
});

test("SSE retryability recognizes numeric, symbolic, and message signals; generic server/api errors stay fatal", async () => {
  const table: Array<{ error: unknown; message: string; retryable: boolean }> = [
    { error: { code: 408, message: "timeout code" }, message: "timeout code", retryable: true },
    { error: { code: 429, message: "rate code" }, message: "rate code", retryable: true },
    { error: { status: 503, message: "status 503" }, message: "status 503", retryable: true },
    { error: { status: 400, message: "status 400" }, message: "status 400", retryable: false },
    { error: { type: "rate_limit_exceeded", message: "limit type" }, message: "limit type", retryable: true },
    { error: { code: "overloaded_error", message: "overload code" }, message: "overload code", retryable: true },
    { error: { type: "server_error", message: "generic server" }, message: "generic server", retryable: false },
    { error: { type: "api_error", message: "generic api" }, message: "generic api", retryable: false },
    { error: { type: "server_error", message: "Too many requests" }, message: "Too many requests", retryable: true },
    { error: { type: "api_error", message: "Rate limiting in effect" }, message: "Rate limiting in effect", retryable: true },
    {
      error: { type: "server_error", message: "Service temporarily unavailable" },
      message: "Service temporarily unavailable",
      retryable: true,
    },
    { error: { type: "server_error", message: "Server overloaded" }, message: "Server overloaded", retryable: true },
    { error: { type: "server_error", message: "Temporary unavailability" }, message: "Temporary unavailability", retryable: true },
    { error: { type: "server_error", message: "Temporarily available" }, message: "Temporarily available", retryable: false },
    { error: "overloaded upstream", message: "overloaded upstream", retryable: true },
    { error: "bad request", message: "bad request", retryable: false },
  ];
  for (const row of table) {
    const calls = stubFetch(() => sseResponse([{ error: row.error }]));
    let caught: unknown;
    try {
      await collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 0 } }));
    } catch (err) {
      caught = err;
    }
    assert.ok(caught instanceof ModelError, `ModelError for ${row.message}`);
    assert.equal(caught.message, row.message, `message preserved: ${row.message}`);
    assert.equal(caught.retryable, row.retryable, `retryable: ${row.message}`);
    assert.equal(calls.length, 1);
  }
});

test("malformed or unreadable tool-argument SSE errors stay nonretryable despite generic/numeric markers", async () => {
  const cases: unknown[] = [
    { type: "server_error", code: "server_error", message: "Malformed tool arguments: invalid JSON" },
    { status: 500, type: "api_error", message: "Unreadable tool arguments for call c1" },
  ];
  for (const error of cases) {
    const message = (error as { message: string }).message;
    const calls = stubFetch(() => sseResponse([{ error }]));
    await assert.rejects(collectStream(stream(userMsg, [], { ...base, retry: { maxRetries: 2, baseDelayMs: 1 } })), (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.equal(err.message, message);
      assert.equal(err.retryable, false);
      return true;
    });
    assert.equal(calls.length, 1);
  }
});

// ---------- 5. toolName / isError metadata ----------

test("committed tool messages carry toolName and isError across outcomes and omit them from wire", async () => {
  const echo: Tool = {
    def: toolDef("echo"),
    async run(args) {
      return `echo: ${args.text ?? ""}`;
    },
  };
  const soft: Tool = {
    def: toolDef("soft"),
    async run() {
      return { text: "soft failed", isError: true } satisfies ToolOutput;
    },
  };
  const boom: Tool = {
    def: toolDef("boom"),
    async run() {
      throw new Error("kaboom");
    },
  };
  const truncated: AssistantMessage = {
    role: "assistant",
    content: null,
    stopReason: "length",
    rawStopReason: "length",
    toolCalls: [{ id: "cut1", name: "echo", args: '{"text":"cut"}' }],
  };
  const batchReply: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "ok1", name: "echo", args: '{"text":"yes"}' },
      { id: "soft1", name: "soft", args: "{}" },
      { id: "throw1", name: "boom", args: "{}" },
      { id: "miss1", name: "ghost", args: "{}" },
      { id: "bad1", name: "echo", args: "{oops" },
    ],
  };
  const s = scripted(truncated, batchReply, say("final"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(history, [echo, soft, boom], { call: fromComplete(s.fn) }));

  const toolMsgs = history.filter((m): m is Extract<Message, { role: "tool" }> => m.role === "tool");
  assert.deepEqual(
    toolMsgs.map((m) => [m.toolCallId, m.toolName, m.isError]),
    [
      ["cut1", "echo", true],
      ["ok1", "echo", false],
      ["soft1", "soft", true],
      ["throw1", "boom", true],
      ["miss1", "ghost", true],
      ["bad1", "echo", true],
    ],
  );
  const byId = new Map(toolMsgs.map((m) => [m.toolCallId, m]));
  assert.match(byId.get("cut1")!.content, /truncated/);
  assert.equal(byId.get("ok1")!.content, "echo: yes");
  assert.equal(byId.get("soft1")!.content, "soft failed");
  assert.match(byId.get("throw1")!.content, /kaboom/);
  assert.match(byId.get("miss1")!.content, /unknown tool/);
  assert.match(byId.get("bad1")!.content, /invalid JSON/);

  const wireTools = history.map(toWire).filter((m): m is Record<string, unknown> => m !== null && m.role === "tool");
  assert.equal(wireTools.length, 6);
  for (const wire of wireTools) {
    assert.equal("toolName" in wire, false);
    assert.equal("isError" in wire, false);
    assert.equal("summary" in wire, false);
  }

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "baton-meta-"));
  const file = path.join(dir, "session.json");
  await saveSession(file, history);
  const loaded = (await loadSession(file))!;
  assert.deepEqual(loaded, history);
  const loadedTools = loaded.filter((m): m is Extract<Message, { role: "tool" }> => m.role === "tool");
  assert.ok(loadedTools.every((m) => typeof m.toolName === "string" && typeof m.isError === "boolean"));

  const rebuilt = fromWire(structuredClone(loaded));
  assert.deepEqual(rebuilt, history);
  const oldWire = fromWire([{ role: "tool", tool_call_id: "old", content: "legacy" }]);
  assert.equal(oldWire[0].role === "tool" && oldWire[0].toolName, undefined);
  assert.equal(oldWire[0].role === "tool" && oldWire[0].isError, undefined);

  const oldFile = path.join(dir, "old-session.json");
  await fs.writeFile(
    oldFile,
    JSON.stringify({ version: 1, messages: [{ role: "user", content: "hi" }, { role: "tool", toolCallId: "c1", content: "old result" }] }),
    "utf8",
  );
  const oldLoaded = (await loadSession(oldFile))!;
  assert.deepEqual(oldLoaded, [{ role: "user", content: "hi" }, { role: "tool", toolCallId: "c1", content: "old result" }]);
});

test("budget-refused tool messages also carry toolName and isError", async () => {
  const echo: Tool = {
    def: toolDef("echo"),
    async run(args) {
      return `echo: ${args.text ?? ""}`;
    },
  };
  const batchReply: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "a", name: "echo", args: '{"text":"1"}' },
      { id: "b", name: "echo", args: '{"text":"2"}' },
    ],
  };
  const s = scripted(batchReply, say("synthesized"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(history, [echo], { call: fromComplete(s.fn), maxToolCalls: 1 }));
  const toolMsgs = history.filter((m) => m.role === "tool");
  assert.deepEqual(
    toolMsgs.map((m) => (m.role === "tool" ? [m.toolCallId, m.toolName, m.isError] : [])),
    [
      ["a", "echo", false],
      ["b", "echo", true],
    ],
  );
});

// ---------- 6. resuming a failed turn on the same history ----------

test("streamed turn that throws after a text delta resumes on identical history without a new user message", async () => {
  const encoder = new TextEncoder();
  const requestBodies: string[] = [];
  const calls = stubFetch((captured, attempt) => {
    requestBodies.push(JSON.stringify(captured.body.messages));
    if (attempt === 1) {
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(sseBody([{ choices: [{ delta: { content: "partial" } }] }])));
          controller.close();
        },
      });
      return new Response(body, { status: 200 });
    }
    return sseResponse([{ choices: [{ delta: { content: "done" }, finish_reason: "stop" }] }, "[DONE]"]);
  });
  const call: ModelCall = (messages, tools, opts) =>
    stream(messages, tools, { ...base, retry: { maxRetries: 1, baseDelayMs: 0 }, ...opts });

  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const deltas: string[] = [];
  await assert.rejects(
    async () => {
      for await (const ev of turn(history, [], { call })) {
        if (ev.kind === "delta") deltas.push(ev.text);
      }
    },
    (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.equal(err.retryable, true);
      return true;
    },
  );
  assert.equal(deltas.join(""), "partial");
  assert.equal(calls.length, 1, "no automatic retry after partial text");
  assert.deepEqual(history.map((m) => m.role), ["system", "user"], "partial reply was not added to history");

  const events = await collect(turn(history, [], { call }));
  assert.equal((events.at(-1) as { text: string }).text, "done");
  assert.equal(calls.length, 2);
  assert.equal(requestBodies.length, 2);
  assert.equal(requestBodies[0], requestBodies[1], "wire messages identical across retry requests");
  const assistantMsgs = history.filter((m) => m.role === "assistant");
  assert.equal(assistantMsgs.length, 1);
  assert.equal(assistantMsgs[0].role === "assistant" && assistantMsgs[0].content, "done");
});

test("failed model call after a completed tool batch resumes on identical wire messages", async () => {
  const requestBodies: string[] = [];
  const calls = stubFetch((captured, attempt) => {
    requestBodies.push(JSON.stringify(captured.body.messages));
    if (attempt === 1) {
      return sseResponse([
        {
          choices: [{
            delta: { tool_calls: [{ index: 0, id: "t1", function: { name: "echo", arguments: '{"text":"batch"}' } }] },
          }],
        },
        { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
        "[DONE]",
      ]);
    }
    if (attempt === 2) {
      return new Response(JSON.stringify({ error: { message: "temporary outage" } }), { status: 503 });
    }
    return sseResponse([{ choices: [{ delta: { content: "after tools" }, finish_reason: "stop" }] }, "[DONE]"]);
  });
  const echo: Tool = {
    def: toolDef("echo"),
    async run(args) {
      return `echo: ${args.text}`;
    },
  };
  const call: ModelCall = (messages, tools, opts) =>
    stream(messages, tools, { ...base, retry: { maxRetries: 0 }, ...opts });
  const history: Message[] = [sys(), { role: "user", content: "go" }];

  await assert.rejects(
    async () => {
      for await (const _ev of turn(history, [echo], { call })) {
        /* consume */
      }
    },
    (err: unknown) => {
      assert.ok(err instanceof ModelError);
      assert.equal(err.status, 503);
      assert.equal(err.retryable, true);
      return true;
    },
  );
  assert.deepEqual(history.map((m) => m.role), ["system", "user", "assistant", "tool"]);
  const toolMsg = history.find((m) => m.role === "tool");
  assert.ok(toolMsg && toolMsg.role === "tool" && toolMsg.toolName === "echo" && toolMsg.isError === false);
  assert.equal(calls.length, 2);

  const events = await collect(turn(history, [echo], { call }));
  assert.equal((events.at(-1) as { text: string }).text, "after tools");
  assert.equal(calls.length, 3);
  assert.equal(requestBodies[1], requestBodies[2], "retry sends the same history as the failed request");
  assert.deepEqual(history.map((m) => m.role), ["system", "user", "assistant", "tool", "assistant"]);
});
