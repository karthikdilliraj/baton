// v0.3 loop tests: length refusal, ToolContext/ToolOutput, IDs/flags,
// message/result events, message hooks, validation, and budget synthesis.
import assert from "node:assert/strict";
import { test } from "bun:test";
import { makeDelegateTool, newContext, type AgentSpec } from "../src/agent.ts";
import type { AssistantMessage, CompleteFn, Message, ToolDef } from "../src/llm.ts";
import {
  fromComplete,
  turn,
  type AnyTool,
  type Event,
  type Tool,
  type ToolOutput,
} from "../src/loop.ts";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const say = (text: string, usage?: { input: number; output: number; cached: number }): AssistantMessage => ({
  role: "assistant",
  content: text,
  ...(usage ? { usage } : {}),
});
const call = (id: string, name: string, args: Record<string, unknown> = {}): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: [{ id, name, args: JSON.stringify(args) }],
});
const batch = (...calls: Array<{ id: string; name: string; args: Record<string, unknown> }>): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: calls.map((c) => ({ id: c.id, name: c.name, args: JSON.stringify(c.args) })),
});

function script(...replies: AssistantMessage[]) {
  const queue = [...replies];
  const calls: Message[][] = [];
  const toolDefs: ToolDef[][] = [];
  const fn: CompleteFn = async (messages, tools = []) => {
    calls.push(structuredClone(messages));
    toolDefs.push(structuredClone(tools));
    const next = queue.shift();
    if (!next) throw new Error("script exhausted");
    return next;
  };
  return { fn, calls, toolDefs };
}

const sys = (): Message => ({ role: "system", content: "sys" });

async function collect(gen: AsyncGenerator<Event>): Promise<Event[]> {
  const out: Event[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

const echo: Tool = {
  def: { name: "echo", description: "", parameters: { type: "object", properties: { text: { type: "string" } } } },
  async run(args) {
    return `echo: ${args.text}`;
  },
};

// ---------- 5. truncated reply refuses tools ----------

test("stopReason length refuses every tool call, flags them, and continues with valid history", async () => {
  let runs = 0;
  const countingEcho: Tool = {
    ...echo,
    async run(args) {
      runs++;
      return `echo: ${args.text}`;
    },
  };
  const truncated: AssistantMessage = {
    role: "assistant",
    content: null,
    stopReason: "length",
    rawStopReason: "length",
    toolCalls: [
      { id: "t1", name: "echo", args: '{"text":"one"}' },
      { id: "t2", name: "echo", args: '{"text":"two"}' },
    ],
  };
  const s = script(truncated, say("resent complete"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [countingEcho], { call: fromComplete(s.fn) }));

  assert.equal(runs, 0, "no truncated tool call runs");
  const results = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  assert.equal(results.length, 2);
  assert.deepEqual(results.map((r) => r.callId), ["t1", "t2"]);
  assert.ok(results.every((r) => r.isError));
  assert.ok(results.every((r) => /length/.test(r.output) && /resend the complete tool call/i.test(r.output)));
  const calls = events.filter((e): e is Extract<Event, { kind: "call" }> => e.kind === "call");
  assert.deepEqual(calls.map((c) => c.callId), ["t1", "t2"]);

  assert.equal((events.at(-1) as { text: string }).text, "resent complete");
  assert.equal(s.calls.length, 2);
  const toolMsgs = history.filter((m) => m.role === "tool");
  assert.deepEqual(toolMsgs.map((m) => (m.role === "tool" ? m.toolCallId : "")), ["t1", "t2"]);
  const assistant = history.find((m) => m.role === "assistant" && m.toolCalls?.length);
  assert.deepEqual(assistant?.role === "assistant" ? assistant.toolCalls?.map((c) => c.id) : [], ["t1", "t2"]);
});

// ---------- 6. ToolContext, ToolOutput, IDs, flags, abort, details ----------

test("ToolOutput text goes to model, details stay event-only, and ctx carries callId/signal", async () => {
  const seenCtx: Array<{ callId: string; signal?: AbortSignal }> = [];
  const detailed: Tool = {
    def: { name: "detailed", description: "", parameters: { type: "object", properties: {} } },
    async run(_args, ctx) {
      seenCtx.push({ callId: ctx!.callId, signal: ctx!.signal });
      return { text: "model text", isError: false, details: { secret: "event-only", count: 7 } } satisfies ToolOutput;
    },
  };
  const ac = new AbortController();
  const s = script(call("c1", "detailed"), say("done"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [detailed], { call: fromComplete(s.fn), signal: ac.signal }));
  assert.equal(seenCtx.length, 1);
  assert.equal(seenCtx[0].callId, "c1");
  assert.equal(seenCtx[0].signal, ac.signal);

  const result = events.find((e): e is Extract<Event, { kind: "result" }> => e.kind === "result")!;
  assert.equal(result.callId, "c1");
  assert.equal(result.output, "model text");
  assert.equal(result.isError, false);
  assert.deepEqual(result.details, { secret: "event-only", count: 7 });

  const toolMsg = s.calls[1].find((m) => m.role === "tool")!;
  assert.equal(toolMsg.role === "tool" && toolMsg.content, "model text");
  assert.equal(JSON.stringify(s.calls[1]).includes("event-only"), false);
});

test("cooperative abort: tool observes signal and remaining turn stops interrupted", async () => {
  const ac = new AbortController();
  let received: { callId: string; signal?: AbortSignal } | undefined;
  const waiter: Tool = {
    def: { name: "wait", description: "", parameters: { type: "object", properties: {} } },
    async run(_args, ctx) {
      received = { callId: ctx!.callId, signal: ctx!.signal };
      setTimeout(() => ac.abort(), 15);
      await new Promise<void>((resolve) => ctx!.signal!.addEventListener("abort", () => resolve(), { once: true }));
      return { text: "stopped cooperatively", isError: true };
    },
  };
  const s = script(call("w1", "wait"), say("never"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [waiter], { call: fromComplete(s.fn), signal: ac.signal }));
  assert.equal(received?.callId, "w1");
  assert.equal(received?.signal, ac.signal);
  const result = events.find((e): e is Extract<Event, { kind: "result" }> => e.kind === "result")!;
  assert.equal(result.output, "stopped cooperatively");
  assert.equal(result.isError, true);
  assert.equal((events.at(-1) as { text: string }).text, "(interrupted)");
  assert.equal(s.calls.length, 1);
  const toolMsg = history.find((m) => m.role === "tool");
  assert.ok(toolMsg && toolMsg.role === "tool" && toolMsg.toolCallId === "w1");
});

test("failure flags: throws, invalid JSON, invalid shape, unknown tools, refused calls", async () => {
  const boom: Tool = {
    def: { name: "boom", description: "", parameters: { type: "object", properties: {} } },
    async run() {
      throw new Error("kaboom");
    },
  };
  const reply: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "badjson", name: "echo", args: "{oops" },
      { id: "badshape", name: "echo", args: "[1,2]" },
      { id: "ghost", name: "missing", args: "{}" },
      { id: "throws", name: "boom", args: "{}" },
      { id: "good", name: "echo", args: '{"text":"ok"}' },
    ],
  };
  const s = script(reply, say("done"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo, boom], { call: fromComplete(s.fn) }));
  const results = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  const byId = new Map(results.map((r) => [r.callId, r]));
  for (const id of ["badjson", "badshape", "ghost", "throws"]) {
    assert.equal(byId.get(id)?.isError, true, `${id} flagged`);
  }
  assert.match(byId.get("badjson")!.output, /invalid JSON/);
  assert.match(byId.get("badshape")!.output, /JSON object/);
  assert.match(byId.get("ghost")!.output, /unknown tool/);
  assert.match(byId.get("throws")!.output, /kaboom/);
  assert.equal(byId.get("good")!.isError, false);
  assert.equal(byId.get("good")!.output, "echo: ok");

  const refused = script(call("r1", "echo", { text: "x" }), say("done"));
  const h2: Message[] = [sys(), { role: "user", content: "go" }];
  const e2 = await collect(turn(h2, [echo], { call: fromComplete(refused.fn), maxToolCalls: 0 }));
  const refusal = e2.find((e): e is Extract<Event, { kind: "result" }> => e.kind === "result")!;
  assert.equal(refusal.isError, true);
  assert.match(refusal.output, /budget/);
});

test("provider IDs are preserved and duplications/missing IDs are uniquified across call, result, and history", async () => {
  const reply: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "a", name: "echo", args: '{"text":"1"}' },
      { id: "a", name: "echo", args: '{"text":"2"}' },
      { id: "a_2", name: "echo", args: '{"text":"3"}' },
      { id: "call_1", name: "echo", args: '{"text":"4"}' },
      { id: "", name: "echo", args: '{"text":"5"}' },
    ],
  };
  const s = script(reply, say("done"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo], { call: fromComplete(s.fn) }));
  const callEvents = events.filter((e): e is Extract<Event, { kind: "call" }> => e.kind === "call");
  const resultEvents = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  const ids = callEvents.map((c) => c.callId);
  assert.deepEqual(ids, ["a", "a_3", "a_2", "call_1", "call_2"]);
  assert.equal(new Set(ids).size, ids.length);
  assert.deepEqual(resultEvents.map((r) => r.callId).sort(), [...ids].sort());

  const assistant = history.find((m) => m.role === "assistant" && m.toolCalls?.length)!;
  assert.deepEqual(assistant.role === "assistant" ? assistant.toolCalls?.map((c) => c.id) : [], ids);
  const toolMsgs = history.filter((m) => m.role === "tool");
  assert.deepEqual(
    toolMsgs.map((m) => (m.role === "tool" ? [m.toolCallId, m.content] : [])),
    ids.map((id, i) => [id, `echo: ${i + 1}`]),
  );

  const messageEvent = events.find((e): e is Extract<Event, { kind: "message" }> => e.kind === "message")!;
  assert.deepEqual(messageEvent.message.toolCalls?.map((c) => c.id), ids);
});

// ---------- 7. prepareMessages ----------

test("prepareMessages is used for every request, skips built-in trimming, and keeps history intact", async () => {
  const big = "x".repeat(5000);
  const history: Message[] = [
    sys(),
    { role: "user", content: "old" },
    { role: "assistant", content: null, toolCalls: [{ id: "old1", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "old1", content: big, summary: "old summary" },
    { role: "assistant", content: "old done" },
    { role: "user", content: "new" },
  ];
  const s = script(say("ok"));
  let hookCalls = 0;
  const events = await collect(
    turn(history, [echo], {
      call: fromComplete(s.fn),
      prepareMessages: async (h) => {
        hookCalls++;
        return h.map((m) => (m.role === "tool" && m.toolCallId === "old1" ? { ...m, content: "HOOKED" } : m));
      },
    }),
  );
  assert.equal(hookCalls, 1);
  assert.equal((events.at(-1) as { text: string }).text, "ok");
  const sentOld = s.calls[0][3];
  assert.ok(sentOld.role === "tool" && sentOld.content === "HOOKED");
  const historyOld = history[3];
  assert.ok(historyOld.role === "tool" && historyOld.content === big, "history not mutated by built-in trim");

  const s2 = script(say("default trimmed"));
  const history2: Message[] = [
    sys(),
    { role: "user", content: "old" },
    { role: "assistant", content: null, toolCalls: [{ id: "old1", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "old1", content: big, summary: "old summary" },
    { role: "assistant", content: "old done" },
    { role: "user", content: "new" },
  ];
  await collect(turn(history2, [echo], { call: fromComplete(s2.fn) }));
  const historyOld2 = history2[3];
  assert.ok(historyOld2.role === "tool" && historyOld2.content.startsWith("old summary"));
  assert.ok(historyOld2.role === "tool" && historyOld2.content.length < 200);
});

test("prepareMessages also runs on the final synthesis request", async () => {
  const s = script(call("c1", "echo", { text: "x" }), say("synthesized"));
  const seenRequestCounts: number[] = [];
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(
    turn(history, [echo], {
      call: fromComplete(s.fn),
      maxToolCalls: 1,
      prepareMessages: (h) => {
        seenRequestCounts.push(h.length);
        return h.map((m) => (m.role === "tool" ? { ...m, content: `prepared:${m.content}` } : m));
      },
    }),
  );
  assert.equal(seenRequestCounts.length, 2);
  const synthTool = s.calls[1].find((m) => m.role === "tool")!;
  assert.equal(synthTool.role === "tool" && synthTool.content, "prepared:echo: x");
  assert.ok((events.at(-1) as { text: string }).text === "synthesized");
});

// ---------- 11. events: message, result finish order, ordered history ----------

test("message event is emitted for every model reply before tools; parallel results stream as they finish", async () => {
  const delay: Tool = {
    def: { name: "delay", description: "", parameters: { type: "object", properties: { label: { type: "string" }, ms: { type: "number" } } } },
    async run(args) {
      await sleep(Number(args.ms ?? 0));
      return `done:${args.label}`;
    },
  };
  const reply = batch(
    { id: "slow", name: "delay", args: { label: "first", ms: 90 } },
    { id: "fast", name: "delay", args: { label: "second", ms: 5 } },
    { id: "mid", name: "delay", args: { label: "third", ms: 40 } },
  );
  const s = script(reply, say("final"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [delay], { call: fromComplete(s.fn) }));
  const kinds = events.map((e) => e.kind);
  const firstMessage = kinds.indexOf("message");
  const firstCall = kinds.indexOf("call");
  const firstResult = kinds.indexOf("result");
  assert.ok(firstMessage >= 0 && firstMessage < firstCall && firstMessage < firstResult);
  const messages = events.filter((e): e is Extract<Event, { kind: "message" }> => e.kind === "message");
  assert.equal(messages.length, 2);
  assert.deepEqual(messages[0].message, reply);
  assert.equal(messages[1].message.content, "final");

  const results = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  assert.deepEqual(results.map((r) => r.callId), ["fast", "mid", "slow"]);
  assert.deepEqual(results.map((r) => r.output), ["done:second", "done:third", "done:first"]);
  const historyTools = history.filter((m) => m.role === "tool");
  assert.deepEqual(
    historyTools.map((m) => (m.role === "tool" ? [m.toolCallId, m.content] : [])),
    [
      ["slow", "done:first"],
      ["fast", "done:second"],
      ["mid", "done:third"],
    ],
  );
});

test("overlapping parallel tools do not reject unhandled or reorder history", async () => {
  const flaky: Tool = {
    def: { name: "flaky", description: "", parameters: { type: "object", properties: {} } },
    async run(args) {
      await sleep(Number(args.ms ?? 0));
      if (args.fail) throw new Error("overlap failure");
      return `ok:${args.tag}`;
    },
  };
  const reply = batch(
    { id: "one", name: "flaky", args: { ms: 20, fail: true } },
    { id: "two", name: "flaky", args: { ms: 60, tag: "two" } },
  );
  const s = script(reply, say("recovered"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [flaky], { call: fromComplete(s.fn) }));
  const results = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  assert.deepEqual(results.map((r) => [r.callId, r.isError]), [["one", true], ["two", false]]);
  const toolMsgs = history.filter((m) => m.role === "tool");
  assert.deepEqual(
    toolMsgs.map((m) => (m.role === "tool" ? [m.toolCallId, m.content] : [])),
    [
      ["one", "Error: overlap failure"],
      ["two", "ok:two"],
    ],
  );
});

test("sequential mode yields each result before starting the next tool", async () => {
  const started: string[] = [];
  const mk = (name: string): Tool => ({
    def: { name, description: "", parameters: { type: "object", properties: {} } },
    sequential: true,
    async run() {
      started.push(name);
      return name;
    },
  });
  const s = script(batch({ id: "a", name: "t1", args: {} }, { id: "b", name: "t2", args: {} }), say("final"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const gen = turn(history, [mk("t1"), mk("t2")], { call: fromComplete(s.fn) });
  const seen: Event[] = [];
  for (;;) {
    const { value, done } = await gen.next();
    if (done) break;
    seen.push(value);
    if (value.kind === "result" && value.callId === "a") {
      assert.deepEqual(started, ["t1"], "second sequential tool has not started yet");
    }
  }
  assert.deepEqual(seen.filter((e) => e.kind === "result").map((e) => (e as { callId: string }).callId), ["a", "b"]);
});

// ---------- 12. validateArgs ----------

test("validateArgs normalizes args for dispatch, events, and parallel veto; errors prevent run", async () => {
  const tracker = { active: 0, max: 0 };
  const seen: Record<string, unknown>[] = [];
  const normalized: Tool = {
    def: { name: "norm", description: "", parameters: { type: "object", properties: {} } },
    canParallel: (args) => args.safe === true,
    async run(args) {
      seen.push(args);
      tracker.active++;
      tracker.max = Math.max(tracker.max, tracker.active);
      await sleep(30);
      tracker.active--;
      return `got:${args.text}`;
    },
  };
  const s = script(
    batch(
      { id: "n1", name: "norm", args: { text: "  a  " } },
      { id: "n2", name: "norm", args: { text: "  b  " } },
    ),
    say("done"),
  );
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(
    turn(history, [normalized], {
      call: fromComplete(s.fn),
      validateArgs: (_tool, args) => {
        const text = String(args.text ?? "");
        if (text.includes("bad")) throw new Error("bad value rejected");
        return { ...args, text: text.trim().toUpperCase(), safe: true };
      },
    }),
  );
  assert.equal(tracker.max, 2, "normalized args made canParallel return true");
  assert.deepEqual(seen, [
    { text: "A", safe: true },
    { text: "B", safe: true },
  ]);
  const calls = events.filter((e): e is Extract<Event, { kind: "call" }> => e.kind === "call");
  assert.deepEqual(calls.map((c) => c.args), [
    { text: "A", safe: true },
    { text: "B", safe: true },
  ]);
  const results = events.filter((e): e is Extract<Event, { kind: "result" }> => e.kind === "result");
  assert.deepEqual(results.map((r) => r.output), ["got:A", "got:B"]);

  let badRuns = 0;
  const guarded: Tool = {
    def: { name: "guarded", description: "", parameters: { type: "object", properties: {} } },
    async run() {
      badRuns++;
      return "should not run";
    },
  };
  const s2 = script(call("g1", "guarded", { value: "bad" }), say("done"));
  const h2: Message[] = [sys(), { role: "user", content: "go" }];
  const e2 = await collect(
    turn(h2, [guarded], {
      call: fromComplete(s2.fn),
      validateArgs: (_tool, args) => {
        if (args.value === "bad") throw new Error("bad value rejected");
        return args;
      },
    }),
  );
  assert.equal(badRuns, 0);
  const bad = e2.find((e): e is Extract<Event, { kind: "result" }> => e.kind === "result")!;
  assert.equal(bad.isError, true);
  assert.match(bad.output, /bad value rejected/);
  const toolMsg = h2.find((m) => m.role === "tool")!;
  assert.match(toolMsg.role === "tool" ? toolMsg.content : "", /bad value rejected/);
});

// ---------- 13. tool-budget synthesis ----------

test("maxToolCalls cap=1 gets one tool-free synthesis call; its tool calls never run and stay out of history", async () => {
  let runs = 0;
  const counting: Tool = {
    ...echo,
    async run(args) {
      runs++;
      return `echo: ${args.text}`;
    },
  };
  const synthReply: AssistantMessage = {
    role: "assistant",
    content: "final answer from synthesis",
    usage: { input: 3, output: 4, cached: 1 },
    toolCalls: [{ id: "ignored", name: "echo", args: '{"text":"never"}' }],
  };
  const s = script(call("c1", "echo", { text: "once" }), synthReply);
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [counting], { call: fromComplete(s.fn), maxToolCalls: 1 }));

  assert.equal(runs, 1, "synthesized tool call is never executed");
  assert.equal(s.calls.length, 2);
  assert.equal(s.toolDefs[0].length, 1);
  assert.equal(s.toolDefs[1].length, 0, "synthesis request is tool-free");
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.equal(done.text, "final answer from synthesis");
  assert.deepEqual(done.exhaustedBudget, { kind: "tool_calls", limit: 1 });
  const usage = events.find((e): e is Extract<Event, { kind: "usage" }> => e.kind === "usage");
  assert.deepEqual(usage?.usage, { input: 3, output: 4, cached: 1 });
  const messages = events.filter((e): e is Extract<Event, { kind: "message" }> => e.kind === "message");
  assert.equal(messages.length, 2);
  assert.equal(messages[1].message.content, "final answer from synthesis");
  assert.equal(messages[1].message.toolCalls?.[0]?.id, "ignored");

  assert.deepEqual(history.map((m) => m.role), ["system", "user", "assistant", "tool", "assistant"]);
  const finalMsg = history.at(-1)!;
  assert.ok(finalMsg.role === "assistant");
  assert.equal(finalMsg.content, "final answer from synthesis");
  assert.equal(finalMsg.toolCalls, undefined);
  assert.deepEqual(finalMsg.usage, { input: 3, output: 4, cached: 1 });
  assert.equal(history.filter((m) => m.role === "tool").length, 1);
});

test("shared model budget prevents the extra synthesis dispatch", async () => {
  const { createModelBudget } = await import("../src/loop.ts");
  const budget = createModelBudget(1);
  let runs = 0;
  const counting: Tool = {
    ...echo,
    async run(args) {
      runs++;
      return `echo: ${args.text}`;
    },
  };
  const s = script(call("c1", "echo", { text: "once" }), say("should never dispatch"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(
    turn(history, [counting], { call: fromComplete(s.fn), maxToolCalls: 1, modelBudget: budget }),
  );
  assert.equal(runs, 1);
  assert.equal(s.calls.length, 1, "extra synthesis request was not dispatched");
  assert.equal(budget.used, 1);
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.deepEqual(done.exhaustedBudget, { kind: "model_calls", limit: 1 });
  assert.match(done.text, /model-call budget of 1 exhausted/);
  assert.deepEqual(history.map((m) => m.role), ["system", "user", "assistant", "tool"]);
});

test("abort during message preparation prevents dispatch and preserves the model budget", async () => {
  const { createModelBudget } = await import("../src/loop.ts");
  const budget = createModelBudget(1);
  const abort = new AbortController();
  const s = script(say("should never dispatch"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [], {
    call: fromComplete(s.fn), signal: abort.signal, modelBudget: budget,
    async prepareMessages(messages) {
      abort.abort();
      return [...messages];
    },
  }));
  assert.equal(s.calls.length, 0);
  assert.equal(budget.used, 0);
  assert.deepEqual(events.at(-1), { kind: "done", text: "(interrupted)" });
});

test("maxSteps/maxToolCalls Infinity and maxNudges 0 are supported", async () => {
  const s1 = script(say("I will now read the file."));
  const h1: Message[] = [sys(), { role: "user", content: "go" }];
  const e1 = await collect(turn(h1, [echo], { call: fromComplete(s1.fn), maxNudges: 0 }));
  assert.equal(s1.calls.length, 1);
  assert.equal((e1.at(-1) as { text: string }).text, "I will now read the file.");

  const s2 = script(call("c1", "echo", { text: "x" }), say("done"));
  const h2: Message[] = [sys(), { role: "user", content: "go" }];
  const e2 = await collect(turn(h2, [echo], { call: fromComplete(s2.fn), maxSteps: Infinity, maxToolCalls: Infinity }));
  assert.equal((e2.at(-1) as { text: string }).text, "done");
  assert.equal(s2.calls.length, 2);
  const done = e2.at(-1);
  assert.ok(done?.kind === "done" && done.exhaustedBudget === undefined);
});

test("delegated worker tools receive the parent signal and callId through wrappers", async () => {
  const ac = new AbortController();
  const seen: Array<{ callId: string; signal?: AbortSignal }> = [];
  const worker: AgentSpec = {
    name: "worker",
    description: "worker",
    systemPrompt: "worker",
    tools: [{
      def: { name: "probe", description: "", parameters: { type: "object", properties: {} } },
      async run(_args, ctx) {
        seen.push({ callId: ctx!.callId, signal: ctx!.signal });
        return "probed";
      },
    }],
    model: fromComplete(script(call("p1", "probe"), say("worker done")).fn),
  };
  const registry = new Map([[worker.name, worker]]);
  const delegate = makeDelegateTool(registry, newContext());
  const parent = script(call("d1", "delegate_task", { agent: "worker", task: "go" }), say("parent done"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [delegate], { call: fromComplete(parent.fn), signal: ac.signal }));
  assert.equal((events.at(-1) as { text: string }).text, "parent done");
  assert.equal(seen.length, 1);
  assert.equal(seen[0].callId, "p1");
  assert.equal(seen[0].signal, ac.signal);
});

test("legacy one-arg tools and direct callers keep working", async () => {
  const direct = await echo.run({ text: "direct" });
  assert.equal(direct, "echo: direct");
  const s = script(call("c1", "echo", { text: "via loop" }), say("ok"));
  const events = await collect(turn([sys(), { role: "user", content: "go" }], [echo as AnyTool], { call: fromComplete(s.fn) }));
  assert.equal((events.at(-1) as { text: string }).text, "ok");
});
