// v0.2 loop tests: tool-call budget, nudges, summaries, parallel-by-default,
// cancellation, usage events.
import assert from "node:assert/strict";
import { test } from "bun:test";
import type { AssistantMessage, CompleteFn, Message } from "../src/llm.ts";
import { fromComplete, turn, type Event, type Tool } from "../src/loop.ts";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const say = (text: string, usage?: { input: number; output: number; cached: number }): AssistantMessage => ({ role: "assistant", content: text, usage });
const call = (id: string, name: string, args: Record<string, unknown> = {}): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: [{ id, name, args: JSON.stringify(args) }],
});

function script(...replies: AssistantMessage[]) {
  const queue = [...replies];
  const calls: Message[][] = [];
  const fn: CompleteFn = async (messages) => {
    calls.push(structuredClone(messages));
    const next = queue.shift();
    if (!next) throw new Error("script exhausted");
    return next;
  };
  return { fn, calls };
}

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

const sys = (): Message => ({ role: "system", content: "sys" });

test("tool-call budget: refuse past the limit, answer every call, synthesize once", async () => {
  const s = script(
    { role: "assistant", content: null, toolCalls: [
      { id: "a", name: "echo", args: '{"text":"1"}' },
      { id: "b", name: "echo", args: '{"text":"2"}' },
      { id: "c", name: "echo", args: '{"text":"3"}' },
    ] },
    say("final synthesis"),
  );
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo], { maxToolCalls: 2, call: fromComplete(s.fn) }));

  const results = events.filter((e) => e.kind === "result") as Array<{ callId: string; output: string; isError: boolean }>;
  assert.equal(results.length, 3); // every call answered → history stays valid
  const byId = new Map(results.map((r) => [r.callId, r]));
  assert.equal(byId.get("a")!.output, "echo: 1");
  assert.equal(byId.get("b")!.output, "echo: 2");
  assert.match(byId.get("c")!.output, /budget/);
  assert.equal(byId.get("c")!.isError, true);
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.equal(done.text, "final synthesis");
  assert.deepEqual(done.exhaustedBudget, { kind: "tool_calls", limit: 2 });
  const toolMsgs = history.filter((m) => m.role === "tool");
  assert.equal(toolMsgs.length, 3);
  assert.deepEqual(toolMsgs.map((m) => m.role === "tool" ? m.content : ""), ["echo: 1", "echo: 2", results.find((r) => r.callId === "c")!.output]);
  assert.equal(s.calls.length, 2); // tool batch + one tool-free synthesis call
});

test("nudge: announced step without a tool call gets pushed to act", async () => {
  const s = script(say("I will now read the file."), say("The file says hi."));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo], { call: fromComplete(s.fn) }));
  assert.equal((events.at(-1) as { text: string }).text, "The file says hi.");
  assert.equal(s.calls.length, 2);
  assert.ok(history.some((m) => m.role === "user" && m.content.includes("made no tool call")));
});

test("no nudge for a normal final answer; nudges are capped", async () => {
  const s1 = script(say("The answer is 42."));
  const h1: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(h1, [echo], { call: fromComplete(s1.fn) }));
  assert.equal(s1.calls.length, 1);

  const s2 = script(say("I will check now."), say("Let me fetch the data."), say("ok final"));
  const h2: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(h2, [echo], { maxNudges: 2, call: fromComplete(s2.fn) }));
  assert.equal(s2.calls.length, 3);
  assert.equal((events.at(-1) as { text: string }).text, "ok final");
});

test("old tool results are replaced by their one-line summary", async () => {
  const big = "x".repeat(5000);
  const history: Message[] = [
    sys(),
    { role: "user", content: "old" },
    { role: "assistant", content: null, toolCalls: [{ id: "c1", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "c1", content: big, summary: "read 5000 chars of x" },
    { role: "assistant", content: "old done" },
    { role: "user", content: "new" },
  ];
  const s = script(say("ok"));
  await collect(turn(history, [echo], { call: fromComplete(s.fn) }));
  const old = history[3];
  assert.ok(old.role === "tool" && old.content.startsWith("read 5000 chars of x"));
  assert.ok(old.role === "tool" && old.content.length < 200);
});

test("parallel by default; sequential flag forces order", async () => {
  const tracker = { active: 0, max: 0 };
  const mk = (name: string, sequential: boolean): Tool => ({
    def: { name, description: name, parameters: { type: "object", properties: {} } },
    sequential,
    async run() {
      tracker.active++;
      tracker.max = Math.max(tracker.max, tracker.active);
      await sleep(60);
      tracker.active--;
      return name;
    },
  });
  const batch: AssistantMessage = { role: "assistant", content: null, toolCalls: [
    { id: "a", name: "p1", args: "{}" },
    { id: "b", name: "p2", args: "{}" },
  ] };

  const s1 = script(batch, say("ok"));
  await collect(turn([sys(), { role: "user", content: "go" }], [mk("p1", false), mk("p2", false)], { call: fromComplete(s1.fn) }));
  assert.equal(tracker.max, 2, "no flags → parallel");

  tracker.max = 0;
  const s2 = script(batch, say("ok"));
  await collect(turn([sys(), { role: "user", content: "go" }], [mk("p1", false), mk("p2", true)], { call: fromComplete(s2.fn) }));
  assert.equal(tracker.max, 1, "one sequential tool → whole batch sequential");
});

test("aborted signal stops the turn before any model call", async () => {
  const s = script(say("never"));
  const ac = new AbortController();
  ac.abort();
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo], { call: fromComplete(s.fn), signal: ac.signal }));
  assert.equal((events.at(-1) as { text: string }).text, "(interrupted)");
  assert.equal(s.calls.length, 0);
});

test("usage events surface per-call token counts", async () => {
  const s = script(say("ok", { input: 10, output: 5, cached: 3 }));
  const events = await collect(turn([sys(), { role: "user", content: "go" }], [echo], { call: fromComplete(s.fn) }));
  const usage = events.find((e) => e.kind === "usage");
  assert.deepEqual(usage && usage.kind === "usage" ? usage.usage : null, { input: 10, output: 5, cached: 3 });
});