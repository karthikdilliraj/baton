// Step 11 tests: multi-agent orchestration, fully offline with scripted models.
import assert from "node:assert/strict";
import { test } from "bun:test";
import {
  makeDelegateTool,
  newContext,
  parallelSafeSubtrees,
  runAgent,
  type AgentSpec,
} from "../src/agent.ts";
import type { AssistantMessage, CompleteFn, Message } from "../src/llm.ts";
import { fromComplete, turn, type Event, type ModelCall, type Tool } from "../src/loop.ts";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const say = (text: string): AssistantMessage => ({ role: "assistant", content: text });
const call = (id: string, name: string, args: Record<string, unknown>): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: [{ id, name, args: JSON.stringify(args) }],
});

/** Scripted model that records what it was sent. */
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

/** Dynamic model: computes each reply from the conversation (for report chains). */
function dynamic(fn: (messages: Message[]) => AssistantMessage): ModelCall {
  return fromComplete(async (messages) => fn(structuredClone(messages)));
}

const lastToolResult = (ms: Message[]): string =>
  [...ms].reverse().find((m) => m.role === "tool")?.content ?? "";

const spec = (name: string, over: Partial<AgentSpec> = {}): AgentSpec => ({
  name,
  description: name,
  systemPrompt: `you are ${name}`,
  tools: [],
  ...over,
});

const reg = (...specs: AgentSpec[]) => new Map(specs.map((s) => [s.name, s]));

async function collect(gen: AsyncGenerator<Event>): Promise<Event[]> {
  const out: Event[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

// ---------- reports & isolation ----------

test("child runs its own loop; parent receives only the report", async () => {
  const worker = spec("worker", {
    tools: [
      {
        def: { name: "ping", description: "", parameters: { type: "object", properties: {} } },
        readonly: true,
        async run() {
          return "pong";
        },
      },
    ],
    model: fromComplete(script(call("c1", "ping", {}), say("worker report: pong")).fn),
  });
  const registry = reg(worker);
  const ctx = newContext();
  const delegate = makeDelegateTool(registry, ctx);
  const report = await delegate.run({ agent: "worker", task: "ping it", context: "extra facts" });

  assert.equal(report, "worker report: pong");
  assert.equal(ctx.spawned.count, 1);
});

test("child cannot use tools outside its spec (isolation by construction)", async () => {
  const s = script(call("c1", "write_file", { path: "x", content: "y" }), say("could not write"));
  const worker = spec("network-ish", { model: fromComplete(s.fn) }); // no tools at all
  const ctx = newContext();
  const report = await makeDelegateTool(reg(worker), ctx).run({ agent: "network-ish", task: "write" });

  assert.equal(report, "could not write");
  const toolMsg = s.calls[1].find((m) => m.role === "tool");
  assert.match(toolMsg!.content, /unknown tool/);
});

// ---------- recursion ----------

test("reports flow up a 3-level chain with a single concurrency slot", async () => {
  const leaf = spec("leaf", { model: fromComplete(script(say("LEAF")).fn) });
  const mid = spec("mid", {
    canDelegate: true,
    model: dynamic((ms) =>
      ms.some((m) => m.role === "tool") ? say(`MID(${lastToolResult(ms)})`) : call("m1", "delegate_task", { agent: "leaf", task: "go" }),
    ),
  });
  const lead = spec("lead", {
    canDelegate: true,
    model: dynamic((ms) =>
      ms.some((m) => m.role === "tool") ? say(`LEAD(${lastToolResult(ms)})`) : call("l1", "delegate_task", { agent: "mid", task: "go" }),
    ),
  });
  const ctx = newContext({ maxConcurrent: 1 });
  const report = await makeDelegateTool(reg(lead, mid, leaf), ctx).run({ agent: "lead", task: "chain" });

  assert.equal(report, "LEAD(MID(LEAF))");
  assert.equal(ctx.spawned.count, 3);
  assert.equal(ctx.active.count, 0);
});

test("depth limit refuses deeper delegation", async () => {
  const leaf = spec("leaf", { model: fromComplete(script(say("LEAF")).fn) });
  const lead = spec("lead", {
    canDelegate: true,
    model: dynamic((ms) =>
      ms.some((m) => m.role === "tool") ? say(`saw: ${lastToolResult(ms)}`) : call("l1", "delegate_task", { agent: "leaf", task: "go" }),
    ),
  });
  const ctx = newContext({ maxDepth: 1 }); // lead at depth 1 gets NO delegate tool
  const report = await makeDelegateTool(reg(lead, leaf), ctx).run({ agent: "lead", task: "go" });
  assert.match(report, /saw: Error: unknown tool "delegate_task"/);
  assert.equal(ctx.spawned.count, 1);
});

test("lineage refuses cycles (A → B → A)", async () => {
  const a = spec("a", { canDelegate: true });
  const registry = reg(a, spec("b", { canDelegate: true }));
  const ctx = { ...newContext(), depth: 1, lineage: ["root", "a"] };
  const report = await makeDelegateTool(registry, ctx).run({ agent: "a", task: "loop" });
  assert.match(report, /cycle/);
});

test("spawn budget is shared across the tree", async () => {
  const leaf = spec("leaf", { model: fromComplete(script(say("ok"), say("ok")).fn) });
  const ctx = newContext({ maxSpawns: 1 });
  const delegate = makeDelegateTool(reg(leaf), ctx);
  assert.equal(await delegate.run({ agent: "leaf", task: "one" }), "ok");
  assert.match(await delegate.run({ agent: "leaf", task: "two" }), /budget exhausted/);
});

test("a closed child model stream releases its slot for the next delegate", async () => {
  let streamClosed = false;
  const worker = spec("worker", {
    model: async function* () {
      try {
        yield "partial";
        return say("done");
      } finally {
        streamClosed = true;
      }
    },
  });
  const leaf = spec("leaf", { model: dynamic(() => say("leaf done")) });
  const ctx = newContext({ maxConcurrent: 1 }, (_path, ev) => {
    if (ev.kind === "delta") throw new Error("observer stopped");
  });
  const delegate = makeDelegateTool(reg(worker, leaf), ctx);

  assert.match(await delegate.run({ agent: "worker", task: "stream" }), /observer stopped/);
  assert.equal(streamClosed, true);
  assert.equal(await delegate.run({ agent: "leaf", task: "finish" }), "leaf done");
  assert.equal(ctx.active.count, 0);
});

// ---------- parallel safety ----------

interface Tracker { active: number; max: number }
const tracked = (name: string, readonly: boolean, tracker: Tracker): Tool => ({
  def: { name, description: name, parameters: { type: "object", properties: {} } },
  readonly,
  sequential: !readonly, // v0.2 policy: writers are order-dependent
  async run() {
    tracker.active++;
    tracker.max = Math.max(tracker.max, tracker.active);
    await sleep(60);
    tracker.active--;
    return `${name} done`;
  },
});

test("read-only leaf delegates fan out in parallel", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const a = spec("a", { tools: [tracked("ta", true, tracker)], model: dynamic((ms) => (ms.some((m) => m.role === "tool") ? say("a done") : call("x", "ta", {}))) });
  const b = spec("b", { tools: [tracked("tb", true, tracker)], model: dynamic((ms) => (ms.some((m) => m.role === "tool") ? say("b done") : call("y", "tb", {}))) });
  const registry = reg(a, b);
  const delegate = makeDelegateTool(registry, newContext());
  const parent = script(
    { role: "assistant", content: null, toolCalls: [
      { id: "d1", name: "delegate_task", args: JSON.stringify({ agent: "a", task: "go" }) },
      { id: "d2", name: "delegate_task", args: JSON.stringify({ agent: "b", task: "go" }) },
    ] },
    say("synthesized"),
  );
  const history: Message[] = [{ role: "system", content: "orchestrator" }, { role: "user", content: "both" }];
  await collect(turn(history, [delegate], 10, fromComplete(parent.fn)));
  assert.equal(tracker.max, 2, "both children overlapped");
});

test("a writer anywhere in the reachable subtree forces sequential", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const reader = spec("reader", { tools: [tracked("tr", true, tracker)], model: dynamic((ms) => (ms.some((m) => m.role === "tool") ? say("r") : call("x", "tr", {}))) });
  const writer = spec("writer", { tools: [tracked("tw", false, tracker)], model: dynamic((ms) => (ms.some((m) => m.role === "tool") ? say("w") : call("y", "tw", {}))) });
  const registry = reg(reader, writer);
  const delegate = makeDelegateTool(registry, newContext());
  assert.equal(delegate.canParallel!({ agent: "reader" }), true);
  assert.equal(delegate.canParallel!({ agent: "writer" }), false);

  const parent = script(
    { role: "assistant", content: null, toolCalls: [
      { id: "d1", name: "delegate_task", args: JSON.stringify({ agent: "reader", task: "go" }) },
      { id: "d2", name: "delegate_task", args: JSON.stringify({ agent: "writer", task: "go" }) },
    ] },
    say("done"),
  );
  const history: Message[] = [{ role: "system", content: "orch" }, { role: "user", content: "both" }];
  await collect(turn(history, [delegate], 10, fromComplete(parent.fn)));
  assert.equal(tracker.max, 1);
});

test("read-only middle manager that can reach a writer is NOT parallel-safe", () => {
  const ro = tracked("ro", true, { active: 0, max: 0 });
  const lead = spec("lead", { tools: [ro], canDelegate: true });
  const writer = spec("writer", { tools: [tracked("w", false, { active: 0, max: 0 })] });
  const safe = parallelSafeSubtrees(reg(lead, writer));
  assert.equal(safe.has("lead"), false, "lead can delegate to writer → unsafe");
  assert.equal(safe.has("writer"), false);
});

test("tree-wide semaphore caps concurrency even for safe delegates", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const mk = (name: string) => spec(name, { tools: [tracked(`t-${name}`, true, tracker)], model: dynamic((ms) => (ms.some((m) => m.role === "tool") ? say(name) : call("x", `t-${name}`, {}))) });
  const registry = reg(mk("a"), mk("b"), mk("c"));
  const delegate = makeDelegateTool(registry, newContext({ maxConcurrent: 1 }));
  const parent = script(
    { role: "assistant", content: null, toolCalls: ["a", "b", "c"].map((n, i) => ({ id: `d${i}`, name: "delegate_task", args: JSON.stringify({ agent: n, task: "go" }) })) },
    say("done"),
  );
  const history: Message[] = [{ role: "system", content: "orch" }, { role: "user", content: "all" }];
  await collect(turn(history, [delegate], 10, fromComplete(parent.fn)));
  assert.equal(tracker.max, 1, "semaphore serializes despite parallel-safe policy");
});

test("a parent's own tool and nested delegates honor the same slot limit", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const leadScript = script({
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "a", name: "delegate_task", args: JSON.stringify({ agent: "leaf", task: "first" }) },
      { id: "b", name: "lead-tool", args: "{}" },
      { id: "c", name: "delegate_task", args: JSON.stringify({ agent: "leaf", task: "second" }) },
    ],
  }, say("lead done"));
  const lead = spec("lead", {
    canDelegate: true,
    tools: [tracked("lead-tool", true, tracker)],
    model: fromComplete(leadScript.fn),
  });
  const leaf = spec("leaf", {
    tools: [tracked("leaf-tool", true, tracker)],
    model: dynamic((ms) => lastToolResult(ms) ? say("leaf done") : call("leaf", "leaf-tool", {})),
  });
  const ctx = newContext({ maxConcurrent: 1 });
  const delegate = makeDelegateTool(reg(lead, leaf), ctx);

  assert.equal(await delegate.run({ agent: "lead", task: "mixed batch" }), "lead done");
  assert.deepEqual(leadScript.calls[1].filter((m) => m.role === "tool").map((m) => m.content), [
    "leaf done", "lead-tool done", "leaf done",
  ]);
  assert.equal(ctx.spawned.count, 3);
  assert.equal(tracker.max, 1);
  assert.equal(ctx.active.count, 0);
});
