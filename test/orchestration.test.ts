// Offline regressions for routing policy, structured delegate outcomes,
// delegation lifecycle tracing, and the shared model-call budget.
import assert from "node:assert/strict";
import { test } from "bun:test";
import {
  makeDelegateTool,
  newContext,
  parallelSafeSubtrees,
  runAgent,
  runAgentResult,
  validateDelegateRoutes,
  type AgentSpec,
  type DelegateLifecycleEvent,
} from "../src/agent.ts";
import { buildRegistry as buildExampleRegistry } from "../src/agents.ts";
import type { AssistantMessage, CompleteFn, Message } from "../src/llm.ts";
import {
  createModelBudget,
  fromComplete,
  turn,
  type Event,
  type ModelCall,
  type StructuredToolResult,
  type Tool,
} from "../src/loop.ts";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const say = (text: string, usage?: { input: number; output: number; cached: number }): AssistantMessage => ({
  role: "assistant",
  content: text,
  ...(usage ? { usage } : {}),
});
const call = (id: string, name: string, args: Record<string, unknown>): AssistantMessage => ({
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

function dynamic(fn: (messages: Message[]) => AssistantMessage): ModelCall {
  return fromComplete(async (messages) => fn(structuredClone(messages)));
}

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

interface Tracker { active: number; max: number }
const tracked = (name: string, readonly: boolean, tracker?: Tracker): Tool => ({
  def: { name, description: name, parameters: { type: "object", properties: {} } },
  readonly,
  sequential: !readonly,
  async run() {
    if (tracker) {
      tracker.active++;
      tracker.max = Math.max(tracker.max, tracker.active);
    }
    await sleep(20);
    if (tracker) tracker.active--;
    return `${name} done`;
  },
});

const delegateToolDef = (specs: Map<string, AgentSpec>, ctx = newContext()) =>
  makeDelegateTool(specs, ctx).def;

const schemaAgents = (specs: Map<string, AgentSpec>, ctx?: ReturnType<typeof newContext>): string[] => {
  const def = delegateToolDef(specs, ctx);
  const props = def.parameters.properties as { agent: { enum: string[] } };
  return props.agent.enum;
};

// ---------- routing policy + schema ----------

test("explicit delegateTo restricts schema and forged calls, excluding ancestors", async () => {
  const allowed = spec("allowed", { model: dynamic(() => say("allowed report")) });
  const sibling = spec("sibling", { model: dynamic(() => say("sibling report")) });
  const lead = spec("lead", {
    canDelegate: true,
    delegateTo: ["allowed"],
    model: dynamic((ms) =>
      ms.some((m) => m.role === "tool") ? say(`lead saw ${ms.at(-1)!.content}`) : call("d1", "delegate_task", { agent: "allowed", task: "go" }),
    ),
  });
  const registry = reg(lead, allowed, sibling);

  // Root keeps the full registry scope.
  assert.deepEqual(schemaAgents(registry), ["lead", "allowed", "sibling"]);

  // Child schema shows only its allowed target, not itself or unrelated agents.
  const childCtx = { ...newContext(), depth: 1, lineage: ["root", "lead"] };
  assert.deepEqual(schemaAgents(registry, childCtx), ["allowed"]);

  const childTool = makeDelegateTool(registry, childCtx);
  const forged = await childTool.run({ agent: "sibling", task: "sneak" });
  assert.match(forged, /not permitted/);
  assert.equal(childCtx.spawned.count, 0, "forged call never spawns");

  const cycle = await childTool.run({ agent: "lead", task: "loop" });
  assert.match(cycle, /cycle/);

  const shallow = { ...newContext({ maxDepth: 1 }), depth: 1, lineage: ["root", "lead"] };
  const depth = await makeDelegateTool(registry, shallow).run({ agent: "allowed", task: "go" });
  assert.match(depth, /depth limit/);

  assert.equal(await childTool.run({ agent: "allowed", task: "go" }), "allowed report");
  assert.equal(childCtx.spawned.count, 1);
});

test("empty delegateTo permits none and omits the child delegate tool", async () => {
  const leaf = spec("leaf", { model: dynamic(() => say("leaf done")) });
  const lead = spec("lead", { canDelegate: true, delegateTo: [] });
  const registry = reg(lead, leaf);

  const childCtx = { ...newContext(), depth: 1, lineage: ["root", "lead"] };
  assert.deepEqual(schemaAgents(registry, childCtx), []);
  const tool = makeDelegateTool(registry, childCtx);
  assert.match(await tool.run({ agent: "leaf", task: "go" }), /not permitted/);
  assert.equal(childCtx.spawned.count, 0);

  let seenTools: string[] = [];
  const observedLead = spec("lead", {
    canDelegate: true,
    delegateTo: [],
    model: async function* (_messages, defs) {
      seenTools = defs.map((d) => d.name);
      return say("lead done");
    },
  });
  const ctx = { ...newContext(), depth: 1, lineage: ["root", "lead"] };
  assert.equal(await runAgent(observedLead, "brief", ctx, reg(observedLead, leaf)), "lead done");
  assert.deepEqual(seenTools, [], "delegate_task is omitted when no targets are eligible");
});

test("unknown explicit delegateTo names fail validation with a clear error", () => {
  const lead = spec("lead", { canDelegate: true, delegateTo: ["ghost"] });
  const registry = reg(lead);
  const expected = /Agent 'lead' has unknown delegate target 'ghost'.*available: lead/;
  assert.throws(() => validateDelegateRoutes(registry), expected);
  assert.throws(() => makeDelegateTool(registry, newContext()), expected);
  assert.throws(() => parallelSafeSubtrees(registry), expected);
});

test("a leaf cannot delegate even when it has a configured target", async () => {
  const registry = reg(spec("leaf", { delegateTo: ["other"] }), spec("other"));
  const ctx = { ...newContext(), depth: 1, lineage: ["root", "leaf"] };
  assert.deepEqual(schemaAgents(registry, ctx), []);
  assert.match(await makeDelegateTool(registry, ctx).run({ agent: "other", task: "go" }), /not permitted/);
  assert.equal(ctx.spawned.count, 0);
});

test("parallel safety walks configured edges, ignores unreachable writers, and sees through cycles", () => {
  const reader = spec("reader", { tools: [tracked("r", true)] });
  const writer = spec("writer", { tools: [tracked("w", false)] });
  const lead = spec("lead", { canDelegate: true, delegateTo: ["reader"], tools: [tracked("lr", true)] });
  const safe = parallelSafeSubtrees(reg(lead, reader, writer));
  assert.equal(safe.has("lead"), true, "unreachable writer does not poison lead");
  assert.equal(safe.has("reader"), true);
  assert.equal(safe.has("writer"), false);

  const mid = spec("mid", { canDelegate: true, delegateTo: ["writer"] });
  const parent = spec("parent", { canDelegate: true, delegateTo: ["mid"] });
  const transitive = parallelSafeSubtrees(reg(parent, mid, writer));
  assert.equal(transitive.has("parent"), false, "writer reachable through configured edges");
  assert.equal(transitive.has("mid"), false);

  // Cycle a <-> b where b can reach sequential c: neither a nor b may be cached safe.
  const a = spec("a", { canDelegate: true, delegateTo: ["b"] });
  const b = spec("b", { canDelegate: true, delegateTo: ["a", "c"] });
  const c = spec("c", { tools: [tracked("tw", false)] });
  const cyclic = parallelSafeSubtrees(reg(a, b, c));
  assert.equal(cyclic.has("a"), false, "cycle must not mask reachable sequential tool");
  assert.equal(cyclic.has("b"), false, "cycle must not mask reachable sequential tool");
  assert.equal(cyclic.has("c"), false);
});

test("example research lead allows only network/explorer and stays parallel-safe", () => {
  const registry = buildExampleRegistry(process.cwd(), { confirmShell: async () => false });
  const lead = registry.get("research-lead")!;
  assert.deepEqual([...(lead.delegateTo ?? [])], ["network", "explorer"]);
  const safe = parallelSafeSubtrees(registry);
  assert.equal(safe.has("research-lead"), true, "unreachable action writer no longer serializes research-lead");
  assert.equal(safe.has("network"), true);
  assert.equal(safe.has("explorer"), true);
  assert.equal(safe.has("action"), false);

  const rootTool = makeDelegateTool(registry, newContext());
  assert.equal(rootTool.canParallel!({ agent: "research-lead" }), true);
  const childCtx = { ...newContext(), depth: 1, lineage: ["root", "research-lead"] };
  assert.deepEqual(schemaAgents(registry, childCtx), ["network", "explorer"]);
});

// ---------- legacy + structured outcomes ----------

test("legacy delegate strings are unchanged; structured outcome is opt-in", async () => {
  const leaf = spec("leaf", { model: dynamic(() => say("plain report")) });
  const registry = reg(leaf);
  const ctx = newContext();

  // Defaults: plain strings for runAgent and delegate_task.
  assert.equal(await runAgent(leaf, "go", { ...ctx, lineage: ["root", "leaf"], depth: 1 }, registry), "plain report");
  const legacyTool = makeDelegateTool(registry, ctx);
  assert.equal(await legacyTool.run({ agent: "leaf", task: "go" }), "plain report");

  // Opt-in runAgent structured result.
  assert.deepEqual(
    await runAgent(leaf, "go", { ...newContext(), lineage: ["root", "leaf"], depth: 1 }, registry, { structured: true }),
    { status: "completed", report: "plain report" },
  );

  // Opt-in structured delegate_task, direct and through turn() (JSON string in history).
  const structuredCtx = newContext();
  const structuredTool = makeDelegateTool(registry, structuredCtx, { structuredResults: true });
  assert.deepEqual(await structuredTool.run({ agent: "leaf", task: "go" }), {
    status: "completed",
    report: "plain report",
  });
  const s = script(call("d1", "delegate_task", { agent: "leaf", task: "go" }), say("done"));
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  await collect(turn(history, [structuredTool], 10, fromComplete(s.fn)));
  const toolMsg = history.find((m) => m.role === "tool");
  assert.ok(toolMsg && toolMsg.role === "tool");
  assert.deepEqual(JSON.parse(toolMsg.content), { status: "completed", report: "plain report" });
});

test("structured status comes from runtime outcomes, never report prose", async () => {
  const registryLeaf = (model: ModelCall) => reg(spec("leaf", { model }));

  const prose = await runAgentResult(
    spec("leaf", { model: dynamic(() => say("failed: budget_exhausted, but I completed")) }),
    "go",
    newContext(),
    registryLeaf(dynamic(() => say("unused"))),
  );
  assert.deepEqual(prose, { status: "completed", report: "failed: budget_exhausted, but I completed" });

  const failedSpec = spec("leaf", {
    model: fromComplete(async () => {
      throw new Error("boom: budget exhausted");
    }),
  });
  const failed = await runAgentResult(failedSpec, "go", newContext(), reg(failedSpec));
  assert.equal(failed.status, "failed");
  assert.match(failed.report, /boom: budget exhausted/);

  const ac = new AbortController();
  ac.abort();
  const interruptedSpec = spec("leaf", { model: dynamic(() => say("never")) });
  const interrupted = await runAgentResult(
    interruptedSpec,
    "go",
    newContext({}, undefined, ac.signal),
    reg(interruptedSpec),
  );
  assert.deepEqual(interrupted, { status: "interrupted", report: "(interrupted)" });

  let calls = 0;
  const budgetedSpec = spec("leaf", {
    model: fromComplete(async () => {
      calls++;
      return say("never");
    }),
  });
  const budgetedCtx = newContext({}, undefined, undefined, { modelBudget: createModelBudget(0) });
  const budgeted = await runAgentResult(budgetedSpec, "go", budgetedCtx, reg(budgetedSpec));
  assert.equal(budgeted.status, "budget_exhausted");
  assert.match(budgeted.report, /model-call budget of 0 exhausted/);
  assert.equal(calls, 0);

  const spawnCtx = newContext({ maxSpawns: 0 });
  const spawn = await runAgentResult(failedSpec, "go", spawnCtx, reg(failedSpec));
  assert.equal(spawn.status, "budget_exhausted");
  assert.match(spawn.report, /spawn budget exhausted/);

  const structured = makeDelegateTool(reg(failedSpec), newContext(), { structuredResults: true });
  const missing = await structured.run({ agent: "ghost", task: "go" });
  assert.equal(missing.status, "failed");
  assert.match(missing.report, /unknown agent/);
});

// ---------- delegation tracing ----------

test("parallel siblings get distinct invocation IDs and per-invocation usage; no brief/report metadata", async () => {
  const events: DelegateLifecycleEvent[] = [];
  const worker = spec("worker", {
    model: fromComplete(async (messages) => {
      const user = messages.find((m) => m.role === "user")!.content;
      const tag = user.includes("alpha-secret") ? "alpha" : "beta";
      await sleep(25);
      if (tag === "alpha") return say("SECRET-REPORT-alpha", { input: 11, output: 2, cached: 3 });
      return say("SECRET-REPORT-beta", { input: 22, output: 4, cached: 1 });
    }),
  });
  const registry = reg(worker);
  const ctx = newContext({}, undefined, undefined, { observer: (ev) => events.push(ev) });
  const delegate = makeDelegateTool(registry, ctx);
  const parent = script(
    {
      role: "assistant",
      content: null,
      toolCalls: [
        { id: "a", name: "delegate_task", args: JSON.stringify({ agent: "worker", task: "alpha-secret brief" }) },
        { id: "b", name: "delegate_task", args: JSON.stringify({ agent: "worker", task: "beta-secret brief" }) },
      ],
    },
    say("done"),
  );
  const history: Message[] = [{ role: "system", content: "orch" }, { role: "user", content: "both" }];
  await collect(turn(history, [delegate], 10, fromComplete(parent.fn)));

  const starts = events.filter((e) => e.phase === "start");
  const ends = events.filter((e) => e.phase === "end");
  assert.equal(starts.length, 2);
  assert.equal(ends.length, 2);
  const ids = new Set(ends.map((e) => e.invocationId));
  assert.equal(ids.size, 2, "parallel calls to the same agent are distinguishable");
  for (const ev of events) {
    assert.equal(ev.agent, "worker");
    assert.equal(ev.parentInvocationId, "root");
  }
  const serialized = JSON.stringify(events);
  assert.equal(serialized.includes("SECRET-REPORT"), false, "report text absent from lifecycle metadata");
  assert.equal(serialized.includes("alpha-secret"), false, "brief text absent from lifecycle metadata");
  assert.equal(serialized.includes("beta-secret"), false, "brief text absent from lifecycle metadata");

  const usages = ends.map((e) => e.usage).sort((a, b) => a.input - b.input);
  assert.deepEqual(usages, [
    { input: 11, output: 2, cached: 3 },
    { input: 22, output: 4, cached: 1 },
  ]);
  for (const end of ends) {
    assert.equal(end.status, "completed");
    assert.ok(end.elapsedMs >= 15, "elapsed time recorded");
  }
});

test("nested invocation records parent ID and usage excludes descendants", async () => {
  const events: DelegateLifecycleEvent[] = [];
  const worker = spec("worker", {
    model: dynamic(() => say("worker report", { input: 100, output: 50, cached: 10 })),
  });
  const lead = spec("lead", {
    canDelegate: true,
    delegateTo: ["worker"],
    model: fromComplete(async (messages) => {
      if (!messages.some((m) => m.role === "tool")) {
        return call("d1", "delegate_task", { agent: "worker", task: "go" });
      }
      return say(`lead sees ${messages.at(-1)!.content}`, { input: 5, output: 2, cached: 0 });
    }),
  });
  const ctx = newContext({}, undefined, undefined, { observer: (ev) => events.push(ev) });
  const delegate = makeDelegateTool(reg(lead, worker), ctx);
  assert.equal(await delegate.run({ agent: "lead", task: "root task" }), "lead sees worker report");

  const ends = events.filter((e) => e.phase === "end");
  const leadEnd = ends.find((e) => e.agent === "lead")!;
  const workerEnd = ends.find((e) => e.agent === "worker")!;
  assert.equal(leadEnd.parentInvocationId, "root");
  assert.equal(workerEnd.parentInvocationId, leadEnd.invocationId);
  assert.deepEqual(leadEnd.usage, { input: 5, output: 2, cached: 0 });
  assert.deepEqual(workerEnd.usage, { input: 100, output: 50, cached: 10 });
});

// ---------- shared model-call budget ----------

test("turn budget exhaustion is explicit and keeps tool history protocol-valid", async () => {
  const echo: Tool = {
    def: { name: "echo", description: "", parameters: { type: "object", properties: {} } },
    async run() {
      return "echoed";
    },
  };
  const s = script(call("c1", "echo", {}), say("never reached"));
  const budget = createModelBudget(1);
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  const events = await collect(turn(history, [echo], { call: fromComplete(s.fn), modelBudget: budget }));

  assert.equal(budget.used, 1);
  assert.equal(budget.remaining, 0);
  assert.equal(s.calls.length, 1);
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.deepEqual(done.exhaustedBudget, { kind: "model_calls", limit: 1 });
  assert.match(done.text, /model-call budget of 1 exhausted/);

  // Assistant tool_calls are paired with tool results in call order.
  assert.deepEqual(history.map((m) => m.role), ["system", "user", "assistant", "tool"]);
  const assistant = history[2];
  const toolMsg = history[3];
  assert.ok(assistant.role === "assistant" && assistant.toolCalls?.[0].id === "c1");
  assert.ok(toolMsg.role === "tool" && toolMsg.toolCallId === "c1" && toolMsg.content === "echoed");
});

test("child tool history stays valid when the shared budget stops its next model call", async () => {
  let toolRuns = 0;
  const leafTools: Tool[] = [{
    def: { name: "probe", description: "", parameters: { type: "object", properties: {} } },
    async run() {
      toolRuns++;
      return "probed";
    },
  }];
  const model = script(call("p1", "probe", {}), say("never reached"));
  const leaf = spec("leaf", { tools: leafTools, model: fromComplete(model.fn) });
  const observed: Event[] = [];
  const budget = createModelBudget(1);
  const ctx = newContext({}, (_path, ev) => observed.push(ev), undefined, { modelBudget: budget });
  const result = await runAgentResult(leaf, "go", ctx, reg(leaf));

  assert.equal(result.status, "budget_exhausted");
  assert.match(result.report, /model-call budget of 1 exhausted/);
  assert.equal(toolRuns, 1, "the requested tool still ran and got a result message");
  assert.equal(model.calls.length, 1);
  assert.equal(budget.used, 1);
  assert.deepEqual(observed.map((ev) => ev.kind), ["message", "call", "result", "done"]);
  const done = observed.at(-1);
  assert.ok(done?.kind === "done");
  assert.deepEqual(done.exhaustedBudget, { kind: "model_calls", limit: 1 });
});

test("a child stopped by its step or tool-call limit reports budget exhaustion", async () => {
  const tool = tracked("probe", true);
  const oneStep = spec("one-step", {
    maxSteps: 1,
    tools: [tool],
    model: dynamic(() => call("step", "probe", {})),
  });
  const manyTools = spec("many-tools", {
    tools: [tool],
    model: dynamic(() => ({
      role: "assistant",
      content: null,
      toolCalls: Array.from({ length: 26 }, (_, i) => ({ id: `t${i}`, name: "probe", args: "{}" })),
    })),
  });
  const registry = reg(oneStep, manyTools);
  const delegate = makeDelegateTool(registry, newContext(), { structuredResults: true });
  const steps = await delegate.run({ agent: "one-step", task: "go" });
  const tools = await delegate.run({ agent: "many-tools", task: "go" });
  assert.equal(steps.status, "budget_exhausted");
  assert.match(steps.report, /step limit/);
  assert.equal(tools.status, "budget_exhausted");
  assert.match(tools.report, /tool-call budget/);
});

test("root and parallel children share one budget without exceeding the cap", async () => {
  let childModelCalls = 0;
  const leaf = spec("leaf", {
    model: fromComplete(async () => {
      childModelCalls++;
      await sleep(10);
      return say("child done");
    }),
  });
  const registry = reg(leaf);
  const budget = createModelBudget(2); // root call #1 leaves exactly one child call
  const ctx = newContext({ maxConcurrent: 3 }, undefined, undefined, { modelBudget: budget });
  const delegate = makeDelegateTool(registry, ctx, { structuredResults: true });
  const parentScript = script(
    {
      role: "assistant",
      content: null,
      toolCalls: [
        { id: "d1", name: "delegate_task", args: JSON.stringify({ agent: "leaf", task: "first" }) },
        { id: "d2", name: "delegate_task", args: JSON.stringify({ agent: "leaf", task: "second" }) },
      ],
    },
    say("should not be reached"),
  );
  const history: Message[] = [{ role: "system", content: "orch" }, { role: "user", content: "both" }];
  const events = await collect(turn(history, [delegate], { call: fromComplete(parentScript.fn), modelBudget: budget }));

  assert.equal(budget.used, 2, "root + children never exceed the shared cap");
  assert.equal(childModelCalls, 1, "only one parallel child model call fit in the remaining budget");
  assert.equal(parentScript.calls.length, 1, "root stopped instead of making a third model call");
  const done = events.at(-1);
  assert.ok(done?.kind === "done");
  assert.deepEqual(done.exhaustedBudget, { kind: "model_calls", limit: 2 });
  assert.match(done.text, /model-call budget of 2 exhausted/);

  // Both delegate calls got a result, including the budget-exhausted one.
  const results = history.filter((m) => m.role === "tool");
  assert.equal(results.length, 2);
  assert.deepEqual(results.map((m) => (m.role === "tool" ? m.toolCallId : "")), ["d1", "d2"]);
  const parsed = results.map((m) => JSON.parse((m as { content: string }).content) as StructuredToolResult);
  assert.deepEqual(parsed.map((r) => r.status).sort(), ["budget_exhausted", "completed"]);
  const stopped = parsed.find((r) => r.status === "budget_exhausted")!;
  assert.match(stopped.report, /model-call budget of 2 exhausted/);

  // A fresh top-level turn starts with a fresh budget.
  const nextBudget = createModelBudget(1);
  const nextHistory: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "next" }];
  const nextScript = script(say("fresh turn"));
  const nextEvents = await collect(
    turn(nextHistory, [], { call: fromComplete(nextScript.fn), modelBudget: nextBudget }),
  );
  assert.equal(nextBudget.used, 1);
  assert.equal((nextEvents.at(-1) as { kind: "done"; text: string }).text, "fresh turn");
});

test("createModelBudget validates limits and supports zero and unlimited", () => {
  assert.throws(() => createModelBudget(-1), /non-negative/);
  assert.throws(() => createModelBudget(1.5), /non-negative/);
  assert.throws(() => createModelBudget(Number.NaN), /non-negative/);
  const zero = createModelBudget(0);
  assert.equal(zero.tryConsume(), false);
  assert.equal(zero.used, 0);
  const unlimited = createModelBudget(Infinity);
  assert.equal(unlimited.tryConsume(), true);
  assert.equal(unlimited.remaining, Infinity);
});
