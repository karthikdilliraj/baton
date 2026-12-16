// Step 9 tests: parallel policy + ordering, proven with a concurrency counter
// (deterministic — no flaky wall-clock assertions).
import assert from "node:assert/strict";
import { test } from "bun:test";
import type { AssistantMessage, Message } from "../src/llm.ts";
import { fromComplete, turn, type Event, type Tool } from "../src/loop.ts";
import type { CompleteFn } from "../src/llm.ts";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

interface Tracker {
  active: number;
  max: number;
}

/** A tool that tracks how many instances run at once. */
function tracked(name: string, readonly: boolean, ms: number, tracker: Tracker): Tool {
  return {
    def: {
      name,
      description: name,
      parameters: {
        type: "object",
        properties: { label: { type: "string" } },
        additionalProperties: false,
      },
    },
    readonly,
    sequential: !readonly, // v0.2 policy: writers are order-dependent
    async run(args) {
      tracker.active++;
      tracker.max = Math.max(tracker.max, tracker.active);
      await sleep(ms);
      tracker.active--;
      return `${name}:${args.label ?? ""}`;
    },
  };
}

const batch = (...calls: Array<[string, string, string]>): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: calls.map(([id, name, label]) => ({ id, name, args: JSON.stringify({ label }) })),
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

test("all-read-only batch runs concurrently", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const tools = [
    tracked("r1", true, 60, tracker),
    tracked("r2", true, 60, tracker),
    tracked("r3", true, 60, tracker),
  ];
  const s = script(batch(["a", "r1", "one"], ["b", "r2", "two"], ["c", "r3", "three"]), { role: "assistant", content: "ok" });
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  await collect(turn(history, tools, 10, fromComplete(s.fn)));
  assert.equal(tracker.max, 3, "all three should overlap");
});

test("mixed batch (one writer) stays sequential", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const tools = [tracked("reader", true, 60, tracker), tracked("writer", false, 60, tracker)];
  const s = script(batch(["a", "reader", "x"], ["b", "writer", "y"]), { role: "assistant", content: "ok" });
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  await collect(turn(history, tools, 10, fromComplete(s.fn)));
  assert.equal(tracker.max, 1, "no overlap when a non-read-only tool is present");
});

test("results keep call order even when finish order differs", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  // same tool, different delays: finishes second, third, first
  const delayTool: Tool = {
    ...tracked("delay", true, 0, tracker),
    async run(args) {
      const ms = Number(args.ms ?? 0);
      await sleep(ms);
      return `done:${args.label}`;
    },
  };
  const reply: AssistantMessage = {
    role: "assistant",
    content: null,
    toolCalls: [
      { id: "slow", name: "delay", args: JSON.stringify({ label: "first", ms: 120 }) },
      { id: "fast", name: "delay", args: JSON.stringify({ label: "second", ms: 10 }) },
      { id: "mid", name: "delay", args: JSON.stringify({ label: "third", ms: 60 }) },
    ],
  };
  const s = script(reply, { role: "assistant", content: "ok" });
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  const events = await collect(turn(history, [delayTool], 10, fromComplete(s.fn)));

  const results = events.filter((e) => e.kind === "result") as Array<{ callId: string; output: string }>;
  assert.deepEqual(results.map((r) => r.callId), ["fast", "mid", "slow"]);
  assert.deepEqual(results.map((r) => r.output), ["done:second", "done:third", "done:first"]);

  const toolMsgs = s.calls[1].filter((m) => m.role === "tool");
  assert.deepEqual(toolMsgs.map((m) => m.content), ["done:first", "done:second", "done:third"]);
  assert.deepEqual(toolMsgs.map((m) => (m.role === "tool" ? m.toolCallId : "")), ["slow", "fast", "mid"]);
});

test("unknown tool in a batch forces sequential and still returns errors in order", async () => {
  const tracker: Tracker = { active: 0, max: 0 };
  const tools = [tracked("r1", true, 40, tracker)];
  const s = script(batch(["a", "r1", "x"], ["b", "ghost", "y"]), { role: "assistant", content: "ok" });
  const history: Message[] = [{ role: "system", content: "sys" }, { role: "user", content: "go" }];
  await collect(turn(history, tools, 10, fromComplete(s.fn)));
  assert.equal(tracker.max, 1);
  const toolMsgs = s.calls[1].filter((m) => m.role === "tool");
  assert.equal(toolMsgs[0].content, "r1:x");
  assert.match(toolMsgs[1].content, /unknown tool/);
});