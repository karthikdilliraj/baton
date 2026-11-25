// Offline tests: a scripted model stands in for the API, so the whole
// harness (loop, context, tools) is testable without a key or network.
import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "bun:test";
import {
  compactHistory,
  dropOldTurns,
  estimateTokens,
  trimToolResults,
} from "../src/context.ts";
import type { AssistantMessage, CompleteFn, Message } from "../src/llm.ts";
import { fromComplete, turn, type Event, type Tool } from "../src/loop.ts";
import { makeTools } from "../src/tools.ts";

// ---------- helpers ----------

const say = (text: string): AssistantMessage => ({ role: "assistant", content: text });
const callTool = (id: string, name: string, args: Record<string, unknown>): AssistantMessage => ({
  role: "assistant",
  content: null,
  toolCalls: [{ id, name, args: JSON.stringify(args) }],
});

/** A CompleteFn that replays scripted replies and records what it was sent. */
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

const echoTool: Tool = {
  def: {
    name: "echo",
    description: "echo text",
    parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] },
  },
  async run(args) {
    return `echo: ${args.text}`;
  },
};

async function collect(gen: AsyncGenerator<Event>): Promise<Event[]> {
  const events: Event[] = [];
  for await (const e of gen) events.push(e);
  return events;
}

const sys = (): Message => ({ role: "system", content: "sys" });

// ---------- agent loop ----------

test("loop executes a tool and feeds the result back to the model", async () => {
  const s = script(callTool("c1", "echo", { text: "hi" }), say("done: hi"));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echoTool], 10, fromComplete(s.fn)));

  assert.equal(events.at(-1)?.kind, "done");
  assert.equal((events.at(-1) as { text: string }).text, "done: hi");
  assert.equal(s.calls.length, 2);
  const toolMsg = s.calls[1].find((m) => m.role === "tool");
  assert.equal(toolMsg?.content, "echo: hi");
  assert.equal(toolMsg?.role === "tool" && toolMsg.toolCallId, "c1");
});

test("loop stops at maxSteps", async () => {
  const s = script(...Array.from({ length: 5 }, (_, i) => callTool(`c${i}`, "echo", { text: "x" })));
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [echoTool], 3, fromComplete(s.fn)));
  assert.match((events.at(-1) as { text: string }).text, /step limit/);
  assert.equal(s.calls.length, 3);
});

test("unknown tool, bad JSON, and thrown errors all become results", async () => {
  const s = script(
    callTool("c1", "nope", {}),
    callTool("c2", "echo", {}), // missing required arg is fine; next one has bad JSON below
    say("recovered"),
  );
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(history, [echoTool], 10, fromComplete(s.fn)));
  const results = s.calls.at(-1)!.filter((m) => m.role === "tool");
  assert.match(results[0].content, /unknown tool/);

  const boom: Tool = {
    def: { name: "boom", description: "", parameters: { type: "object", properties: {} } },
    async run() {
      throw new Error("kaboom");
    },
  };
  const s2 = script(callTool("b1", "boom", {}), say("ok"));
  const h2: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(h2, [boom], 10, fromComplete(s2.fn)));
  assert.match(s2.calls[1].find((m) => m.role === "tool")!.content, /kaboom/);

  const s3 = script({ role: "assistant", content: null, toolCalls: [{ id: "j1", name: "echo", args: "{bad json" }] }, say("ok"));
  const h3: Message[] = [sys(), { role: "user", content: "go" }];
  await collect(turn(h3, [echoTool], 10, fromComplete(s3.fn)));
  assert.match(s3.calls[1].find((m) => m.role === "tool")!.content, /invalid JSON/);
});

test("streaming deltas are yielded and suppress duplicate 'say' events", async () => {
  const streamingCall = async function* () {
    yield "hel";
    yield "lo";
    return say("hello");
  };
  const history: Message[] = [sys(), { role: "user", content: "go" }];
  const events = await collect(turn(history, [], 10, streamingCall));
  assert.deepEqual(
    events.filter((e) => e.kind === "delta").map((e) => (e as { text: string }).text),
    ["hel", "lo"],
  );
  assert.equal(events.at(-1)?.kind, "done");
});

// ---------- context ----------

test("trim clips old tool results but keeps the current turn's", async () => {
  const big = "x".repeat(5000);
  const history: Message[] = [
    sys(),
    { role: "user", content: "old" },
    { role: "assistant", content: null, toolCalls: [{ id: "c1", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "c1", content: big },
    { role: "assistant", content: "old done" },
    { role: "user", content: "new" },
    { role: "assistant", content: null, toolCalls: [{ id: "c2", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "c2", content: big },
  ];
  const s = script(say("ok"));
  await collect(turn(history, [echoTool], 10, fromComplete(s.fn)));
  assert.ok(history[3].content.length < 500, "old result trimmed");
  assert.equal(history[7].content, big, "current turn result intact");
});

test("dropOldTurns keeps system, newest turn, and tool pairing", () => {
  const big = "y".repeat(4000);
  const history: Message[] = [
    sys(),
    { role: "user", content: "t1" },
    { role: "assistant", content: null, toolCalls: [{ id: "a", name: "echo", args: "{}" }] },
    { role: "tool", toolCallId: "a", content: big },
    { role: "assistant", content: "d1" },
    { role: "user", content: "t2" },
    { role: "assistant", content: "d2" },
  ];
  const dropped = dropOldTurns(history, 100);
  assert.ok(dropped >= 1);
  assert.equal(history[0].role, "system");
  assert.ok(history.some((m) => m.role === "user" && m.content === "t2"));
  history.forEach((m, i) => {
    if (m.role === "assistant" && m.toolCalls?.length) {
      assert.equal(history[i + 1]?.role, "tool");
    }
  });
});

test("compaction summarizes old turns, marks the summary, and it survives drops", async () => {
  const filler = "word ".repeat(200);
  const history: Message[] = [
    sys(),
    { role: "user", content: "remember cerulean" },
    { role: "assistant", content: filler },
    { role: "user", content: "remember 7" },
    { role: "assistant", content: filler },
    { role: "user", content: "thanks" },
    { role: "assistant", content: filler },
  ];
  const s = script(say("The user asked to remember cerulean."));
  const compacted = await compactHistory(history, { maxTokens: 1000, compactAt: 0.2, keepTurns: 2 }, s.fn);
  assert.equal(compacted, true);
  assert.equal(history[1].role === "user" && history[1].summary, true);
  assert.match(history[1].content, /cerulean/);
  assert.ok(history.some((m) => m.role === "user" && m.content === "remember 7"));

  dropOldTurns(history, 30);
  assert.ok(history.some((m) => m.role === "user" && m.summary), "summary must never be dropped");
});

test("estimateTokens grows with content", () => {
  const small: Message[] = [sys(), { role: "user", content: "hi" }];
  const large: Message[] = [sys(), { role: "user", content: "hi ".repeat(1000) }];
  assert.ok(estimateTokens(large) > estimateTokens(small) * 10);
});

// ---------- tools ----------

test("file tools work inside the workspace and refuse escapes", async () => {
  const workdir = await fs.mkdtemp(path.join(os.tmpdir(), "baton-test-"));
  try {
    const tools = makeTools(workdir, { confirmShell: async () => true });
    const byName = (n: string) => tools.find((t) => t.def.name === n)!;

    await byName("write_file").run({ path: "sub/a.txt", content: "hello" });
    assert.equal(await byName("read_file").run({ path: "sub/a.txt" }), "hello");
    assert.match(await byName("list_dir").run({}), /sub\//);
    await assert.rejects(byName("read_file").run({ path: "../outside.txt" }), /outside the workspace/);

    const shell = await byName("shell").run({ command: "echo tool-ok" });
    assert.match(shell, /exit code: 0/);
    assert.match(shell, /tool-ok/);
  } finally {
    await fs.rm(workdir, { recursive: true, force: true });
  }
});