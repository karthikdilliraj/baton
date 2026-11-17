import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { Message } from "../src/llm.ts";
import { loadSession, saveSession } from "../src/session.ts";

async function tmpFile(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "my-agent-session-"));
  return path.join(dir, "s.json");
}

test("save/load round-trips a full conversation", async () => {
  const file = await tmpFile();
  const history: Message[] = [
    { role: "system", content: "sys" },
    { role: "user", content: "hi" },
    { role: "assistant", content: null, toolCalls: [{ id: "c1", name: "echo", args: '{"text":"x"}' }] },
    { role: "tool", toolCallId: "c1", content: "echo: x" },
    { role: "assistant", content: "done" },
    { role: "user", content: "[Summary of earlier conversation] facts", summary: true },
  ];
  await saveSession(file, history);
  const loaded = await loadSession(file);
  assert.deepEqual(loaded, history);
});

test("missing file returns null", async () => {
  const file = await tmpFile();
  assert.equal(await loadSession(file), null);
});

test("corrupt JSON and invalid shapes are rejected", async () => {
  const file = await tmpFile();
  await fs.writeFile(file, "{not json", "utf8");
  await assert.rejects(loadSession(file), /not valid JSON/);

  await fs.writeFile(file, JSON.stringify({ version: 1, messages: [{ role: "user" }] }), "utf8");
  await assert.rejects(loadSession(file), /corrupt/);

  await fs.writeFile(file, JSON.stringify({ version: 99, messages: [] }), "utf8");
  await assert.rejects(loadSession(file), /corrupt/);

  await fs.writeFile(
    file,
    JSON.stringify({ version: 1, messages: [{ role: "assistant", content: "x", toolCalls: [{ id: 1 }] }] }),
    "utf8",
  );
  await assert.rejects(loadSession(file), /corrupt/);
});