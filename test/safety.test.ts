// Step 10 tests: symlink confinement + shell confirmation gate.
import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "bun:test";
import { makeTools } from "../src/tools.ts";

async function sandbox(): Promise<{ workdir: string; outside: string }> {
  const base = await fs.mkdtemp(path.join(os.tmpdir(), "baton-safety-"));
  const workdir = path.join(base, "workspace");
  const outside = path.join(base, "outside");
  await fs.mkdir(workdir);
  await fs.mkdir(outside);
  await fs.writeFile(path.join(outside, "secret.txt"), "TOP SECRET", "utf8");
  return { workdir, outside };
}

const byName = (tools: ReturnType<typeof makeTools>, n: string) => tools.find((t) => t.def.name === n)!;

test("symlinked directory cannot be used to read outside", async () => {
  const { workdir, outside } = await sandbox();
  await fs.symlink(outside, path.join(workdir, "escape"));
  const tools = makeTools(workdir);
  await assert.rejects(byName(tools, "read_file").run({ path: "escape/secret.txt" }), /outside the workspace/);
});

test("symlinked file cannot be read", async () => {
  const { workdir, outside } = await sandbox();
  await fs.symlink(path.join(outside, "secret.txt"), path.join(workdir, "sneaky.txt"));
  const tools = makeTools(workdir);
  await assert.rejects(byName(tools, "read_file").run({ path: "sneaky.txt" }), /outside the workspace/);
});

test("writes through a symlinked directory are refused", async () => {
  const { workdir, outside } = await sandbox();
  await fs.symlink(outside, path.join(workdir, "escape"));
  const tools = makeTools(workdir);
  await assert.rejects(
    byName(tools, "write_file").run({ path: "escape/planted.txt", content: "gotcha" }),
    /outside the workspace/,
  );
  // nothing was created outside
  await assert.rejects(fs.stat(path.join(outside, "planted.txt")), /ENOENT/);
});

test("writes to new nested paths still work (ancestor walk)", async () => {
  const { workdir } = await sandbox();
  const tools = makeTools(workdir);
  await byName(tools, "write_file").run({ path: "a/b/c/new.txt", content: "ok" });
  assert.equal(await byName(tools, "read_file").run({ path: "a/b/c/new.txt" }), "ok");
});

test("symlinks pointing INSIDE the workspace are allowed", async () => {
  const { workdir } = await sandbox();
  await fs.mkdir(path.join(workdir, "real"));
  await fs.writeFile(path.join(workdir, "real", "f.txt"), "inner", "utf8");
  await fs.symlink(path.join(workdir, "real"), path.join(workdir, "alias"));
  const tools = makeTools(workdir);
  assert.equal(await byName(tools, "read_file").run({ path: "alias/f.txt" }), "inner");
});

test("shell without a hook is disabled", async () => {
  const { workdir } = await sandbox();
  const tools = makeTools(workdir);
  const out = await byName(tools, "shell").run({ command: "echo hi" });
  assert.match(out, /disabled/);
});

test("denied shell command never executes", async () => {
  const { workdir } = await sandbox();
  const marker = path.join(workdir, "side-effect.txt");
  const tools = makeTools(workdir, { confirmShell: async () => false });
  const out = await byName(tools, "shell").run({ command: `touch ${marker}` });
  assert.match(out, /denied/);
  await assert.rejects(fs.stat(marker), /ENOENT/); // the command truly never ran
});

test("approved shell command executes", async () => {
  const { workdir } = await sandbox();
  const seen: string[] = [];
  const tools = makeTools(workdir, {
    confirmShell: async (cmd) => {
      seen.push(cmd);
      return true;
    },
  });
  const out = await byName(tools, "shell").run({ command: "echo approved-ok" });
  assert.deepEqual(seen, ["echo approved-ok"]);
  assert.match(out, /approved-ok/);
});