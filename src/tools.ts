// Step 4: real tools, confined to a workspace directory.
import { exec } from "node:child_process";
import { promises as fs } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import type { Tool } from "./loop.js";

const execAsync = promisify(exec);

export interface ToolHooks {
  /**
   * Called before EVERY shell command; return false to deny.
   * If omitted, the shell tool is disabled (safe by default).
   */
  confirmShell?: (command: string) => Promise<boolean>;
}

function clip(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max)}\n…[truncated ${text.length - max} chars]`;
}

function str(args: Record<string, unknown>, key: string): string {
  const v = args[key];
  if (typeof v !== "string") throw new Error(`missing string argument '${key}'`);
  return v;
}

function firstLineOf(text: string): string {
  return (text.split("\n").find((l) => l.trim().length > 0) ?? "").slice(0, 200);
}

/** Build the tool set for a given workspace. Every path is checked against it. */
export function makeTools(workdir: string, hooks: ToolHooks = {}): Tool[] {
  const root = path.resolve(workdir);

  const inside = async (p: unknown): Promise<string> => {
    if (typeof p !== "string" || !p) throw new Error("expected a non-empty 'path' string");
    const full = path.resolve(root, p);
    if (full !== root && !full.startsWith(root + path.sep)) {
      throw new Error(`path is outside the workspace: ${p}`);
    }
    // Symlink defense: resolve the REAL location of the deepest existing
    // ancestor. Nonexistent tail segments can't be symlinks, so this also
    // covers writes to files/dirs that don't exist yet.
    const realRoot = await fs.realpath(root);
    let probe = full;
    for (;;) {
      let real: string;
      try {
        real = await fs.realpath(probe);
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
        const parent = path.dirname(probe);
        if (parent === probe) throw new Error(`cannot resolve path: ${p}`);
        probe = parent;
        continue;
      }
      if (real !== realRoot && !real.startsWith(realRoot + path.sep)) {
        throw new Error(`path resolves outside the workspace (symlink?): ${p}`);
      }
      return full;
    }
  };

  return [
    {
      def: {
        name: "read_file",
        description: "Read a UTF-8 text file inside the workspace.",
        parameters: {
          type: "object",
          properties: { path: { type: "string", description: "path relative to the workspace" } },
          required: ["path"],
          additionalProperties: false,
        },
      },
      readonly: true,
      async run(args) {
        return clip(await fs.readFile(await inside(args.path), "utf8"), 40_000);
      },
    },
    {
      def: {
        name: "write_file",
        description: "Create or overwrite a UTF-8 text file inside the workspace. Creates parent dirs.",
        parameters: {
          type: "object",
          properties: {
            path: { type: "string", description: "path relative to the workspace" },
            content: { type: "string", description: "full file content" },
          },
          required: ["path", "content"],
          additionalProperties: false,
        },
      },
      sequential: true,
      async run(args) {
        const file = await inside(args.path);
        const content = str(args, "content");
        await fs.mkdir(path.dirname(file), { recursive: true });
        await fs.writeFile(file, content, "utf8");
        return `wrote ${Buffer.byteLength(content)} bytes to ${path.relative(root, file)}`;
      },
    },
    {
      def: {
        name: "list_dir",
        description: "List entries of a directory in the workspace. Defaults to the workspace root.",
        parameters: {
          type: "object",
          properties: { path: { type: "string", description: "relative directory path (optional)" } },
          additionalProperties: false,
        },
      },
      readonly: true,
      async run(args) {
        const dir = await inside(args.path ?? ".");
        const entries = await fs.readdir(dir, { withFileTypes: true });
        const names = entries.slice(0, 300).map((e) => (e.isDirectory() ? `${e.name}/` : e.name)).sort();
        if (entries.length > 300) names.push(`…[${entries.length - 300} more]`);
        return names.join("\n") || "(empty)";
      },
    },
    {
      def: {
        name: "shell",
        description: "Run a shell command in the workspace. Returns exit code, stdout, stderr. 30s timeout.",
        parameters: {
          type: "object",
          properties: { command: { type: "string", description: "the command to run" } },
          required: ["command"],
          additionalProperties: false,
        },
      },
      sequential: true,
      summarize: (_args, output) => firstLineOf(output),
      async run(args) {
        const command = str(args, "command");
        if (!hooks.confirmShell) {
          return "Error: shell is disabled (no confirmation hook configured)";
        }
        if (!(await hooks.confirmShell(command))) {
          return "Error: the user denied this command. Do not retry it; use a different approach or ask the user.";
        }
        try {
          const { stdout, stderr } = await execAsync(command, {
            cwd: root,
            timeout: 30_000,
            maxBuffer: 1024 * 1024,
          });
          return clip(`exit code: 0\n${stdout}${stderr ? `\nstderr:\n${stderr}` : ""}`, 16_000);
        } catch (err) {
          const e = err as { code?: number | string; stdout?: string; stderr?: string; killed?: boolean; message: string };
          if (e.killed) return "Error: command timed out (30s) and was killed";
          return clip(`exit code: ${e.code ?? "?"}\n${e.stdout ?? ""}${e.stderr ? `\nstderr:\n${e.stderr}` : ""}`, 16_000);
        }
      },
    },
  ];
}

/** Read-only HTTP fetch — the network specialist's tool. Not workspace-bound. */
export const httpGetTool: Tool = {
  def: {
    name: "http_get",
    description: "Fetch an http(s) URL and return status + response text (truncated). Read-only.",
    parameters: {
      type: "object",
      properties: {
        url: { type: "string", description: "full http(s) URL" },
        timeout_ms: { type: "number", description: "timeout in ms (default 20000)" },
      },
      required: ["url"],
      additionalProperties: false,
    },
  },
  readonly: true,
  summarize: (_args, output) => firstLineOf(output),
  async run(args) {
    const url = str(args, "url");
    if (!/^https?:\/\//i.test(url)) throw new Error("only http(s) URLs are supported");
    const timeout = typeof args.timeout_ms === "number" ? args.timeout_ms : 20_000;
    const res = await fetch(url, {
      signal: AbortSignal.timeout(timeout),
      headers: { "user-agent": "baton/0.1" },
    });
    const len = Number(res.headers.get("content-length") ?? 0);
    if (len > 2_000_000) throw new Error(`response too large (${len} bytes); refusing`);
    const text = await res.text();
    return `HTTP ${res.status} ${res.statusText}\n${clip(text, 40_000)}`;
  },
};