// Step 4: real tools, confined to a workspace directory.
import { exec } from "node:child_process";
import { promises as fs } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import type { Tool } from "./loop.js";

const execAsync = promisify(exec);

function clip(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max)}\n…[truncated ${text.length - max} chars]`;
}

/** Build the tool set for a given workspace. Every path is checked against it. */
export function makeTools(workdir: string): Tool[] {
  const root = path.resolve(workdir);

  const inside = (p: unknown): string => {
    if (typeof p !== "string" || !p) throw new Error("expected a non-empty 'path' string");
    const full = path.resolve(root, p);
    if (full !== root && !full.startsWith(root + path.sep)) {
      throw new Error(`path is outside the workspace: ${p}`);
    }
    return full;
  };

  const str = (args: Record<string, unknown>, key: string): string => {
    const v = args[key];
    if (typeof v !== "string") throw new Error(`missing string argument '${key}'`);
    return v;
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
        return clip(await fs.readFile(inside(args.path), "utf8"), 40_000);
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
      async run(args) {
        const file = inside(args.path);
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
        const dir = inside(args.path ?? ".");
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
      async run(args) {
        const command = str(args, "command");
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