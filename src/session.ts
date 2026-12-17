// Step 8: conversation persistence. History is plain JSON on disk.
// Loading validates every message — a corrupt file must not poison the loop.
import { promises as fs } from "node:fs";
import path from "node:path";
import { isAnthropicContent, type Message } from "./llm.js";

const FILE_VERSION = 1;

export async function saveSession(file: string, history: Message[]): Promise<void> {
  await fs.mkdir(path.dirname(file), { recursive: true });
  const doc = { version: FILE_VERSION, savedAt: new Date().toISOString(), messages: history };
  await fs.writeFile(file, JSON.stringify(doc, null, 2), "utf8");
}

function isMessage(m: unknown): m is Message {
  if (!m || typeof m !== "object") return false;
  const msg = m as Record<string, unknown>;
  switch (msg.role) {
    case "system":
    case "user":
      return typeof msg.content === "string";
    case "assistant": {
      if (msg.content !== null && typeof msg.content !== "string") return false;
      if (msg.thinking !== undefined && typeof msg.thinking !== "string") return false;
      if (msg.thinkingField !== undefined && typeof msg.thinkingField !== "string") return false;
      if (
        msg.stopReason !== undefined &&
        !["stop", "length", "tool_calls", "content_filter", "unknown"].includes(msg.stopReason as string)
      ) return false;
      if (msg.rawStopReason !== undefined && typeof msg.rawStopReason !== "string") return false;
      if (msg.model !== undefined && typeof msg.model !== "string") return false;
      if (msg.anthropicContent !== undefined && !isAnthropicContent(msg.anthropicContent)) return false;
      if (msg.toolCalls === undefined) return true;
      return (
        Array.isArray(msg.toolCalls) &&
        msg.toolCalls.every(
          (c) =>
            c && typeof c === "object" &&
            typeof (c as Record<string, unknown>).id === "string" &&
            typeof (c as Record<string, unknown>).name === "string" &&
            typeof (c as Record<string, unknown>).args === "string",
        )
      );
    }
    case "tool":
      return (
        typeof msg.toolCallId === "string" &&
        typeof msg.content === "string" &&
        (msg.summary === undefined || typeof msg.summary === "string") &&
        (msg.toolName === undefined || typeof msg.toolName === "string") &&
        (msg.isError === undefined || typeof msg.isError === "boolean")
      );
    default:
      return false;
  }
}

/** Returns null when the file doesn't exist; throws when it's corrupt. */
export async function loadSession(file: string): Promise<Message[] | null> {
  let raw: string;
  try {
    raw = await fs.readFile(file, "utf8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw err;
  }
  let doc: unknown;
  try {
    doc = JSON.parse(raw);
  } catch {
    throw new Error(`session file is not valid JSON: ${file}`);
  }
  const d = doc as { version?: unknown; messages?: unknown };
  if (d.version !== FILE_VERSION || !Array.isArray(d.messages) || !d.messages.every(isMessage)) {
    throw new Error(`session file is corrupt or unsupported: ${file}`);
  }
  return d.messages;
}
