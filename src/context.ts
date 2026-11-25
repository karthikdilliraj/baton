// Step 5: context management — estimate, trim, compact.
//
// Three layers, cheapest first:
//   1. trimToolResults  — clip OLD tool outputs (sync, free). Called inside the loop.
//   2. compactHistory   — summarize old turns with the model (one extra call).
//   3. dropOldTurns     — sliding window fallback: drop oldest whole turns.
//
// Invariant: never break the tool protocol — every assistant tool_calls message
// must keep its matching tool results. So we clip content in place, and only
// ever drop/replace ranges that start at a user message (a whole turn).
import { complete, type CompleteFn, type Message } from "./llm.js";

export interface ContextOptions {
  /** Hard budget (estimated tokens) for the messages we send. */
  maxTokens: number;
  /** Compaction triggers at this fraction of the budget. */
  compactAt: number;
  /** Most recent turns kept verbatim when compacting. */
  keepTurns: number;
}

export const defaultContextOptions: ContextOptions = {
  maxTokens: Number(process.env.AGENT_CONTEXT_TOKENS ?? 64_000),
  compactAt: 0.6,
  keepTurns: 2,
};

/** Rough token estimate: ~4 chars per token + per-message overhead. No deps. */
export function estimateTokens(messages: Message[]): number {
  let chars = 0;
  for (const m of messages) {
    chars += 16; // message framing overhead
    if (m.role === "assistant") {
      chars += (m.content?.length ?? 0);
      for (const c of m.toolCalls ?? []) chars += c.name.length + c.args.length + 24;
    } else if (m.role === "tool") {
      chars += m.content.length + 16;
    } else {
      chars += m.content.length;
    }
  }
  return Math.ceil(chars / 4);
}

/** Indices of real user messages = turn boundaries (summaries don't count). */
function turnStarts(history: Message[]): number[] {
  const starts: number[] = [];
  history.forEach((m, i) => {
    if (m.role === "user" && !m.summary) starts.push(i);
  });
  return starts;
}

const TRIM_MARKER = "\n…[earlier tool result summarized to save context]";

/**
 * Replace tool results older than `keepFrom` (an index) with their one-line
 * summary (recorded when the result was produced), or a clip if none exists.
 * Messages stay in place, so tool-call/result pairing is never broken.
 */
export function trimToolResults(history: Message[], keepFrom: number, maxChars = 400): void {
  for (let i = 0; i < keepFrom && i < history.length; i++) {
    const m = history[i];
    if (m.role === "tool" && m.content.length > maxChars && !m.content.endsWith(TRIM_MARKER)) {
      const replacement = m.summary && m.summary.length > 0 ? m.summary : m.content.slice(0, maxChars);
      m.content = replacement + TRIM_MARKER;
    }
  }
}

/**
 * Sliding-window fallback: drop the oldest whole turns until under budget.
 * Always keeps the system prompt and at least the newest turn.
 * Returns how many turns were dropped.
 */
export function dropOldTurns(history: Message[], maxTokens: number): number {
  let dropped = 0;
  while (estimateTokens(history) > maxTokens) {
    const starts = turnStarts(history);
    if (starts.length <= 1) break; // only one turn left — can't drop it
    history.splice(starts[0], starts[1] - starts[0]);
    dropped++;
  }
  // Last resort if a single turn is still over budget: clip all its tool results.
  if (estimateTokens(history) > maxTokens) {
    trimToolResults(history, history.length);
  }
  return dropped;
}

function clip(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max)}…`;
}

/** Render messages as plain text for the summarizer. */
function render(messages: Message[]): string {
  const lines = messages.map((m) => {
    if (m.role === "tool") return `tool result: ${clip(m.content, 1500)}`;
    if (m.role === "assistant") {
      const calls = m.toolCalls?.map((c) => `${c.name}(${clip(c.args, 200)})`).join("; ");
      return `assistant: ${clip(m.content ?? "", 1500)}${calls ? ` [called ${calls}]` : ""}`;
    }
    return `${m.role}: ${clip(m.content, 1500)}`;
  });
  let text = lines.join("\n");
  if (text.length > 60_000) {
    text = `${text.slice(0, 30_000)}\n…[middle omitted]…\n${text.slice(-30_000)}`;
  }
  return text;
}

/**
 * If history is past the compaction threshold, replace all but the most recent
 * `keepTurns` turns with one model-written summary. Returns true if it compacted.
 */
export async function compactHistory(
  history: Message[],
  opts: ContextOptions,
  model: CompleteFn = complete,
): Promise<boolean> {
  if (estimateTokens(history) < opts.maxTokens * opts.compactAt) return false;
  const starts = turnStarts(history);
  if (starts.length <= opts.keepTurns) return false; // nothing old enough to summarize

  const cut = starts[starts.length - opts.keepTurns]; // keep turns from here on
  const old = history.slice(1, cut); // everything after system, before the kept turns
  if (old.length === 0) return false;

  const summary = await model([
    { role: "system", content: "You summarize conversations faithfully and concisely." },
    {
      role: "user",
      content:
        "Summarize this conversation between a user and a tool-using assistant. Preserve: " +
        "facts the user asked to remember, decisions made, file paths, important tool findings, " +
        "and any unfinished tasks. At most 3 sentences.\n\n" +
        render(old),
    },
  ]);
  const text = summary.content?.trim();
  if (!text) return false; // summarizer failed; leave history alone

  history.splice(1, cut - 1, {
    role: "user",
    content: `[Summary of earlier conversation]\n${text}`,
    summary: true,
  });
  return true;
}

/** Between-turn orchestration: compact first, then enforce the hard budget. */
export async function manageContext(
  history: Message[],
  opts: ContextOptions = defaultContextOptions,
  model: CompleteFn = complete,
): Promise<{ compacted: boolean; dropped: number }> {
  const compacted = await compactHistory(history, opts, model);
  const dropped = dropOldTurns(history, opts.maxTokens);
  return { compacted, dropped };
}