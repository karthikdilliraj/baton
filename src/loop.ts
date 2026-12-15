// The agent loop, as an async generator.
// It yields events as things happen; the caller decides how to display them.
// The model call is injectable (ModelCall) so tests can run fully offline.
// v0.2: tool-call budget, follow-up nudges, result summaries, cancellation,
// parallel-by-default (sequential only when a tool declares order dependence).
import { trimToolResults } from "./context.js";
import { complete, type AssistantMessage, type CompleteFn, type Message, type ToolDef, type Usage } from "./llm.js";

export interface Tool {
  def: ToolDef;
  /** Read-only hint (still useful for domain policies). */
  readonly?: boolean;
  /** Order-dependent side effects: forces sequential execution in a batch. */
  sequential?: boolean;
  /** Per-call parallel veto (e.g. delegate: unsafe if the subtree has writers). */
  canParallel?: (args: Record<string, unknown>) => boolean;
  /** One-line summary used when this result is trimmed from older context. */
  summarize?: (args: Record<string, unknown>, output: string) => string;
  run(args: Record<string, unknown>): Promise<string>;
}

/** Stable structured payload a tool may return instead of a plain string. */
export interface StructuredToolResult {
  status: string;
  report: string;
}

/** A tool whose run() resolves to a structured result (opt-in delegate_task). */
export interface StructuredTool<T extends StructuredToolResult = StructuredToolResult> extends Omit<Tool, "run"> {
  run(args: Record<string, unknown>): Promise<T>;
}

export type AnyTool = Tool | StructuredTool;

export type Event =
  | { kind: "delta"; text: string } // streamed token chunk (streaming mode only)
  | { kind: "say"; text: string } // intermediate commentary (non-streaming mode)
  | { kind: "call"; name: string; args: Record<string, unknown> }
  | { kind: "result"; name: string; output: string }
  | { kind: "usage"; usage: Usage }
  | { kind: "done"; text: string; exhaustedBudget?: { kind: "model_calls" | "tool_calls" | "steps"; limit: number } };

/**
 * A model call that yields text chunks as they arrive and RETURNS the final
 * assembled message. Non-streaming backends simply yield nothing.
 */
export type ModelCall = (
  messages: Message[],
  tools: ToolDef[],
  opts?: { signal?: AbortSignal },
) => AsyncGenerator<string, AssistantMessage>;

/** Adapt a plain promise-based complete() into a ModelCall. */
export function fromComplete(fn: CompleteFn): ModelCall {
  return async function* (messages, tools, opts) {
    return await fn(messages, tools, opts);
  };
}

/**
 * Shared per-turn cap on logical model calls (one model round trip = one call;
 * provider-level retries inside a call do not consume more). Pass the same
 * object to the root turn and the orchestration context to share it tree-wide.
 */
export interface ModelCallBudget {
  readonly limit: number;
  readonly used: number;
  readonly remaining: number;
  /** Atomically reserve one logical model call. False when exhausted. */
  tryConsume(): boolean;
}

/** Create a fresh model-call budget. Use Infinity for an unlimited budget. */
export function createModelBudget(limit: number): ModelCallBudget {
  if (typeof limit !== "number" || Number.isNaN(limit) || limit < 0 || (Number.isFinite(limit) && !Number.isInteger(limit))) {
    throw new Error("createModelBudget: limit must be a non-negative integer or Infinity");
  }
  let used = 0;
  return {
    limit,
    get used() { return used; },
    get remaining() { return limit === Infinity ? Infinity : Math.max(0, limit - used); },
    tryConsume() {
      if (used >= limit) return false;
      used++;
      return true;
    },
  };
}

export function modelBudgetExhaustedText(limit: number): string {
  return `(stopped: model-call budget of ${limit} exhausted)`;
}

export interface TurnOptions {
  maxSteps?: number; // model round-trips per turn (default 10)
  maxToolCalls?: number; // tool-call budget per turn (default 25)
  maxNudges?: number; // follow-up nudges per turn (default 2)
  call?: ModelCall;
  signal?: AbortSignal;
  /** Optional shared cap on logical model calls across this tree. */
  modelBudget?: ModelCallBudget;
}

/** Parse tool args defensively: bad JSON becomes an error the model can see. */
function parseArgs(raw: string): Record<string, unknown> | string {
  try {
    return raw.trim() ? JSON.parse(raw) : {};
  } catch (err) {
    return `Error: invalid JSON arguments: ${(err as Error).message}`;
  }
}

/** Detect "I will now do X" announcements that came with no tool call. */
export function looksLikeAnnouncement(text: string): boolean {
  return /\b(I'll|I will|let me|now I'll|next I'll|I'm going to|I am going to)\b[^.]*\b(read|list|check|fetch|search|run|create|write|call|use|delegate|propose|execute|verify|look|inspect|gather|pull|retrieve|prepare|make)\b/i.test(text);
}

const NUDGE =
  "You described a next step but made no tool call. Either make the tool call now, or give your final answer if you are done.";

function firstLine(output: string): string {
  const line = output.split("\n").find((l) => l.trim().length > 0) ?? "";
  return line.slice(0, 200);
}

/**
 * Run one user turn to completion. Mutates `history` (that's the point:
 * every message, including tool results, becomes part of the conversation).
 * Accepts legacy positional form turn(history, tools, maxSteps, call) too.
 */
export async function* turn(
  history: Message[],
  tools: AnyTool[],
  maxStepsOrOpts: number | TurnOptions = 10,
  legacyCall?: ModelCall,
): AsyncGenerator<Event> {
  const opts: TurnOptions =
    typeof maxStepsOrOpts === "number" ? { maxSteps: maxStepsOrOpts, call: legacyCall } : maxStepsOrOpts;
  const maxSteps = opts.maxSteps ?? 10;
  const maxToolCalls = opts.maxToolCalls ?? 25;
  const maxNudges = opts.maxNudges ?? 2;
  const call = opts.call ?? fromComplete(complete);
  const signal = opts.signal;
  const modelBudget = opts.modelBudget;

  let toolCallsUsed = 0;
  let nudges = 0;

  for (let step = 0; step < maxSteps; step++) {
    if (signal?.aborted) {
      yield { kind: "done", text: "(interrupted)" };
      return;
    }
    // Cheap context defense: summarize/clip tool results from earlier turns.
    const lastUser = history.map((m) => m.role).lastIndexOf("user");
    trimToolResults(history, lastUser === -1 ? history.length : lastUser);

    if (modelBudget && !modelBudget.tryConsume()) {
      yield {
        kind: "done",
        text: modelBudgetExhaustedText(modelBudget.limit),
        exhaustedBudget: { kind: "model_calls", limit: modelBudget.limit },
      };
      return;
    }
    const gen = call(history, tools.map((t) => t.def), { signal });
    let streamed = false;
    let reply: AssistantMessage;
    try {
      for (;;) {
        const { value, done } = await gen.next();
        if (done) {
          reply = value;
          break;
        }
        streamed = true;
        yield { kind: "delta", text: value };
      }
    } finally {
      // Closing the turn during a delta must also close the model stream.
      const iterator: AsyncIterator<string> = gen;
      await iterator.return?.();
    }
    history.push(reply);
    if (reply.usage) yield { kind: "usage", usage: reply.usage };

    if (!reply.toolCalls?.length) {
      // Nudge announced-but-not-executed steps instead of accepting them.
      if (nudges < maxNudges && reply.content && looksLikeAnnouncement(reply.content)) {
        nudges++;
        history.push({ role: "user", content: NUDGE });
        continue;
      }
      yield { kind: "done", text: reply.content ?? "" };
      return;
    }

    if (reply.content && !streamed) yield { kind: "say", text: reply.content };

    // Announce the whole batch, then execute it, then report results in order.
    const prepared = reply.toolCalls.map((toolCall) => {
      const parsed = parseArgs(toolCall.args);
      return {
        toolCall,
        args: typeof parsed === "string" ? {} : parsed,
        parseError: typeof parsed === "string" ? parsed : null,
      };
    });
    for (const p of prepared) {
      yield { kind: "call", name: p.toolCall.name, args: p.args };
    }

    const runOne = async (p: (typeof prepared)[number]): Promise<string> => {
      if (p.parseError) return p.parseError;
      const tool = tools.find((t) => t.def.name === p.toolCall.name);
      if (!tool) {
        return `Error: unknown tool "${p.toolCall.name}". Available: ${tools.map((t) => t.def.name).join(", ")}`;
      }
      try {
        const raw = await tool.run(p.args);
        return typeof raw === "string" ? raw : JSON.stringify(raw);
      } catch (err) {
        return `Error: ${(err as Error).message}`; // errors go back to the model, not up the stack
      }
    };

    // Parallel by default; sequential only if some call is order-dependent,
    // unknown, malformed, or vetoed by the tool itself.
    const parallelSafe = prepared.every((p) => {
      if (p.parseError) return false;
      const tool = tools.find((t) => t.def.name === p.toolCall.name);
      if (!tool) return false;
      return tool.sequential !== true && tool.canParallel?.(p.args) !== false;
    });

    const outputs: string[] = [];
    if (parallelSafe) {
      const settled = await Promise.all(
        prepared.map(async (p) => {
          if (toolCallsUsed >= maxToolCalls) {
            return `Error: tool-call budget for this turn is exhausted (${maxToolCalls}). No further calls will run; give your final answer with what you have.`;
          }
          toolCallsUsed++;
          return runOne(p);
        }),
      );
      outputs.push(...settled);
    } else {
      for (const p of prepared) {
        if (toolCallsUsed >= maxToolCalls) {
          outputs.push(`Error: tool-call budget for this turn is exhausted (${maxToolCalls}). No further calls will run; give your final answer with what you have.`);
          continue;
        }
        toolCallsUsed++;
        outputs.push(await runOne(p));
      }
    }

    for (let i = 0; i < prepared.length; i++) {
      const p = prepared[i];
      const tool = tools.find((t) => t.def.name === p.toolCall.name);
      const summary = tool?.summarize?.(p.args, outputs[i]) ?? firstLine(outputs[i]);
      yield { kind: "result", name: p.toolCall.name, output: outputs[i] };
      // Every call gets a result — history stays protocol-valid even when refused.
      history.push({ role: "tool", toolCallId: p.toolCall.id, content: outputs[i], summary });
    }

    if (toolCallsUsed >= maxToolCalls) {
      yield {
        kind: "done",
        text: `(stopped: tool-call budget of ${maxToolCalls} exhausted)`,
        exhaustedBudget: { kind: "tool_calls", limit: maxToolCalls },
      };
      return;
    }
  }
  yield {
    kind: "done",
    text: `(stopped: reached the ${maxSteps}-step limit)`,
    exhaustedBudget: { kind: "steps", limit: maxSteps },
  };
}
