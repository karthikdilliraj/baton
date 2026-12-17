// The agent loop, as an async generator.
// It yields events as things happen; the caller decides how to display them.
// The model call is injectable (ModelCall) so tests can run fully offline.
// v0.3: message events, finish-order results with call-order history, tool
// context/output, arg validation, message hooks, tool-budget synthesis.
import { inspectToolArgs } from "./args.js";
import { trimToolResults } from "./context.js";
import { complete, type AssistantMessage, type CompleteFn, type Message, type ToolCall, type ToolDef, type Usage } from "./llm.js";

export interface ToolContext {
  callId: string;
  signal?: AbortSignal;
}

/** Tool return value: text goes to the model, details stay event-only. */
export interface ToolOutput {
  text: string;
  isError?: boolean;
  details?: unknown;
}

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
  run(args: Record<string, unknown>, ctx?: ToolContext): Promise<string | ToolOutput>;
}

/** Stable structured payload a tool may return instead of a plain string. */
export interface StructuredToolResult {
  status: string;
  report: string;
}

/** A tool whose run() resolves to a structured result (opt-in delegate_task). */
export interface StructuredTool<T extends StructuredToolResult = StructuredToolResult> extends Omit<Tool, "run"> {
  run(args: Record<string, unknown>, ctx?: ToolContext): Promise<T>;
}

export type AnyTool = Tool | StructuredTool;

export type Event =
  | { kind: "delta"; text: string } // streamed token chunk (streaming mode only)
  | { kind: "message"; message: AssistantMessage } // every model reply, before its tools run
  | { kind: "say"; text: string } // intermediate commentary (non-streaming mode)
  | { kind: "call"; callId: string; name: string; args: Record<string, unknown> }
  | { kind: "result"; callId: string; name: string; output: string; isError: boolean; details?: unknown }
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
export function fromComplete(fn: CompleteFn<{ signal?: AbortSignal }>): ModelCall {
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
  maxSteps?: number; // model round-trips per turn (default 10; Infinity allowed)
  maxToolCalls?: number; // tool-call budget per turn (default 25; Infinity allowed)
  maxNudges?: number; // follow-up nudges per turn (default 2; 0 disables)
  call?: ModelCall;
  signal?: AbortSignal;
  /** Optional shared cap on logical model calls across this tree. */
  modelBudget?: ModelCallBudget;
  /** Build request messages before each model call; disables built-in trimming. */
  prepareMessages?: (history: readonly Message[]) => Message[] | Promise<Message[]>;
  /** Validate/normalize parsed tool args before dispatch; throw to reject. */
  validateArgs?: (tool: ToolDef, args: Record<string, unknown>) => Record<string, unknown>;
}

/** Parse tool args defensively: bad JSON becomes an error the model can see. */
function parseArgs(raw: string): Record<string, unknown> | string {
  const inspected = inspectToolArgs(raw);
  if (inspected.kind === "object") return inspected.value;
  if (inspected.kind === "blank") return {};
  if (inspected.kind === "non_object") return "Error: invalid tool arguments: expected a JSON object";
  return `Error: invalid JSON arguments: ${inspected.message}`;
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

interface ToolOutcome {
  text: string;
  isError: boolean;
  details?: unknown;
}

interface PreparedCall {
  toolCall: ToolCall;
  tool: AnyTool | undefined;
  args: Record<string, unknown>;
  parseError: string | null;
  validationError: string | null;
}

/** Preserve provider IDs, uniquifying duplicates/missing IDs within one reply. */
function normalizeToolCallIds(reply: AssistantMessage): void {
  if (!reply.toolCalls?.length) return;
  const reserved = new Set<string>();
  for (const c of reply.toolCalls) {
    if (typeof c.id === "string" && c.id.length > 0) reserved.add(c.id);
  }
  const used = new Set<string>();
  let generated = 1;
  for (const c of reply.toolCalls) {
    let id = typeof c.id === "string" ? c.id : "";
    if (!id) {
      do {
        id = `call_${generated++}`;
      } while (reserved.has(id) || used.has(id));
    } else if (used.has(id)) {
      let n = 2;
      let candidate: string;
      do {
        candidate = `${id}_${n++}`;
      } while (reserved.has(candidate) || used.has(candidate));
      id = candidate;
    }
    c.id = id;
    used.add(id);
  }
}

function normalizeToolReturn(raw: unknown): ToolOutcome {
  if (typeof raw === "string") return { text: raw, isError: false };
  if (raw && typeof raw === "object" && !Array.isArray(raw) && typeof (raw as ToolOutput).text === "string") {
    const out = raw as ToolOutput;
    const result: ToolOutcome = { text: out.text, isError: out.isError === true };
    if (out.details !== undefined) result.details = out.details;
    return result;
  }
  let text: string;
  try {
    const json = JSON.stringify(raw);
    text = json === undefined ? String(raw) : json;
  } catch {
    text = String(raw);
  }
  const status = raw && typeof raw === "object" ? (raw as { status?: unknown }).status : undefined;
  return { text, isError: typeof status === "string" && status !== "completed" };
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

  async function* callModel(
    requestMessages: Message[],
    toolDefs: ToolDef[],
  ): AsyncGenerator<Event, { reply: AssistantMessage; streamed: boolean }> {
    const gen = call(requestMessages, toolDefs, { signal });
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
    return { reply, streamed };
  }

  async function prepareRequestMessages(): Promise<Message[]> {
    if (opts.prepareMessages) return await opts.prepareMessages(history);
    // Cheap context defense: summarize/clip tool results from earlier turns.
    const lastUser = history.map((m) => m.role).lastIndexOf("user");
    trimToolResults(history, lastUser === -1 ? history.length : lastUser);
    return history;
  }

  const prepareCall = (toolCall: ToolCall): PreparedCall => {
    const parsed = parseArgs(toolCall.args);
    const tool = tools.find((t) => t.def.name === toolCall.name);
    if (typeof parsed === "string") {
      return { toolCall, tool, args: {}, parseError: parsed, validationError: null };
    }
    let args = parsed;
    let validationError: string | null = null;
    if (tool && opts.validateArgs) {
      try {
        const normalized = opts.validateArgs(tool.def, args);
        if (!normalized || typeof normalized !== "object" || Array.isArray(normalized)) {
          throw new Error("validateArgs must return an object");
        }
        args = normalized;
      } catch (err) {
        validationError = `Error: ${(err as Error)?.message ?? String(err)}`;
      }
    }
    return { toolCall, tool, args, parseError: null, validationError };
  };

  const unknownToolError = (name: string): string =>
    `Error: unknown tool "${name}". Available: ${tools.map((t) => t.def.name).join(", ")}`;

  const executePrepared = async (p: PreparedCall): Promise<ToolOutcome> => {
    try {
      if (p.parseError) return { text: p.parseError, isError: true };
      if (p.validationError) return { text: p.validationError, isError: true };
      if (!p.tool) return { text: unknownToolError(p.toolCall.name), isError: true };
      if (signal?.aborted) return { text: "(interrupted)", isError: true };
      const ctx: ToolContext = signal ? { callId: p.toolCall.id, signal } : { callId: p.toolCall.id };
      const raw = await p.tool.run(p.args, ctx);
      return normalizeToolReturn(raw);
    } catch (err) {
      return { text: `Error: ${(err as Error)?.message ?? String(err)}`, isError: true };
    }
  };

  const resultEvent = (p: PreparedCall, outcome: ToolOutcome): Event => {
    const ev: Extract<Event, { kind: "result" }> = {
      kind: "result",
      callId: p.toolCall.id,
      name: p.toolCall.name,
      output: outcome.text,
      isError: outcome.isError,
    };
    if (outcome.details !== undefined) ev.details = outcome.details;
    return ev;
  };

  for (let step = 0; step < maxSteps; step++) {
    if (signal?.aborted) {
      yield { kind: "done", text: "(interrupted)" };
      return;
    }
    const requestMessages = await prepareRequestMessages();
    if (signal?.aborted) {
      yield { kind: "done", text: "(interrupted)" };
      return;
    }
    if (modelBudget && !modelBudget.tryConsume()) {
      yield {
        kind: "done",
        text: modelBudgetExhaustedText(modelBudget.limit),
        exhaustedBudget: { kind: "model_calls", limit: modelBudget.limit },
      };
      return;
    }
    const { reply, streamed } = yield* callModel(requestMessages, tools.map((t) => t.def));
    normalizeToolCallIds(reply);
    history.push(reply);
    yield { kind: "message", message: reply };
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

    if (reply.stopReason === "length" || reply.stopReason === "content_filter") {
      const truncated = reply.toolCalls.map((tc) => {
        const parsed = parseArgs(tc.args);
        return { tc, args: typeof parsed === "string" ? {} : parsed };
      });
      for (const p of truncated) {
        yield { kind: "call", callId: p.tc.id, name: p.tc.name, args: p.args };
      }
      const refused = reply.stopReason === "content_filter";
      const reason = reply.rawStopReason ?? reply.stopReason;
      for (const p of truncated) {
        const output = refused
          ? `Error: the model reply was refused by the provider safety filter (${reason}), so tool call "${p.tc.name}" (${p.tc.id}) was not executed. Respond with a safe alternative.`
          : `Error: the model reply was truncated (finish_reason=length), so tool call "${p.tc.name}" was not executed. Please resend the complete tool call.`;
        yield { kind: "result", callId: p.tc.id, name: p.tc.name, output, isError: true };
        history.push({ role: "tool", toolCallId: p.tc.id, content: output, summary: firstLine(output), toolName: p.tc.name, isError: true });
      }
      continue;
    }

    const prepared = reply.toolCalls.map(prepareCall);
    for (const p of prepared) {
      yield { kind: "call", callId: p.toolCall.id, name: p.toolCall.name, args: p.args };
    }

    // Parallel unless a tool is order-dependent, unknown, malformed, or vetoed.
    const parallelSafe = prepared.every((p) => {
      if (p.parseError || p.validationError) return false;
      if (!p.tool) return false;
      return p.tool.sequential !== true && p.tool.canParallel?.(p.args) !== false;
    });

    const budgetMessage = `Error: tool-call budget for this turn is exhausted (${maxToolCalls}). No further calls will run; give your final answer with what you have.`;
    const outcomes: Array<ToolOutcome | undefined> = new Array(prepared.length);

    if (parallelSafe) {
      const queue: Array<{ index: number; outcome: ToolOutcome }> = [];
      let wake: (() => void) | undefined;
      const push = (index: number, outcome: ToolOutcome) => {
        queue.push({ index, outcome });
        const w = wake;
        wake = undefined;
        w?.();
      };
      for (let i = 0; i < prepared.length; i++) {
        const p = prepared[i];
        if (toolCallsUsed >= maxToolCalls) {
          push(i, { text: budgetMessage, isError: true });
          continue;
        }
        toolCallsUsed++;
        void executePrepared(p).then(
          (outcome) => push(i, outcome),
          (err) => push(i, { text: `Error: ${(err as Error)?.message ?? String(err)}`, isError: true }),
        );
      }
      let received = 0;
      while (received < prepared.length) {
        while (queue.length === 0) {
          await new Promise<void>((resolve) => {
            wake = resolve;
          });
        }
        const { index, outcome } = queue.shift()!;
        received++;
        outcomes[index] = outcome;
        yield resultEvent(prepared[index], outcome);
      }
    } else {
      for (let i = 0; i < prepared.length; i++) {
        const p = prepared[i];
        let outcome: ToolOutcome;
        if (toolCallsUsed >= maxToolCalls) {
          outcome = { text: budgetMessage, isError: true };
        } else {
          toolCallsUsed++;
          outcome = await executePrepared(p);
        }
        outcomes[i] = outcome;
        yield resultEvent(p, outcome);
      }
    }

    // Every call gets a result in call order — history stays protocol-valid.
    for (let i = 0; i < prepared.length; i++) {
      const p = prepared[i];
      const outcome = outcomes[i]!;
      const summary = p.tool?.summarize?.(p.args, outcome.text) ?? firstLine(outcome.text);
      history.push({ role: "tool", toolCallId: p.toolCall.id, content: outcome.text, summary, toolName: p.toolCall.name, isError: outcome.isError });
    }

    if (toolCallsUsed >= maxToolCalls) {
      if (signal?.aborted) {
        yield { kind: "done", text: "(interrupted)" };
        return;
      }
      const synthMessages = await prepareRequestMessages();
      if (signal?.aborted) {
        yield { kind: "done", text: "(interrupted)" };
        return;
      }
      if (modelBudget && !modelBudget.tryConsume()) {
        yield {
          kind: "done",
          text: modelBudgetExhaustedText(modelBudget.limit),
          exhaustedBudget: { kind: "model_calls", limit: modelBudget.limit },
        };
        return;
      }
      const { reply: synthReply } = yield* callModel(synthMessages, []);
      normalizeToolCallIds(synthReply);
      const storedReply = { ...synthReply };
      delete storedReply.toolCalls;
      history.push(storedReply);
      yield { kind: "message", message: synthReply };
      if (synthReply.usage) yield { kind: "usage", usage: synthReply.usage };
      const text = synthReply.content || `(stopped: tool-call budget of ${maxToolCalls} exhausted)`;
      yield {
        kind: "done",
        text,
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
