// The agent loop, as an async generator.
// It yields events as things happen; the caller decides how to display them.
// The model call is injectable (ModelCall) so tests can run fully offline.
import { trimToolResults } from "./context.js";
import { complete, type AssistantMessage, type CompleteFn, type Message, type ToolDef } from "./llm.js";

export interface Tool {
  def: ToolDef;
  /** Read-only tools may run in parallel within a batch. Default: false (safe). */
  readonly?: boolean;
  /** Per-call parallel safety (e.g. delegate: safe iff the named subtree is read-only). */
  canParallel?: (args: Record<string, unknown>) => boolean;
  run(args: Record<string, unknown>): Promise<string>;
}

export type Event =
  | { kind: "delta"; text: string } // streamed token chunk (streaming mode only)
  | { kind: "say"; text: string } // intermediate commentary (non-streaming mode)
  | { kind: "call"; name: string; args: Record<string, unknown> }
  | { kind: "result"; name: string; output: string }
  | { kind: "done"; text: string }; // final answer

/**
 * A model call that yields text chunks as they arrive and RETURNS the final
 * assembled message. Non-streaming backends simply yield nothing.
 */
export type ModelCall = (
  messages: Message[],
  tools: ToolDef[],
) => AsyncGenerator<string, AssistantMessage>;

/** Adapt a plain promise-based complete() into a ModelCall. */
export function fromComplete(fn: CompleteFn): ModelCall {
  return async function* (messages, tools) {
    return await fn(messages, tools);
  };
}

/** Parse tool args defensively: bad JSON becomes an error the model can see. */
function parseArgs(raw: string): Record<string, unknown> | string {
  try {
    return raw.trim() ? JSON.parse(raw) : {};
  } catch (err) {
    return `Error: invalid JSON arguments: ${(err as Error).message}`;
  }
}

/**
 * Run one user turn to completion. Mutates `history` (that's the point:
 * every message, including tool results, becomes part of the conversation).
 */
export async function* turn(
  history: Message[],
  tools: Tool[],
  maxSteps = 10,
  call: ModelCall = fromComplete(complete),
): AsyncGenerator<Event> {
  for (let step = 0; step < maxSteps; step++) {
    // Cheap context defense: clip tool results from earlier turns, keep this turn's intact.
    const lastUser = history.map((m) => m.role).lastIndexOf("user");
    trimToolResults(history, lastUser === -1 ? history.length : lastUser);

    const gen = call(history, tools.map((t) => t.def));
    let streamed = false;
    let reply: AssistantMessage;
    for (;;) {
      const { value, done } = await gen.next();
      if (done) {
        reply = value;
        break;
      }
      streamed = true;
      yield { kind: "delta", text: value };
    }
    history.push(reply);

    if (!reply.toolCalls?.length) {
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
        return await tool.run(p.args);
      } catch (err) {
        return `Error: ${(err as Error).message}`; // errors go back to the model, not up the stack
      }
    };

    // Parallel only when EVERY call is known-safe with valid args: either a
    // read-only tool, or a tool that declares this specific call parallel-safe.
    // Anything that writes, runs shell, or is unknown stays sequential:
    // independent arguments don't guarantee independent side effects.
    const parallelSafe = prepared.every((p) => {
      if (p.parseError) return false;
      const tool = tools.find((t) => t.def.name === p.toolCall.name);
      if (!tool) return false;
      return tool.readonly === true || tool.canParallel?.(p.args) === true;
    });
    const outputs = parallelSafe
      ? await Promise.all(prepared.map(runOne)) // results keep call order regardless of finish order
      : await (async () => {
          const seq: string[] = [];
          for (const p of prepared) seq.push(await runOne(p));
          return seq;
        })();

    for (let i = 0; i < prepared.length; i++) {
      yield { kind: "result", name: prepared[i].toolCall.name, output: outputs[i] };
      history.push({ role: "tool", toolCallId: prepared[i].toolCall.id, content: outputs[i] });
    }
  }
  yield { kind: "done", text: `(stopped: reached the ${maxSteps}-step limit)` };
}