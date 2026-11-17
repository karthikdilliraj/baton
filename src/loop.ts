// The agent loop, as an async generator.
// It yields events as things happen; the caller decides how to display them.
// The model call is injectable (ModelCall) so tests can run fully offline.
import { trimToolResults } from "./context.js";
import { complete, type AssistantMessage, type CompleteFn, type Message, type ToolDef } from "./llm.js";

export interface Tool {
  def: ToolDef;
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

    for (const toolCall of reply.toolCalls) {
      const parsed = parseArgs(toolCall.args);
      const args = typeof parsed === "string" ? {} : parsed;
      yield { kind: "call", name: toolCall.name, args };

      let output: string;
      if (typeof parsed === "string") {
        output = parsed; // JSON parse error
      } else {
        const tool = tools.find((t) => t.def.name === toolCall.name);
        if (!tool) {
          output = `Error: unknown tool "${toolCall.name}". Available: ${tools.map((t) => t.def.name).join(", ")}`;
        } else {
          try {
            output = await tool.run(args);
          } catch (err) {
            output = `Error: ${(err as Error).message}`; // errors go back to the model, not up the stack
          }
        }
      }

      yield { kind: "result", name: toolCall.name, output };
      history.push({ role: "tool", toolCallId: toolCall.id, content: output });
    }
  }
  yield { kind: "done", text: `(stopped: reached the ${maxSteps}-step limit)` };
}