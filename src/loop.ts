// Step 3: the agent loop, as an async generator.
// It yields events as things happen; the caller decides how to display them.
import { trimToolResults } from "./context.js";
import { complete, type Message, type ToolDef } from "./llm.js";

export interface Tool {
  def: ToolDef;
  run(args: Record<string, unknown>): Promise<string>;
}

export type Event =
  | { kind: "say"; text: string } // intermediate commentary from the model
  | { kind: "call"; name: string; args: Record<string, unknown> }
  | { kind: "result"; name: string; output: string }
  | { kind: "done"; text: string }; // final answer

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
): AsyncGenerator<Event> {
  for (let step = 0; step < maxSteps; step++) {
    // Cheap context defense: clip tool results from earlier turns, keep this turn's intact.
    const lastUser = history.map((m) => m.role).lastIndexOf("user");
    trimToolResults(history, lastUser === -1 ? history.length : lastUser);

    const reply = await complete(history, tools.map((t) => t.def));
    history.push(reply);

    if (!reply.toolCalls?.length) {
      yield { kind: "done", text: reply.content ?? "" };
      return;
    }

    if (reply.content) yield { kind: "say", text: reply.content };

    for (const call of reply.toolCalls) {
      const parsed = parseArgs(call.args);
      const args = typeof parsed === "string" ? {} : parsed;
      yield { kind: "call", name: call.name, args };

      let output: string;
      if (typeof parsed === "string") {
        output = parsed; // JSON parse error
      } else {
        const tool = tools.find((t) => t.def.name === call.name);
        if (!tool) {
          output = `Error: unknown tool "${call.name}". Available: ${tools.map((t) => t.def.name).join(", ")}`;
        } else {
          try {
            output = await tool.run(args);
          } catch (err) {
            output = `Error: ${(err as Error).message}`; // errors go back to the model, not up the stack
          }
        }
      }

      yield { kind: "result", name: call.name, output };
      history.push({ role: "tool", toolCallId: call.id, content: output });
    }
  }
  yield { kind: "done", text: `(stopped: reached the ${maxSteps}-step limit)` };
}