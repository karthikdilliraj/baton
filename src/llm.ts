// The model layer: one function that turns a conversation into the next message.
// Internally we use clean camelCase types; the OpenAI wire format stays in here.

export type ToolCall = { id: string; name: string; args: string };

export type Message =
  | { role: "system"; content: string }
  | { role: "user"; content: string; summary?: true } // summary = compaction artifact, never dropped
  | { role: "assistant"; content: string | null; toolCalls?: ToolCall[] }
  | { role: "tool"; toolCallId: string; content: string };

export type AssistantMessage = Extract<Message, { role: "assistant" }>;

export interface ToolDef {
  name: string;
  description: string;
  parameters: Record<string, unknown>; // JSON Schema
}

/** Anything that can produce the next assistant message (real API or a mock). */
export type CompleteFn = (messages: Message[], tools?: ToolDef[]) => Promise<AssistantMessage>;

/** Convert our messages to the shape the API expects. */
function toWire(m: Message): Record<string, unknown> {
  if (m.role === "assistant") {
    const wire: Record<string, unknown> = { role: "assistant", content: m.content };
    if (m.toolCalls?.length) {
      wire.tool_calls = m.toolCalls.map((c) => ({
        id: c.id,
        type: "function",
        function: { name: c.name, arguments: c.args },
      }));
    }
    return wire;
  }
  if (m.role === "tool") {
    return { role: "tool", tool_call_id: m.toolCallId, content: m.content };
  }
  return { role: m.role, content: m.content };
}

function endpoint(): { url: string; key: string } {
  const base = (process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1").replace(/\/+$/, "");
  const key = process.env.OPENAI_API_KEY ?? process.env.ALIBABA_TOKEN_PLAN_API_KEY;
  if (!key) throw new Error("No API key: set OPENAI_API_KEY or ALIBABA_TOKEN_PLAN_API_KEY in .env");
  return { url: `${base}/chat/completions`, key };
}

/** Send the conversation, get the next assistant message. */
export async function complete(messages: Message[], tools: ToolDef[] = []): Promise<AssistantMessage> {
  const { url, key } = endpoint();
  const body: Record<string, unknown> = {
    model: process.env.AGENT_MODEL ?? "gpt-4o-mini",
    messages: messages.map(toWire),
  };
  if (tools.length) {
    body.tools = tools.map((t) => ({ type: "function", function: t }));
    body.tool_choice = "auto";
  }

  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(180_000),
  });
  if (!res.ok) {
    throw new Error(`Model API ${res.status}: ${(await res.text()).slice(0, 300)}`);
  }

  const data = (await res.json()) as {
    choices?: Array<{
      message?: {
        content?: string | null;
        tool_calls?: Array<{ id: string; function: { name: string; arguments: unknown } }>;
      };
    }>;
  };
  const m = data.choices?.[0]?.message;
  if (!m) throw new Error("Model API returned no message");

  return {
    role: "assistant",
    content: m.content ?? null,
    toolCalls: m.tool_calls?.map((c) => ({
      id: c.id,
      name: c.function.name,
      // most servers send a JSON string; some send an object — accept both
      args: typeof c.function.arguments === "string" ? c.function.arguments : JSON.stringify(c.function.arguments ?? {}),
    })),
  };
}