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

/**
 * Streaming variant: yields text chunks as they arrive (SSE), returns the
 * assembled final message. Tool calls arrive as indexed fragments and are
 * accumulated. Reasoning content (reasoning_content) is intentionally ignored.
 */
export async function* stream(messages: Message[], tools: ToolDef[] = []): AsyncGenerator<string, AssistantMessage> {
  const { url, key } = endpoint();
  const body: Record<string, unknown> = {
    model: process.env.AGENT_MODEL ?? "gpt-4o-mini",
    messages: messages.map(toWire),
    stream: true,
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
  if (!res.body) throw new Error("Model API returned no body");

  let content = "";
  const calls = new Map<number, { id: string; name: string; args: string }>();
  const decoder = new TextDecoder();
  const reader = res.body.getReader();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") continue;

      let chunk: {
        choices?: Array<{
          delta?: {
            content?: string;
            tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }>;
          };
        }>;
      };
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue; // keep-alive or partial junk — skip
      }
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;

      if (delta.content) {
        content += delta.content;
        yield delta.content;
      }
      for (const tc of delta.tool_calls ?? []) {
        const i = tc.index ?? 0;
        const cur = calls.get(i) ?? { id: "", name: "", args: "" };
        if (tc.id) cur.id = tc.id;
        if (tc.function?.name) cur.name += tc.function.name;
        if (tc.function?.arguments) cur.args += tc.function.arguments;
        calls.set(i, cur);
      }
    }
  }

  const toolCalls = [...calls.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, c]) => c)
    .filter((c) => c.name);
  return {
    role: "assistant",
    content: content || null,
    toolCalls: toolCalls.length ? toolCalls : undefined,
  };
}