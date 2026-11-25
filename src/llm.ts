// The model layer: one function that turns a conversation into the next message.
// Internally we use clean camelCase types; the OpenAI wire format stays in here.
// v0.2: per-call endpoint config, thinking fields + replay, usage, retry,
// cancellation, empty-reply filtering, textual-tool-call hygiene.

export type ToolCall = { id: string; name: string; args: string };

export interface Usage {
  input: number;
  output: number;
  cached: number;
}

export type Message =
  | { role: "system"; content: string }
  | { role: "user"; content: string; summary?: true } // summary = compaction artifact, never dropped
  | {
      role: "assistant";
      content: string | null;
      toolCalls?: ToolCall[];
      thinking?: string; // replayed verbatim in the field it arrived in
      thinkingField?: string;
      usage?: Usage;
    }
  | { role: "tool"; toolCallId: string; content: string; summary?: string };

export type AssistantMessage = Extract<Message, { role: "assistant" }>;

export interface ToolDef {
  name: string;
  description: string;
  parameters: Record<string, unknown>; // JSON Schema
}

/** Thinking/reasoning request fields, per provider format. */
export interface ThinkingOptions {
  format: "openai" | "qwen" | "openrouter";
  effort?: "low" | "medium" | "high";
  enabled?: boolean; // qwen/openrouter: default true
  budget?: number; // qwen thinking_budget
}

/** Per-call (or per-client) overrides. Everything falls back to env, then defaults. */
export interface CallOptions {
  baseURL?: string;
  apiKey?: string;
  model?: string;
  maxTokens?: number; // sent ONLY when set
  thinking?: ThinkingOptions;
  /** OpenRouter routing: "deny" → zero-data-retention providers only. */
  dataRetention?: "allow" | "deny";
  toolChoice?: "auto" | "none" | "required"; // sent ONLY when set
  signal?: AbortSignal;
  timeoutMs?: number;
  extraBody?: Record<string, unknown>; // escape hatch for provider quirks
}

/** Anything that can produce the next assistant message (real API or a mock). */
export type CompleteFn = (
  messages: Message[],
  tools?: ToolDef[],
  opts?: CallOptions,
) => Promise<AssistantMessage>;

function resolveConfig(opts: CallOptions = {}): { url: string; key: string; model: string } {
  const base = (opts.baseURL ?? process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1").replace(/\/+$/, "");
  const key = opts.apiKey ?? process.env.OPENAI_API_KEY ?? process.env.ALIBABA_TOKEN_PLAN_API_KEY ?? "";
  const model = opts.model ?? process.env.AGENT_MODEL ?? "gpt-4o-mini";
  return { url: `${base}/chat/completions`, key, model };
}

/** Convert our messages to the API shape. Empty assistant replies are omitted
 * (Ollama rejects content:null with no tool calls). Thinking is replayed in
 * the field it arrived in. Internal-only fields never leak to the wire. */
export function toWire(m: Message): Record<string, unknown> | null {
  if (m.role === "assistant") {
    const hasContent = !!m.content && m.content.trim().length > 0;
    const hasCalls = !!m.toolCalls?.length;
    if (!hasContent && !hasCalls) return null; // drop empty replies
    const wire: Record<string, unknown> = { role: "assistant", content: m.content ?? null };
    if (hasCalls) {
      wire.tool_calls = m.toolCalls!.map((c) => ({
        id: c.id,
        type: "function",
        function: { name: c.name, arguments: c.args },
      }));
    }
    if (m.thinking) wire[m.thinkingField ?? "reasoning_content"] = m.thinking;
    return wire;
  }
  if (m.role === "tool") {
    return { role: "tool", tool_call_id: m.toolCallId, content: m.content };
  }
  return { role: m.role, content: m.content };
}

/** Rebuild internal history from a caller's stored messages (wire or internal
 * shape). Throws on invalid input — never feed garbage to the model. */
export function fromWire(stored: unknown[]): Message[] {
  if (!Array.isArray(stored)) throw new Error("fromWire: expected an array of messages");
  return stored.map((raw, i) => {
    const m = raw as Record<string, unknown>;
    if (!m || typeof m !== "object") throw new Error(`fromWire: message ${i} is not an object`);
    const role = m.role;
    if (role === "system" || role === "user") {
      if (typeof m.content !== "string") throw new Error(`fromWire: message ${i} (${role}) needs string content`);
      if (role === "user") {
        return m.summary === true ? { role: "user", content: m.content, summary: true } : { role: "user", content: m.content };
      }
      return { role: "system", content: m.content };
    }
    if (role === "assistant") {
      if (m.content !== null && typeof m.content !== "string") throw new Error(`fromWire: message ${i} bad content`);
      const out: AssistantMessage = { role: "assistant", content: (m.content as string | null) ?? null };
      const calls = (m.tool_calls ?? m.toolCalls) as unknown;
      if (calls !== undefined) {
        if (!Array.isArray(calls)) throw new Error(`fromWire: message ${i} tool_calls must be an array`);
        out.toolCalls = calls.map((c: Record<string, unknown>, j: number) => {
          const fn = (c.function ?? c) as Record<string, unknown>;
          const id = c.id;
          const name = fn.name;
          const args = fn.arguments ?? fn.args;
          if (typeof id !== "string" || typeof name !== "string") {
            throw new Error(`fromWire: message ${i} tool call ${j} needs id and name`);
          }
          return { id, name, args: typeof args === "string" ? args : JSON.stringify(args ?? {}) };
        });
      }
      if (typeof m.thinking === "string") out.thinking = m.thinking;
      if (typeof m.thinkingField === "string") out.thinkingField = m.thinkingField;
      if (typeof m.reasoning_content === "string") { out.thinking = m.reasoning_content; out.thinkingField = "reasoning_content"; }
      if (typeof m.reasoning === "string") { out.thinking = m.reasoning; out.thinkingField = "reasoning"; }
      return out;
    }
    if (role === "tool") {
      const id = m.tool_call_id ?? m.toolCallId;
      if (typeof id !== "string" || typeof m.content !== "string") {
        throw new Error(`fromWire: message ${i} (tool) needs tool_call_id and content`);
      }
      const out: Message = { role: "tool", toolCallId: id, content: m.content };
      if (typeof m.summary === "string") (out as { summary?: string }).summary = m.summary;
      return out;
    }
    throw new Error(`fromWire: message ${i} has unknown role '${String(role)}'`);
  });
}

/** Strip tool calls the model wrote as prose instead of proper tool_calls. */
export function sanitizeAnswer(text: string): string {
  let out = text;
  const patterns = [
    /```(?:tool_call|tool_calls|function_call|function_calls)[\s\S]*?```/gi,
    /<tool_call>[\s\S]*?<\/tool_call>/gi,
    /<function_calls>[\s\S]*?<\/function_calls>/gi,
    /<\|tool_call_begin\|>[\s\S]*?<\|tool_call_end\|>/g,
  ];
  for (const p of patterns) out = out.replace(p, "");
  out = out.trim();
  if (text.trim().length > 0 && out.length === 0) {
    throw new Error("model answer contained only textual tool calls (no real content)");
  }
  return out;
}

function thinkingFields(t: ThinkingOptions): Record<string, unknown> {
  if (t.format === "openai") {
    return t.effort ? { reasoning_effort: t.effort } : {};
  }
  if (t.format === "qwen") {
    const out: Record<string, unknown> = { enable_thinking: t.enabled !== false };
    if (t.budget !== undefined) out.thinking_budget = t.budget;
    return out;
  }
  // openrouter
  const reasoning: Record<string, unknown> = {};
  if (t.enabled === false) reasoning.enabled = false;
  else if (t.effort) reasoning.effort = t.effort;
  return Object.keys(reasoning).length ? { reasoning } : {};
}

function buildBody(messages: Message[], tools: ToolDef[], opts: CallOptions, model: string, stream: boolean): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model,
    messages: messages.map(toWire).filter((m): m is Record<string, unknown> => m !== null),
  };
  if (tools.length) {
    body.tools = tools.map((t) => ({ type: "function", function: t }));
    if (opts.toolChoice) body.tool_choice = opts.toolChoice; // omit by default — server default is auto
  }
  if (opts.maxTokens !== undefined) body.max_tokens = opts.maxTokens; // only when configured
  if (opts.thinking) Object.assign(body, thinkingFields(opts.thinking));
  if (opts.dataRetention === "deny") {
    body.provider = { ...(body.provider as object ?? {}), data_collection: "deny" };
  }
  if (stream) {
    body.stream = true;
    body.stream_options = { include_usage: true };
  }
  if (opts.extraBody) Object.assign(body, opts.extraBody);
  return body;
}

function parseUsage(u: Record<string, unknown> | undefined): Usage | undefined {
  if (!u) return undefined;
  const details = (u.prompt_tokens_details ?? {}) as Record<string, unknown>;
  return {
    input: Number(u.prompt_tokens ?? 0),
    output: Number(u.completion_tokens ?? 0),
    cached: Number(details.cached_tokens ?? 0),
  };
}

interface WireReply {
  content?: string | null;
  tool_calls?: Array<{ id: string; function: { name: string; arguments: unknown } }>;
  reasoning_content?: string;
  reasoning?: string;
}

function toAssistant(m: WireReply, usage?: Usage): AssistantMessage {
  const out: AssistantMessage = {
    role: "assistant",
    content: m.content ? sanitizeAnswer(m.content) : null,
    toolCalls: m.tool_calls?.map((c) => ({
      id: c.id,
      name: c.function.name,
      args: typeof c.function.arguments === "string" ? c.function.arguments : JSON.stringify(c.function.arguments ?? {}),
    })),
  };
  if (m.reasoning_content) { out.thinking = m.reasoning_content; out.thinkingField = "reasoning_content"; }
  else if (m.reasoning) { out.thinking = m.reasoning; out.thinkingField = "reasoning"; }
  if (usage) out.usage = usage;
  return out;
}

function requestSignal(opts: CallOptions): AbortSignal {
  const timeout = AbortSignal.timeout(opts.timeoutMs ?? 180_000);
  return opts.signal ? AbortSignal.any([timeout, opts.signal]) : timeout;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function post(url: string, key: string, body: Record<string, unknown>, opts: CallOptions): Promise<Response> {
  // Retry ONCE on network failure or 5xx. 4xx and aborts are never retried.
  for (let attempt = 0; ; attempt++) {
    let res: Response;
    try {
      res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json", ...(key ? { authorization: `Bearer ${key}` } : {}) },
        body: JSON.stringify(body),
        signal: requestSignal(opts),
      });
    } catch (err) {
      if (opts.signal?.aborted || attempt >= 1) throw err;
      await sleep(300); // network failure → one retry
      continue;
    }
    if (res.status >= 500 && attempt < 1) {
      await sleep(300);
      continue;
    }
    if (!res.ok) {
      throw new Error(`Model API ${res.status}: ${(await res.text()).slice(0, 300)}`);
    }
    return res;
  }
}

/** Send the conversation, get the next assistant message. */
export async function complete(messages: Message[], tools: ToolDef[] = [], opts: CallOptions = {}): Promise<AssistantMessage> {
  const { url, key, model } = resolveConfig(opts);
  const res = await post(url, key, buildBody(messages, tools, opts, model, false), opts);
  const data = (await res.json()) as { choices?: Array<{ message?: WireReply }>; usage?: Record<string, unknown> };
  const m = data.choices?.[0]?.message;
  if (!m) throw new Error("Model API returned no message");
  return toAssistant(m, parseUsage(data.usage));
}

/** Bind a client to per-chat defaults; per-call opts still override. */
export function createClient(defaults: CallOptions): { complete: CompleteFn; stream: typeof stream } {
  return {
    complete: (messages, tools = [], opts = {}) => complete(messages, tools, { ...defaults, ...opts }),
    stream: (messages, tools = [], opts = {}) => stream(messages, tools, { ...defaults, ...opts }),
  };
}

/**
 * Streaming variant: yields text chunks as they arrive (SSE), returns the
 * assembled final message. Tool calls arrive as indexed fragments; thinking
 * (reasoning_content / reasoning) is accumulated for replay, never yielded.
 */
export async function* stream(messages: Message[], tools: ToolDef[] = [], opts: CallOptions = {}): AsyncGenerator<string, AssistantMessage> {
  const { url, key, model } = resolveConfig(opts);
  const res = await post(url, key, buildBody(messages, tools, opts, model, true), opts);
  if (!res.body) throw new Error("Model API returned no body");

  let content = "";
  let thinking = "";
  let thinkingField: string | undefined;
  let usage: Usage | undefined;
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
        choices?: Array<{ delta?: WireReply & { tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }> } }>;
        usage?: Record<string, unknown>;
      };
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk.usage) usage = parseUsage(chunk.usage);
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;

      if (delta.content) {
        content += delta.content;
        yield delta.content;
      }
      if (delta.reasoning_content) { thinking += delta.reasoning_content; thinkingField = "reasoning_content"; }
      else if (delta.reasoning) { thinking += delta.reasoning; thinkingField = "reasoning"; }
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

  const toolCalls = [...calls.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c).filter((c) => c.name);
  const out: AssistantMessage = {
    role: "assistant",
    content: content ? sanitizeAnswer(content) : null,
    toolCalls: toolCalls.length ? toolCalls : undefined,
  };
  if (thinking) { out.thinking = thinking; out.thinkingField = thinkingField; }
  if (usage) out.usage = usage;
  return out;
}