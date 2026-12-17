// The model layer: one function that turns a conversation into the next message.
// Internally we use clean camelCase types; the OpenAI wire format stays in here.
// v0.3: finish reasons, typed ModelError, retries/backoff, idle streams, hooks.
import { inspectToolArgs } from "./args.js";

export type ToolCall = { id: string; name: string; args: string };

export interface Usage {
  input: number;
  output: number;
  cached: number;
}

export type StopReason = "stop" | "length" | "tool_calls" | "content_filter" | "unknown";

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
      stopReason?: StopReason;
      rawStopReason?: string;
    }
  | { role: "tool"; toolCallId: string; content: string; summary?: string; toolName?: string; isError?: boolean };

export type AssistantMessage = Extract<Message, { role: "assistant" }>;
export type ToolMessage = Extract<Message, { role: "tool" }>;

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
  timeoutMs?: number; // complete default 180s; streaming total timeout only when set
  extraBody?: Record<string, unknown>; // escape hatch for provider quirks
  sanitize?: boolean; // strip textual tool calls (default true)
  retry?: { maxRetries?: number; baseDelayMs?: number }; // default 1 retry, 300ms base
  idleTimeoutMs?: number; // streaming idle timeout, reset per chunk (default 300s)
  onRequest?: (body: Record<string, unknown>) => void; // final body, no credentials
}

/** Anything that can produce the next assistant message (real API or a mock). */
export type CompleteFn = (
  messages: Message[],
  tools?: ToolDef[],
  opts?: CallOptions,
) => Promise<AssistantMessage>;

/** Typed model-layer failure; retryable is always explicit. */
export class ModelError extends Error {
  status?: number;
  retryable: boolean;
  constructor(message: string, options: { retryable: boolean; status?: number }) {
    super(message);
    this.name = "ModelError";
    this.retryable = options.retryable;
    if (options.status !== undefined) this.status = options.status;
  }
}

const KNOWN_STOP_REASONS = new Set<StopReason>(["stop", "length", "tool_calls", "content_filter"]);

function stopFields(raw: unknown): { stopReason?: StopReason; rawStopReason?: string } {
  if (typeof raw !== "string" || raw.length === 0) return {};
  const stopReason: StopReason = KNOWN_STOP_REASONS.has(raw as StopReason) ? (raw as StopReason) : "unknown";
  return { stopReason, rawStopReason: raw };
}

function resolveConfig(opts: CallOptions = {}): { url: string; key: string; model: string } {
  const base = (opts.baseURL ?? process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1").replace(/\/+$/, "");
  const key = opts.apiKey ?? process.env.OPENAI_API_KEY ?? process.env.ALIBABA_TOKEN_PLAN_API_KEY ?? "";
  const model = opts.model ?? process.env.AGENT_MODEL ?? "gpt-4o-mini";
  return { url: `${base}/chat/completions`, key, model };
}

function wireToolArgs(raw: string): string {
  // Only valid JSON-object strings are replayed verbatim; everything else becomes {}.
  return inspectToolArgs(raw).kind === "object" ? raw : "{}";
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
        function: { name: c.name, arguments: wireToolArgs(c.args) },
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
      if (typeof m.stopReason === "string" && ["stop", "length", "tool_calls", "content_filter", "unknown"].includes(m.stopReason)) {
        out.stopReason = m.stopReason as StopReason;
      }
      if (typeof m.rawStopReason === "string") out.rawStopReason = m.rawStopReason;
      return out;
    }
    if (role === "tool") {
      const id = m.tool_call_id ?? m.toolCallId;
      if (typeof id !== "string" || typeof m.content !== "string") {
        throw new Error(`fromWire: message ${i} (tool) needs tool_call_id and content`);
      }
      const out: ToolMessage = { role: "tool", toolCallId: id, content: m.content };
      if (typeof m.summary === "string") out.summary = m.summary;
      if (typeof m.toolName === "string") out.toolName = m.toolName;
      if (typeof m.isError === "boolean") out.isError = m.isError;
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

interface WireToolCall {
  id?: string;
  function?: { name?: string; arguments?: unknown };
}

interface WireReply {
  content?: string | null;
  tool_calls?: WireToolCall[];
  reasoning_content?: string;
  reasoning?: string;
}

function toAssistant(m: WireReply, usage?: Usage, sanitize = true, finishReason?: unknown): AssistantMessage {
  const rawContent = typeof m.content === "string" ? m.content : null;
  const content = sanitize ? (rawContent ? sanitizeAnswer(rawContent) : null) : rawContent;
  const out: AssistantMessage = {
    role: "assistant",
    content,
    toolCalls: m.tool_calls?.map((c) => ({
      id: typeof c.id === "string" ? c.id : "",
      name: c.function?.name ?? "",
      args:
        typeof c.function?.arguments === "string"
          ? c.function.arguments
          : JSON.stringify(c.function?.arguments ?? {}),
    })),
  };
  if (m.reasoning_content) { out.thinking = m.reasoning_content; out.thinkingField = "reasoning_content"; }
  else if (m.reasoning) { out.thinking = m.reasoning; out.thinkingField = "reasoning"; }
  if (usage) out.usage = usage;
  Object.assign(out, stopFields(finishReason));
  return out;
}

// --- retries, deadlines, and aborts -------------------------------------------
const MAX_RETRY_DELAY_MS = 30_000;
const DEFAULT_IDLE_TIMEOUT_MS = 300_000;
const TERMINAL_GRACE_MS = 5000;
const retryAfterStore = new WeakMap<ModelError, number>();

function isRetryableStatus(status: number): boolean {
  return status === 408 || status === 429 || (status >= 500 && status <= 599);
}

function retrySettings(opts: CallOptions): { maxRetries: number; baseDelayMs: number } {
  const rawMax = opts.retry?.maxRetries;
  const rawBase = opts.retry?.baseDelayMs;
  const maxRetries = typeof rawMax === "number" && Number.isFinite(rawMax) ? Math.max(0, Math.floor(rawMax)) : 1;
  const baseDelayMs = typeof rawBase === "number" && Number.isFinite(rawBase) ? Math.max(0, rawBase) : 300;
  return { maxRetries, baseDelayMs };
}

function parseRetryAfter(header: string | null): number | undefined {
  if (!header) return undefined;
  const value = header.trim();
  if (!value) return undefined;
  let ms: number;
  if (/^\d+(?:\.\d+)?$/.test(value)) {
    ms = Number(value) * 1000;
  } else {
    const at = Date.parse(value);
    if (Number.isNaN(at)) return undefined;
    ms = at - Date.now();
  }
  if (!Number.isFinite(ms)) return undefined;
  return Math.min(Math.max(0, ms), MAX_RETRY_DELAY_MS);
}

function retryDelay(attempt: number, opts: CallOptions, err: unknown): number {
  if (err instanceof ModelError) {
    const headerMs = retryAfterStore.get(err);
    if (headerMs !== undefined) return headerMs;
  }
  const { baseDelayMs } = retrySettings(opts);
  return Math.min(baseDelayMs * 2 ** attempt, MAX_RETRY_DELAY_MS);
}

function abortReason(signal: AbortSignal): Error {
  const reason = (signal as { reason?: unknown }).reason;
  if (reason && typeof reason === "object" && typeof (reason as { name?: unknown }).name === "string") {
    return reason as Error;
  }
  return new DOMException("This operation was aborted", "AbortError");
}

function reasonFromSignal(signal: AbortSignal): Error {
  return signal.reason instanceof Error ? signal.reason : abortReason(signal);
}

function withAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(reasonFromSignal(signal));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => {
      cleanup();
      reject(reasonFromSignal(signal));
    };
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => { cleanup(); resolve(value); },
      (err) => { cleanup(); reject(err); },
    );
  });
}

function abortableSleep(ms: number, signal: AbortSignal | undefined, extraSignal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(abortReason(signal));
  if (extraSignal?.aborted) {
    const reason = extraSignal.reason;
    return Promise.reject(reason instanceof Error ? reason : abortReason(extraSignal));
  }
  if (ms <= 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      extraSignal?.removeEventListener("abort", onExtraAbort);
    };
    const timer = setTimeout(() => {
      cleanup();
      resolve();
    }, ms);
    const onAbort = () => {
      cleanup();
      reject(abortReason(signal!));
    };
    const onExtraAbort = () => {
      cleanup();
      const reason = extraSignal!.reason;
      reject(reason instanceof Error ? reason : abortReason(extraSignal!));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    extraSignal?.addEventListener("abort", onExtraAbort, { once: true });
  });
}

function forwardAbort(source: AbortSignal | undefined, controller: AbortController, reason?: () => unknown): () => void {
  if (!source) return () => {};
  const fire = () => {
    if (!controller.signal.aborted) controller.abort(reason ? reason() : abortReason(source));
  };
  if (source.aborted) {
    fire();
    return () => {};
  }
  source.addEventListener("abort", fire, { once: true });
  return () => source.removeEventListener("abort", fire);
}

function streamFailureMessage(err: unknown): string {
  if (err instanceof Error && err.message) return err.message;
  return String(err);
}

function errorMessageValue(error: unknown): string | undefined {
  if (typeof error === "string") return error;
  if (error && typeof error === "object") {
    const e = error as Record<string, unknown>;
    if (typeof e.message === "string") return e.message;
    if (e.error !== undefined) {
      const nested = errorMessageValue(e.error);
      if (nested !== undefined) return nested;
    }
  }
  return undefined;
}

function sseErrorMessage(error: unknown): string {
  const extracted = errorMessageValue(error);
  if (extracted !== undefined) return extracted;
  try {
    return JSON.stringify(error) ?? "Model stream error";
  } catch {
    return "Model stream error";
  }
}

function httpErrorMessage(body: string): string {
  let message: string | undefined;
  try {
    message = errorMessageValue(JSON.parse(body));
  } catch {
    // Plain or non-JSON bodies fall back to raw text below.
  }
  return (message ?? body).slice(0, 300);
}

function httpModelError(status: number, body: string, headers: Headers): ModelError {
  const err = new ModelError(`Model API ${status}: ${httpErrorMessage(body)}`, {
    retryable: isRetryableStatus(status),
    status,
  });
  const retryAfter = parseRetryAfter(headers.get("retry-after"));
  if (retryAfter !== undefined) retryAfterStore.set(err, retryAfter);
  return err;
}

const TEMPORARY_SSE_MESSAGE =
  /\boverload(?:ed|ing)?\b|\brate[\s_-]?limit(?:ed|ing|s)?\b|\btoo many requests\b|\btemporar(?:y|ily)[\s_-]+(?:unavailab\w*|not available)\b|\bservice[\s_-]+unavailable\b/i;

function mentionsMalformedToolArgs(message: string): boolean {
  const lower = message.toLowerCase();
  const bad =
    /\b(malformed|unreadable|invalid|unparseable|unparsable|corrupt|truncated|ill-formed)\b/.test(lower) ||
    /\bnot\s+(?:valid|readable|parseable|parsable|a\s+json\s+object)\b/.test(lower) ||
    /\b(?:unable to|could not|cannot|can't|failed to)\s+(?:be\s+)?(?:parse|read|decode|load|deserialize)/.test(lower) ||
    /\b(?:parse|parsing|syntax|json)\s+error\b/.test(lower);
  if (!bad) return false;
  const toolArgs =
    /\btool[\s_-]*(?:(?:call|use)[\s_-]*)?arguments?\b/.test(lower) ||
    /\btool[\s_-]*args?\b/.test(lower);
  const genericArgs = /\b(?:arguments?|args)\b/.test(lower) && /\b(?:tool|tool_calls?|function|call)\b/.test(lower);
  return toolArgs || genericArgs;
}

function isRetryableSymbol(value: unknown): boolean {
  if (typeof value !== "string") return false;
  const v = value.trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (!v) return false;
  return (
    v.includes("overload") ||
    v.includes("rate_limit") ||
    v.includes("ratelimit") ||
    v === "too_many_requests" ||
    v.includes("temporarily_unavailable") ||
    v.includes("temporary_unavailable")
  );
}

function sseErrorRetryable(error: unknown): boolean {
  const message = errorMessageValue(error) ?? "";
  if (mentionsMalformedToolArgs(message)) return false;
  if (TEMPORARY_SSE_MESSAGE.test(message)) return true;
  const objects: Record<string, unknown>[] = [];
  const add = (value: unknown) => {
    if (value && typeof value === "object" && !Array.isArray(value)) objects.push(value as Record<string, unknown>);
  };
  add(error);
  if (error && typeof error === "object") add((error as Record<string, unknown>).error);
  for (const obj of objects) {
    for (const field of [obj.status, obj.code]) {
      if (typeof field === "number" && isRetryableStatus(field)) return true;
      if (typeof field === "string" && /^\d{3}$/.test(field.trim()) && isRetryableStatus(Number(field.trim()))) return true;
    }
    if (isRetryableSymbol(obj.type) || isRetryableSymbol(obj.code)) return true;
  }
  return false;
}

/** Send the conversation, get the next assistant message. */
export async function complete(messages: Message[], tools: ToolDef[] = [], opts: CallOptions = {}): Promise<AssistantMessage> {
  const { url, key, model } = resolveConfig(opts);
  const body = buildBody(messages, tools, opts, model, false);
  const retry = retrySettings(opts);
  const sanitize = opts.sanitize !== false;
  const timeoutMs = opts.timeoutMs ?? 180_000;

  for (let attempt = 0; ; attempt++) {
    if (opts.signal?.aborted) throw abortReason(opts.signal);
    opts.onRequest?.(body);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (Number.isFinite(timeoutMs)) {
      timer = setTimeout(() => {
        if (!controller.signal.aborted) {
          controller.abort(new ModelError(`Model API request timed out after ${timeoutMs}ms`, { retryable: true }));
        }
      }, Math.max(0, timeoutMs));
    }
    const unlink = forwardAbort(opts.signal, controller);
    const cleanup = () => {
      if (timer !== undefined) { clearTimeout(timer); timer = undefined; }
      unlink();
    };
    let failure: unknown;
    try {
      let res: Response;
      try {
        res = await withAbort(
          fetch(url, {
            method: "POST",
            headers: { "content-type": "application/json", ...(key ? { authorization: `Bearer ${key}` } : {}) },
            body: JSON.stringify(body),
            signal: controller.signal,
          }),
          controller.signal,
        );
      } catch (err) {
        if (opts.signal?.aborted) throw abortReason(opts.signal);
        if (controller.signal.aborted && controller.signal.reason instanceof ModelError) throw controller.signal.reason;
        throw new ModelError(`Model API network error: ${streamFailureMessage(err)}`, { retryable: true });
      }
      if (!res.ok) {
        let text = "";
        try {
          text = await withAbort(res.text(), controller.signal);
        } catch {
          if (opts.signal?.aborted) throw abortReason(opts.signal);
          if (controller.signal.aborted && controller.signal.reason instanceof ModelError) throw controller.signal.reason;
        }
        if (opts.signal?.aborted) throw abortReason(opts.signal);
        throw httpModelError(res.status, text, res.headers);
      }
      let data: { choices?: Array<{ message?: WireReply; finish_reason?: string | null }>; usage?: Record<string, unknown> };
      try {
        data = (await withAbort(res.json(), controller.signal)) as typeof data;
      } catch (err) {
        if (opts.signal?.aborted) throw abortReason(opts.signal);
        if (controller.signal.aborted && controller.signal.reason instanceof ModelError) throw controller.signal.reason;
        throw new ModelError(`Model API response error: ${streamFailureMessage(err)}`, { retryable: true });
      }
      const choice = data.choices?.[0];
      const m = choice?.message;
      if (!m) throw new ModelError("Model API returned no message", { retryable: false });
      return toAssistant(m, parseUsage(data.usage), sanitize, choice?.finish_reason);
    } catch (err) {
      failure = err;
    } finally {
      cleanup();
    }
    if (opts.signal?.aborted) throw abortReason(opts.signal);
    const retryable = failure instanceof ModelError && failure.retryable;
    if (retryable && attempt < retry.maxRetries) {
      await abortableSleep(retryDelay(attempt, opts, failure), opts.signal);
      continue;
    }
    throw failure;
  }
}

/** Bind a client to per-chat defaults; per-call opts still override. */
export function createClient(defaults: CallOptions): { complete: CompleteFn; stream: typeof stream } {
  return {
    complete: (messages, tools = [], opts = {}) => complete(messages, tools, { ...defaults, ...opts }),
    stream: (messages, tools = [], opts = {}) => stream(messages, tools, { ...defaults, ...opts }),
  };
}

interface StreamCallFragment {
  index?: number;
  id?: string;
  function?: { name?: string; arguments?: unknown };
}

interface AssembledCall {
  id: string;
  name: string;
  args: string;
}

interface StreamChunk {
  choices?: Array<{
    delta?: WireReply & { tool_calls?: StreamCallFragment[] };
    finish_reason?: string | null;
  }>;
  usage?: Record<string, unknown>;
  error?: unknown;
}

/**
 * Streaming variant: yields text chunks as they arrive (SSE), returns the
 * assembled final message. Tool calls arrive as fragments; thinking is
 * accumulated for replay, never yielded.
 */
export async function* stream(messages: Message[], tools: ToolDef[] = [], opts: CallOptions = {}): AsyncGenerator<string, AssistantMessage> {
  const { url, key, model } = resolveConfig(opts);
  const body = buildBody(messages, tools, opts, model, true);
  const retry = retrySettings(opts);
  const sanitize = opts.sanitize !== false;
  const idleTimeoutMs = opts.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS;
  const totalTimeoutMs = opts.timeoutMs;
  let anyTextYielded = false;

  let totalController: AbortController | undefined;
  let totalTimer: ReturnType<typeof setTimeout> | undefined;
  if (totalTimeoutMs !== undefined) {
    totalController = new AbortController();
    if (Number.isFinite(totalTimeoutMs)) {
      totalTimer = setTimeout(() => {
        if (!totalController!.signal.aborted) {
          totalController!.abort(new ModelError(`Model stream timed out after ${totalTimeoutMs}ms`, { retryable: false }));
        }
      }, Math.max(0, totalTimeoutMs));
    }
  }

  try {
    for (let attempt = 0; ; attempt++) {
      if (opts.signal?.aborted) throw abortReason(opts.signal);
      if (totalController?.signal.aborted) {
        const reason = totalController.signal.reason;
        throw reason instanceof ModelError ? reason : new ModelError(`Model stream timed out after ${totalTimeoutMs}ms`, { retryable: false });
      }

      opts.onRequest?.(body);
      const controller = new AbortController();
      let idleTimer: ReturnType<typeof setTimeout> | undefined;
      let graceTimer: ReturnType<typeof setTimeout> | undefined;
      let reader: { cancel(): Promise<void>; releaseLock(): void } | undefined;
      let finishSeen = false;
      let doneSeen = false;
      let reachedEof = false;
      let failure: ModelError | undefined;

      let content = "";
      let thinking = "";
      let thinkingField: string | undefined;
      let usage: Usage | undefined;
      let finishRaw: string | undefined;
      const decoder = new TextDecoder();
      let buffer = "";
      type FragmentEntry = { id: string; name: string; args: string; index?: number };
      const entries: FragmentEntry[] = [];
      const byIndex = new Map<number, FragmentEntry>();
      const byId = new Map<string, FragmentEntry>();
      let latestCall: FragmentEntry | undefined;
      const pending: string[] = [];

      const armIdle = () => {
        if (!Number.isFinite(idleTimeoutMs)) return;
        if (idleTimer !== undefined) clearTimeout(idleTimer);
        idleTimer = setTimeout(() => {
          if (controller.signal.aborted) return;
          controller.abort(new ModelError(`Model stream idle timeout after ${idleTimeoutMs}ms`, { retryable: true }));
        }, Math.max(0, idleTimeoutMs));
      };
      const clearIdle = () => {
        if (idleTimer !== undefined) { clearTimeout(idleTimer); idleTimer = undefined; }
      };
      const clearGrace = () => {
        if (graceTimer !== undefined) { clearTimeout(graceTimer); graceTimer = undefined; }
      };
      const startGrace = () => {
        if (graceTimer !== undefined) return;
        const delay = Number.isFinite(idleTimeoutMs)
          ? Math.min(TERMINAL_GRACE_MS, Math.max(0, idleTimeoutMs))
          : TERMINAL_GRACE_MS;
        graceTimer = setTimeout(() => controller.abort(), delay);
      };
      const unlinkUser = forwardAbort(opts.signal, controller);
      const unlinkTotal = forwardAbort(totalController?.signal, controller, () => totalController?.signal.reason);

      try {
        armIdle();
        let res: Response;
        try {
          res = await withAbort(
            fetch(url, {
              method: "POST",
              headers: { "content-type": "application/json", ...(key ? { authorization: `Bearer ${key}` } : {}) },
              body: JSON.stringify(body),
              signal: controller.signal,
            }),
            controller.signal,
          );
        } catch (err) {
          if (opts.signal?.aborted) throw abortReason(opts.signal);
          if (controller.signal.aborted && controller.signal.reason instanceof ModelError) throw controller.signal.reason;
          throw new ModelError(`Model API network error: ${streamFailureMessage(err)}`, { retryable: true });
        }
        if (!res.ok) {
          let text = "";
          try {
            text = await withAbort(res.text(), controller.signal);
          } catch {
            if (opts.signal?.aborted) throw abortReason(opts.signal);
            if (controller.signal.aborted && controller.signal.reason instanceof ModelError) throw controller.signal.reason;
          }
          if (opts.signal?.aborted) throw abortReason(opts.signal);
          throw httpModelError(res.status, text, res.headers);
        }
        if (!res.body) throw new ModelError("Model API returned no body", { retryable: true });
        const bodyReader = res.body.getReader();
        reader = bodyReader;

        const processLine = (rawLine: string) => {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) return;
          const payload = line.slice(5).trim();
          if (!payload) return;
          if (payload === "[DONE]") { doneSeen = true; return; }
          let chunk: StreamChunk;
          try {
            chunk = JSON.parse(payload) as StreamChunk;
          } catch {
            return;
          }
          if (chunk && typeof chunk === "object" && chunk.error !== undefined && chunk.error !== null) {
            throw new ModelError(sseErrorMessage(chunk.error), { retryable: sseErrorRetryable(chunk.error) });
          }
          if (chunk?.usage) usage = parseUsage(chunk.usage);
          const choice = chunk?.choices?.[0];
          if (choice?.finish_reason !== undefined && choice.finish_reason !== null && choice.finish_reason !== "") {
            finishRaw = typeof choice.finish_reason === "string" ? choice.finish_reason : String(choice.finish_reason);
            if (!finishSeen) {
              finishSeen = true;
              startGrace();
            }
          }
          const delta = choice?.delta;
          if (!delta) return;
          if (typeof delta.content === "string" && delta.content.length > 0) {
            content += delta.content;
            pending.push(delta.content);
          }
          if (delta.reasoning_content) { thinking += delta.reasoning_content; thinkingField = "reasoning_content"; }
          else if (delta.reasoning) { thinking += delta.reasoning; thinkingField = "reasoning"; }
          for (const tc of delta.tool_calls ?? []) {
            let cur: FragmentEntry | undefined;
            const id = typeof tc.id === "string" ? tc.id : "";
            if (typeof tc.index === "number") {
              cur = byIndex.get(tc.index);
              const unindexed = id ? byId.get(id) : undefined;
              if (!cur && unindexed && unindexed.index === undefined) cur = unindexed;
              if (!cur) {
                cur = { id, name: "", args: "" };
                entries.push(cur);
              }
              cur.index = tc.index;
              byIndex.set(tc.index, cur);
            } else {
              cur = id ? byId.get(id) : latestCall;
              if (!cur) {
                cur = { id, name: "", args: "" };
                entries.push(cur);
              }
            }
            if (id) {
              if (!cur.id) cur.id = id;
              byId.set(id, cur);
            }
            latestCall = cur;
            const fn = tc.function;
            if (!fn) continue;
            if (typeof fn.name === "string" && fn.name.length > 0) cur.name += fn.name;
            if (typeof fn.arguments === "string") cur.args += fn.arguments;
            else if (fn.arguments !== undefined && fn.arguments !== null) cur.args += JSON.stringify(fn.arguments);
          }
        };

        const yieldPending = async function* (): AsyncGenerator<string> {
          while (pending.length > 0) {
            const text = pending.shift()!;
            anyTextYielded = true;
            yield text;
          }
        };

        for (;;) {
          if (!finishSeen) armIdle();
          let result: Awaited<ReturnType<typeof bodyReader.read>>;
          try {
            result = await withAbort(bodyReader.read(), controller.signal);
          } catch (err) {
            if (finishSeen && !opts.signal?.aborted) break;
            throw err;
          } finally {
            clearIdle();
          }
          const { done, value } = result;
          if (done) { reachedEof = true; break; }
          buffer += decoder.decode(value, { stream: true });
          let nl: number;
          while ((nl = buffer.indexOf("\n")) >= 0) {
            const line = buffer.slice(0, nl);
            buffer = buffer.slice(nl + 1);
            processLine(line);
            yield* yieldPending();
            if (doneSeen) break;
          }
          if (doneSeen) break;
        }
        if (reachedEof && !doneSeen) {
          buffer += decoder.decode();
          let nl: number;
          while ((nl = buffer.indexOf("\n")) >= 0) {
            const line = buffer.slice(0, nl);
            buffer = buffer.slice(nl + 1);
            processLine(line);
            yield* yieldPending();
            if (doneSeen) break;
          }
          if (!doneSeen && buffer.trim().length > 0) {
            processLine(buffer);
            buffer = "";
            yield* yieldPending();
          }
        }
        if (!doneSeen && !finishSeen) {
          throw new ModelError("Model stream ended before completion (no finish_reason or [DONE])", { retryable: true });
        }
      } catch (err) {
        failure = err instanceof ModelError ? err : new ModelError(`Model stream error: ${streamFailureMessage(err)}`, { retryable: true });
      } finally {
        clearIdle();
        clearGrace();
        unlinkUser();
        unlinkTotal();
        if (reader) {
          if (!reachedEof) {
            void reader.cancel().catch(() => {});
          }
          try { reader.releaseLock(); } catch { /* already released */ }
        }
      }

      if (opts.signal?.aborted) throw abortReason(opts.signal);
      if (failure) {
        if (!anyTextYielded && failure.retryable && attempt < retry.maxRetries) {
          await abortableSleep(retryDelay(attempt, opts, failure), opts.signal, totalController?.signal);
          continue;
        }
        throw failure;
      }

      const reserved = new Set(entries.map((e) => e.id).filter((id) => id.length > 0));
      const used = new Set<string>();
      let generated = 1;
      for (const e of entries) {
        if (!e.id) {
          do {
            e.id = `call_${generated++}`;
          } while (reserved.has(e.id) || used.has(e.id));
        }
        used.add(e.id);
      }
      const ordered = entries
        .map((entry, position) => ({ entry, position }))
        .sort((a, b) => {
          if (a.entry.index !== undefined && b.entry.index !== undefined) return a.entry.index - b.entry.index;
          if (a.entry.index !== undefined) return -1;
          if (b.entry.index !== undefined) return 1;
          return a.position - b.position;
        })
        .map((x) => x.entry);
      const calls: AssembledCall[] = ordered.filter((c) => c.name).map((c) => ({ id: c.id, name: c.name, args: c.args }));
      const rawContent = content.length > 0 ? content : null;
      const out: AssistantMessage = {
        role: "assistant",
        content: sanitize ? (rawContent ? sanitizeAnswer(rawContent) : null) : rawContent,
        toolCalls: calls.length ? calls : undefined,
      };
      if (thinking) { out.thinking = thinking; out.thinkingField = thinkingField; }
      if (usage) out.usage = usage;
      Object.assign(out, stopFields(finishRaw));
      return out;
    }
  } finally {
    if (totalTimer !== undefined) clearTimeout(totalTimer);
  }
}
