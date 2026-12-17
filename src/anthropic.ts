import { inspectToolArgs } from "./args.js";
import {
  isAnthropicContent, sanitizeAnswer, type AnthropicContentBlock, type AssistantMessage, type CallOptions,
  type Message, type StopReason, type ToolCall, type ToolDef, type Usage,
} from "./llm.js";
import {
  abortableSleep, abortReason, DEFAULT_IDLE_TIMEOUT_MS, forwardAbort, httpModelError, ModelError,
  retryDelay, retrySettings, sseErrorMessage, sseErrorRetryable, streamFailureMessage, withAbort,
} from "./model-transport.js";

export type AnthropicThinkingBlockBinding = {
  prefix_mismatch_behavior: "drop_block" | "error";
};

export type AnthropicThinking =
  | { type: "adaptive"; display?: "summarized" | "omitted"; block_binding?: AnthropicThinkingBlockBinding }
  | { type: "enabled"; budget_tokens: number; display?: "summarized" | "omitted" }
  | { type: "disabled" };

export interface AnthropicCallOptions extends Pick<CallOptions,
  "baseURL" | "apiKey" | "model" | "maxTokens" | "toolChoice" | "signal" | "timeoutMs" |
  "extraBody" | "sanitize" | "retry" | "idleTimeoutMs" | "onRequest"
> {
  apiVersion?: string;
  beta?: readonly string[];
  thinking?: AnthropicThinking;
  cacheControl?: { type: "ephemeral"; ttl?: "5m" | "1h" };
}

type JsonObject = Record<string, unknown>;

const DEFAULT_STREAM_MAX_TOKENS = 64_000;
const DEFAULT_COMPLETE_MAX_TOKENS = 16_000;

function object(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function string(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function textBlock(text: string): AnthropicContentBlock {
  return { type: "text", text };
}

function toolUse(call: ToolCall): AnthropicContentBlock {
  const input = inspectToolArgs(call.args);
  return { type: "tool_use", id: call.id, name: call.name, input: input.kind === "object" ? input.value : {} };
}

function textFrom(blocks: readonly AnthropicContentBlock[]): string {
  return blocks.filter((block) => block.type === "text").map((block) => string(block.text)).join("");
}

function modelId(model: string): string {
  const lower = model.toLowerCase();
  const start = lower.lastIndexOf("claude-");
  return start >= 0 ? lower.slice(start) : lower;
}

function anthropicModelOutputCap(model: string): number | undefined {
  const id = modelId(model);
  if (/^claude-opus-4(?:$|[@:]|-[01](?=$|[-@:])|-(?:20\d{6}|latest)(?=$|[-@:]))/.test(id)) return 32_000;
  if (/^claude-3-5-(?:sonnet|haiku)/.test(id)) return 8_192;
  if (/^claude-3-(?:opus|sonnet|haiku)/.test(id)) return 4_096;
  if (/^claude-(?:2|instant)/.test(id)) return 4_096;
  return undefined;
}

function defaultMaxTokens(model: string, streaming: boolean): number {
  const preferred = streaming ? DEFAULT_STREAM_MAX_TOKENS : DEFAULT_COMPLETE_MAX_TOKENS;
  const cap = anthropicModelOutputCap(model);
  return cap === undefined ? preferred : Math.min(preferred, cap);
}

const FORCED_TOOL_CHOICE_REJECTED = [
  "claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1",
  "claude-opus-5-5", "claude-sonnet-5-5",
];

function rejectsForcedToolChoice(model: string): boolean {
  const id = modelId(model);
  return FORCED_TOOL_CHOICE_REJECTED.some((name) =>
    id === name || id.startsWith(`${name}-`) || id.startsWith(`${name}@`) || id.startsWith(`${name}:`));
}

function jsonEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((value, index) => jsonEqual(value, b[index]));
  }
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left);
  if (keys.length !== Object.keys(right).length) return false;
  return keys.every((key) => Object.hasOwn(right, key) && jsonEqual(left[key], right[key]));
}

function lastFallbackIndex(blocks: readonly AnthropicContentBlock[]): number {
  let index = -1;
  for (let i = 0; i < blocks.length; i++) {
    if (blocks[i].type === "fallback") index = i;
  }
  return index;
}

function filterFallbackBlocks(blocks: readonly AnthropicContentBlock[]): readonly AnthropicContentBlock[] {
  const finalFallback = lastFallbackIndex(blocks);
  if (finalFallback < 0) return blocks;
  return blocks.filter((block, index) => {
    if (block.type === "fallback") return true;
    if (index > finalFallback) return true;
    if (block.type === "text") return true;
    if (block.type === "thinking" || block.type === "redacted_thinking" || block.type === "connector_text") return false;
    if (block.type === "tool_use") return false;
    if (block.type === "server_tool_use") {
      const id = string(block.id);
      return id.length > 0 && blocks.some((other) => string(other.tool_use_id) === id);
    }
    return true;
  });
}

function semanticInputMatches(block: AnthropicContentBlock, call: ToolCall): boolean {
  const inspected = inspectToolArgs(call.args);
  if (inspected.kind !== "object") return false;
  const input = block.input === undefined ? {} : block.input;
  return jsonEqual(inspected.value, input);
}

function matchesNativeProjection(
  message: AssistantMessage,
  blocks: readonly AnthropicContentBlock[],
  calls: readonly ToolCall[],
): boolean {
  if (textFrom(blocks) !== (message.content ?? "")) return false;
  const nativeCalls = blocks.filter((block) => block.type === "tool_use");
  if (nativeCalls.length !== calls.length) return false;
  return nativeCalls.every((block, index) => {
    const call = calls[index];
    return string(block.id) === call.id && string(block.name) === call.name && semanticInputMatches(block, call);
  });
}

function replayAssistant(message: AssistantMessage): AnthropicContentBlock[] {
  const calls = message.toolCalls ?? [];
  const raw = message.anthropicContent ?? [];
  if (!message.content && !calls.length && !raw.length) return [];
  const eligible = filterFallbackBlocks(raw);
  const stoppedEarly = message.stopReason === "length" || message.stopReason === "content_filter";
  const native = stoppedEarly
    ? eligible.filter((block) => block.type !== "thinking" || !!string(block.signature))
    : eligible;
  if (matchesNativeProjection(message, native, calls)) return [...native];
  const keepText = textFrom(native) === (message.content ?? "");
  const content: AnthropicContentBlock[] = [];
  let callIndex = 0;
  for (const block of native) {
    if (block.type === "fallback") {
      content.push(block);
    } else if (block.type === "thinking" && typeof block.signature === "string" && block.signature) {
      content.push(block);
    } else if (block.type === "redacted_thinking" && typeof block.data === "string") {
      content.push(block);
    } else if (block.type === "text") {
      if (keepText && string(block.text)) content.push(block);
    } else if (block.type === "tool_use") {
      const call = calls[callIndex++];
      if (call) content.push(toolUse(call));
    }
  }
  if (!keepText && message.content) {
    const firstCall = content.findIndex((block) => block.type === "tool_use");
    content.splice(firstCall < 0 ? content.length : firstCall, 0, textBlock(message.content));
  }
  content.push(...calls.slice(callIndex).map(toolUse));
  return content;
}

function endsWithServerToolResult(content: readonly AnthropicContentBlock[]): boolean {
  const last = content.at(-1);
  if (!last) return false;
  return last.type === "tool_result" || last.type.endsWith("_tool_result") || last.type.endsWith("_result");
}

function validateSystemPlacement(messages: ReadonlyArray<{ role: "user" | "assistant" | "system"; content: AnthropicContentBlock[] }>): void {
  let i = 0;
  while (i < messages.length) {
    if (messages[i].role !== "system") { i++; continue; }
    const start = i;
    while (i < messages.length && messages[i].role === "system") i++;
    const before = messages[start - 1];
    const after = messages[i];
    const followsTurn = !!before && (before.role === "user" || (before.role === "assistant" && endsWithServerToolResult(before.content)));
    const precedesAssistant = !after || after.role === "assistant";
    if (!followsTurn || !precedesAssistant) {
      throw new ModelError(
        "Anthropic mid-conversation system message must follow a user/tool-result turn (or an assistant ending in a server tool result) and precede an assistant or end the array",
        { retryable: false },
      );
    }
  }
}

function buildBody(history: Message[], tools: ToolDef[], opts: AnthropicCallOptions, model: string, streaming: boolean): JsonObject {
  const messages: { role: "user" | "assistant" | "system"; content: AnthropicContentBlock[] }[] = [];
  const system: AnthropicContentBlock[] = [];
  let leadingSystem = 0;
  while (leadingSystem < history.length && history[leadingSystem].role === "system") leadingSystem++;
  for (const [index, message] of history.entries()) {
    if (message.role === "system") {
      if (!message.content) continue;
      if (index < leadingSystem) system.push(textBlock(message.content));
      else messages.push({ role: "system", content: [textBlock(message.content)] });
    } else if (message.role === "assistant") {
      const content = replayAssistant(message);
      if (content.length) messages.push({ role: "assistant", content });
    } else if (message.role === "tool") {
      const result: AnthropicContentBlock = {
        type: "tool_result", tool_use_id: message.toolCallId, content: message.content,
      };
      if (message.isError !== undefined) result.is_error = message.isError;
      const previous = messages.at(-1);
      if (previous?.role === "user" && previous.content.every((block) => block.type === "tool_result")) {
        previous.content.push(result);
      } else {
        messages.push({ role: "user", content: [result] });
      }
    } else if (message.content) {
      messages.push({ role: "user", content: [textBlock(message.content)] });
    }
  }
  validateSystemPlacement(messages);
  const body: JsonObject = {
    ...opts.extraBody, model,
    max_tokens: opts.maxTokens ?? defaultMaxTokens(model, streaming),
    messages,
  };
  if (system.length) body.system = system;
  if (tools.length) {
    body.tools = tools.map(({ name, description, parameters, strict }) => ({
      name, description, input_schema: parameters,
      ...(strict !== undefined ? { strict } : {}),
    }));
    if (opts.toolChoice) body.tool_choice = { type: opts.toolChoice === "required" ? "any" : opts.toolChoice };
  } else {
    delete body.tools;
    delete body.tool_choice;
  }
  if (opts.thinking) body.thinking = opts.thinking;
  if (opts.cacheControl) body.cache_control = opts.cacheControl;
  if (streaming) body.stream = true;
  else delete body.stream;
  return body;
}

const stopReasons: ReadonlyMap<string, StopReason> = new Map([
  ["end_turn", "stop"], ["stop_sequence", "stop"], ["tool_use", "tool_calls"],
  ["max_tokens", "length"], ["model_context_window_exceeded", "length"], ["refusal", "content_filter"],
]);

function usageFrom(raw: JsonObject): Usage {
  const count = (field: string) => typeof raw[field] === "number" ? raw[field] : 0;
  const cached = count("cache_read_input_tokens");
  const cacheWrite = typeof raw.cache_creation_input_tokens === "number" ? raw.cache_creation_input_tokens : undefined;
  const usage: Usage = {
    input: count("input_tokens") + count("cache_creation_input_tokens") + cached,
    output: count("output_tokens"),
    cached,
  };
  if (cacheWrite !== undefined) usage.cacheWrite = cacheWrite;
  return usage;
}

function assistant(
  blocks: AnthropicContentBlock[],
  rawStop: unknown,
  usage: JsonObject | undefined,
  sanitize: boolean,
  partialInputs: ReadonlyMap<number, string> = new Map(),
  model?: string,
): AssistantMessage {
  const text = textFrom(blocks);
  const reply: AssistantMessage = {
    role: "assistant",
    content: text ? (sanitize ? sanitizeAnswer(text) : text) : null,
    anthropicContent: blocks,
  };
  if (model !== undefined) reply.model = model;
  const finalFallback = lastFallbackIndex(blocks);
  for (const [index, block] of blocks.entries()) {
    if (block.type !== "tool_use") continue;
    if (finalFallback >= 0 && index < finalFallback) continue;
    if (!string(block.id) || !string(block.name)) {
      throw new ModelError("Anthropic returned a tool call without an id or name", { retryable: false });
    }
    const partial = partialInputs.get(index);
    const args = partial || JSON.stringify(block.input ?? {});
    (reply.toolCalls ??= []).push({ id: string(block.id), name: string(block.name), args });
  }
  if (typeof rawStop === "string") {
    reply.rawStopReason = rawStop;
    reply.stopReason = stopReasons.get(rawStop) ?? "unknown";
  }
  if (usage) reply.usage = usageFrom(usage);
  return reply;
}

async function* events(
  body: ReadableStream<Uint8Array>,
  controller: AbortController,
  idleMs: number,
): AsyncGenerator<JsonObject> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eof = false;
  let data: string[] = [];
  try {
    while (!eof) {
      const timer = Number.isFinite(idleMs) ? setTimeout(() => controller.abort(
        new ModelError(`Anthropic stream idle timeout after ${idleMs}ms`, { retryable: true }),
      ), idleMs) : undefined;
      try {
        const chunk = await withAbort(reader.read(), controller.signal);
        eof = chunk.done;
        buffer += eof ? decoder.decode() + "\n\n" : decoder.decode(chunk.value, { stream: true });
      } finally {
        if (timer !== undefined) clearTimeout(timer);
      }
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).replace(/\r$/, "");
        buffer = buffer.slice(newline + 1);
        if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        if (line || !data.length) continue;
        let event: JsonObject | undefined;
        try {
          event = object(JSON.parse(data.join("\n")));
        } catch {
          throw new ModelError("Anthropic returned invalid SSE data", { retryable: true });
        }
        data = [];
        if (event) yield event;
      }
    }
  } finally {
    if (!eof) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function append(block: AnthropicContentBlock, field: string, value: unknown): void {
  block[field] = string(block[field]) + string(value);
}

async function* streamReply(
  body: ReadableStream<Uint8Array>,
  controller: AbortController,
  opts: AnthropicCallOptions,
  model: string,
): AsyncGenerator<string, AssistantMessage> {
  const blocks: AnthropicContentBlock[] = [];
  const partialInputs = new Map<number, string>();
  let usage: JsonObject | undefined;
  let rawStop: unknown;
  let started = false;
  for await (const event of events(body, controller, opts.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS)) {
    if (controller.signal.aborted) throw abortReason(controller.signal);
    if (event.type === "error") {
      throw new ModelError(sseErrorMessage(event.error), { retryable: sseErrorRetryable(event.error) });
    }
    if (event.type === "message_start") {
      const message = object(event.message);
      if (!message) throw new ModelError("Anthropic stream has no starting message", { retryable: true });
      started = true;
      usage = object(message.usage);
      rawStop = message.stop_reason;
      if (isAnthropicContent(message.content)) {
        blocks.push(...message.content);
        const text = textFrom(message.content);
        if (text) yield text;
      }
    } else if (event.type === "content_block_start") {
      const block = object(event.content_block);
      const index = event.index;
      if (!block || typeof block.type !== "string" || typeof index !== "number" || index !== blocks.length) {
        throw new ModelError("Anthropic stream returned an invalid content block", { retryable: true });
      }
      blocks[index] = { ...block, type: block.type };
      if (block.type === "text" && string(block.text)) yield string(block.text);
    } else if (event.type === "content_block_delta") {
      const index = event.index;
      const delta = object(event.delta);
      const block = typeof index === "number" ? blocks[index] : undefined;
      if (!block || !delta || typeof index !== "number") continue;
      switch (delta.type) {
        case "text_delta":
          append(block, "text", delta.text);
          if (string(delta.text)) yield string(delta.text);
          break;
        case "thinking_delta":
          append(block, "thinking", delta.thinking);
          break;
        case "signature_delta":
          append(block, "signature", delta.signature);
          break;
        case "input_json_delta":
          partialInputs.set(index, (partialInputs.get(index) ?? "") + string(delta.partial_json));
          break;
      }
    } else if (event.type === "content_block_stop" && typeof event.index === "number") {
      const block = blocks[event.index];
      const partial = partialInputs.get(event.index);
      if (block?.type === "tool_use" && partial) {
        const inspected = inspectToolArgs(partial);
        if (inspected.kind === "object") block.input = inspected.value;
      }
    } else if (event.type === "message_delta") {
      const delta = object(event.delta);
      if (delta?.stop_reason != null) rawStop = delta.stop_reason;
      if (event.usage) usage = { ...usage, ...object(event.usage) };
    } else if (event.type === "message_stop" && started) {
      return assistant(blocks, rawStop, usage, opts.sanitize === true, partialInputs, model);
    }
  }
  throw new ModelError("Anthropic stream ended before message_stop", { retryable: true });
}

async function* request(
  messages: Message[], tools: ToolDef[], opts: AnthropicCallOptions, streaming: boolean,
): AsyncGenerator<string, AssistantMessage> {
  const model = opts.model ?? process.env.ANTHROPIC_MODEL;
  if (!model) throw new ModelError("Set ANTHROPIC_MODEL or pass an Anthropic model", { retryable: false });
  if (tools.length && opts.toolChoice === "required" && rejectsForcedToolChoice(model)) {
    throw new ModelError(
      `Anthropic model ${model} rejects forced tool choice (tool_choice any/tool). Use toolChoice "auto" and request the tool in the prompt, or set strict: true for schema-valid arguments.`,
      { retryable: false },
    );
  }
  const base = (opts.baseURL ?? process.env.ANTHROPIC_BASE_URL ?? "https://api.anthropic.com").replace(/\/+$/, "");
  const url = `${base.endsWith("/v1") ? base : `${base}/v1`}/messages`;
  const apiKey = opts.apiKey || process.env.ANTHROPIC_API_KEY || "";
  const authToken = apiKey ? "" : (process.env.ANTHROPIC_AUTH_TOKEN || "");
  const headers: Record<string, string> = {
    "content-type": "application/json",
    "anthropic-version": opts.apiVersion ?? process.env.ANTHROPIC_API_VERSION ?? "2026-10-21",
  };
  if (apiKey) headers["x-api-key"] = apiKey;
  if (authToken) headers["authorization"] = `Bearer ${authToken}`;
  if (opts.beta?.length) headers["anthropic-beta"] = opts.beta.join(",");
  const body = buildBody(messages, tools, opts, model, streaming);
  const { maxRetries } = retrySettings(opts);
  const totalMs = opts.timeoutMs ?? (streaming ? Infinity : 180_000);
  const deadline = new AbortController();
  const timeout = Number.isFinite(totalMs) ? setTimeout(() => deadline.abort(
    new ModelError(`Anthropic request timed out after ${totalMs}ms`, { retryable: true }),
  ), totalMs) : undefined;
  let yieldedText = false;
  try {
    for (let attempt = 0; ; attempt++) {
      if (opts.signal?.aborted) throw abortReason(opts.signal);
      if (deadline.signal.aborted) throw abortReason(deadline.signal);
      opts.onRequest?.(body);
      const controller = new AbortController();
      const unlinkUser = forwardAbort(opts.signal, controller);
      const unlinkDeadline = forwardAbort(deadline.signal, controller);
      let failure: ModelError;
      try {
        const idleMs = streaming ? opts.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS : Infinity;
        const headerTimer = Number.isFinite(idleMs) ? setTimeout(() => controller.abort(
          new ModelError(`Anthropic stream idle timeout after ${idleMs}ms`, { retryable: true }),
        ), idleMs) : undefined;
        let response: Response;
        try {
          response = await withAbort(fetch(url, {
            method: "POST", headers, body: JSON.stringify(body), signal: controller.signal,
          }), controller.signal);
          if (!response.ok) {
            const text = await withAbort(response.text(), controller.signal);
            throw httpModelError(response.status, text, response.headers, "Anthropic API");
          }
        } finally {
          if (headerTimer !== undefined) clearTimeout(headerTimer);
        }
        if (!streaming) {
          const message = object(await withAbort(response.json(), controller.signal));
          if (!message || !isAnthropicContent(message.content)) {
            throw new ModelError("Anthropic returned an invalid message", { retryable: false });
          }
          return assistant(message.content, message.stop_reason, object(message.usage), opts.sanitize === true, new Map(), model);
        }
        if (!response.body) throw new ModelError("Anthropic stream has no body", { retryable: true });
        const gen = streamReply(response.body, controller, opts, model);
        try {
          for (;;) {
            const next = await gen.next();
            if (next.done) return next.value;
            yieldedText = true;
            yield next.value;
          }
        } finally {
          const iterator: AsyncIterator<string> = gen;
          await iterator.return?.();
        }
      } catch (err) {
        if (opts.signal?.aborted) throw abortReason(opts.signal);
        if (deadline.signal.aborted) throw abortReason(deadline.signal);
        failure = err instanceof ModelError ? err : new ModelError(
          `Anthropic request failed: ${streamFailureMessage(err)}`, { retryable: true },
        );
      } finally {
        unlinkUser();
        unlinkDeadline();
      }
      if (yieldedText || !failure.retryable || attempt >= maxRetries) throw failure;
      await abortableSleep(retryDelay(attempt, opts, failure), opts.signal, deadline.signal);
    }
  } finally {
    if (timeout !== undefined) clearTimeout(timeout);
  }
}

/** Create a native Claude Messages client for Baton model calls. */
export function createAnthropicClient(defaults: AnthropicCallOptions = {}) {
  const options = (opts: AnthropicCallOptions): AnthropicCallOptions => ({
    ...defaults, ...opts, signal: opts.signal ?? defaults.signal,
  });
  return {
    complete: async (messages: Message[], tools: ToolDef[] = [], opts: AnthropicCallOptions = {}): Promise<AssistantMessage> => {
      const result = await request(messages, tools, options(opts), false).next();
      if (!result.done) throw new Error("Unexpected text delta in an Anthropic complete request");
      return result.value;
    },
    stream: (messages: Message[], tools: ToolDef[] = [], opts: AnthropicCallOptions = {}): AsyncGenerator<string, AssistantMessage> =>
      request(messages, tools, options(opts), true),
  };
}
