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

const MAX_RETRY_DELAY_MS = 30_000;
export const DEFAULT_IDLE_TIMEOUT_MS = 300_000;
const retryAfterStore = new WeakMap<ModelError, number>();

function isRetryableStatus(status: number): boolean {
  return status === 408 || status === 429 || (status >= 500 && status <= 599);
}

export function retrySettings(opts: { retry?: { maxRetries?: number; baseDelayMs?: number } }): { maxRetries: number; baseDelayMs: number } {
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

export function retryDelay(attempt: number, opts: { retry?: { maxRetries?: number; baseDelayMs?: number } }, err: unknown): number {
  if (err instanceof ModelError) {
    const headerMs = retryAfterStore.get(err);
    if (headerMs !== undefined) return headerMs;
  }
  const { baseDelayMs } = retrySettings(opts);
  return Math.min(baseDelayMs * 2 ** attempt, MAX_RETRY_DELAY_MS);
}

export function abortReason(signal: AbortSignal): Error {
  const reason = (signal as { reason?: unknown }).reason;
  if (reason && typeof reason === "object" && typeof (reason as { name?: unknown }).name === "string") {
    return reason as Error;
  }
  return new DOMException("This operation was aborted", "AbortError");
}

function reasonFromSignal(signal: AbortSignal): Error {
  return signal.reason instanceof Error ? signal.reason : abortReason(signal);
}

export function withAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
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

export function abortableSleep(ms: number, signal: AbortSignal | undefined, extraSignal?: AbortSignal): Promise<void> {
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

export function forwardAbort(source: AbortSignal | undefined, controller: AbortController, reason?: () => unknown): () => void {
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

export function streamFailureMessage(err: unknown): string {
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

export function sseErrorMessage(error: unknown): string {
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

export function httpModelError(status: number, body: string, headers: Headers, api = "Model API"): ModelError {
  const err = new ModelError(`${api} ${status}: ${httpErrorMessage(body)}`, {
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

export function sseErrorRetryable(error: unknown): boolean {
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
