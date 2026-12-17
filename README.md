# baton

*Pass the baton: brief down, report up.*

A minimal agent harness for TypeScript/Node. It runs the loop that turns an
LLM into an agent: send the conversation and tool definitions to the model,
execute the tool calls it requests, feed the results back, and repeat until it
produces a final answer. Ships with workspace-safe tools, streaming output,
context management, persistent sessions, and multi-agent orchestration with
operator approval gates. Baton runs on Bun with zero runtime dependencies.
It supports OpenAI-compatible endpoints and the native Claude Messages API.

## Quick start

```bash
bun install
cp .env.example .env   # then fill in your key / base URL / model
bun start -- "What files are in this directory? Use your tools."
```

```
  ⚙ list_dir({})
    ↳ README.md ⏎ package.json ⏎ src/ ⏎ test/ ⏎ …
There are 9 entries: …
(context: ~180 tokens)
```

`.env` (any OpenAI-compatible backend works — OpenAI, Ollama, vLLM, …):

```bash
OPENAI_API_KEY=sk-...                      # or ALIBABA_TOKEN_PLAN_API_KEY
OPENAI_BASE_URL=https://api.openai.com/v1  # e.g. http://localhost:11434/v1 for Ollama
AGENT_MODEL=gpt-4o-mini
```

Or just chat: `bun start` opens a streaming REPL (`exit` to quit, `reset` to
clear history).

## Claude through the Anthropic Messages API

Set `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` in `.env`, then run:

```bash
bun start -- --provider anthropic "What files are in this directory?"
```

The CLI also accepts `--no-stream`, `--multi`, `--max-tokens`, and
`--thinking adaptive` for supported models. A numeric `--thinking` value sets
a manual thinking budget on models that support it.

Use `createAnthropicClient` in your app to opt into prompt caching and thinking:

```ts
import { createAnthropicClient, turn, type Message } from "baton";

const claude = createAnthropicClient({
  thinking: { type: "adaptive" },
  cacheControl: { type: "ephemeral" },
});
const history: Message[] = [{ role: "user", content: "Summarize the work so far." }];

for await (const ev of turn(history, [], { call: claude.stream })) {
  if (ev.kind === "done") console.log(ev.text);
}
```

Pass `fromComplete(claude.complete)` as `call` for a non-streaming turn. The
client uses `model`, `apiKey`, and `baseURL` options or their environment
equivalents. Credential precedence is the `apiKey` option, then
`ANTHROPIC_API_KEY` (sent as `x-api-key`), then `ANTHROPIC_AUTH_TOKEN` (sent as
`Authorization: Bearer` when no key is available). Headers never appear in
`onRequest` bodies. It defaults to `https://api.anthropic.com/v1/messages` and
API version `2026-10-21`. `maxTokens` defaults to `64000` for streaming and
`16000` for complete; known lower legacy caps are respected by default (for
example Claude Opus 4.1 caps at 32000, older Claude 3.5 at 8192). Set
`maxTokens` explicitly for models or gateways with smaller caps, or when you
need a different budget. Use `apiVersion` or `ANTHROPIC_API_VERSION` to select
another version. `beta` takes optional beta header values. `retry`,
`timeoutMs`, `idleTimeoutMs`, `signal`, and `onRequest` work with the native
client. Claude text is kept as emitted unless you set `sanitize: true`.

Tool definitions may set `strict: true`; the native client sends it as the
top-level Anthropic tool `strict` flag, which validates argument shape without
forcing a call. When `strict` is unset, other clients keep their existing wire
shape (OpenAI-compatible tools serialize `strict` under `function` only when
set). `toolChoice: "required"` maps to Anthropic `tool_choice: {type: "any"}`
on models that support forcing. Claude Opus 5.5, Sonnet 5.5, Fable/Mythos 5.1
and 5.2 reject forced tool choice; Baton raises a clear non-retryable
`ModelError` before dispatch. Use `toolChoice: "auto"` and say in the prompt
when the tool applies.

Baton groups client tool results into Claude's `tool_result` blocks and
persists signed and redacted thinking blocks in sessions for replay. Exact
unchanged replies replay their original native blocks, including unknown block
types; edited text or tools rebuild the blocks while repairing invalid tool
inputs and normalized IDs. Server-side fallback markers are kept in order with
all text blocks; before the final marker, thinking, redacted thinking,
connector text, client tool calls, and unpaired server tool uses are discarded
on replay and abandoned client calls are filtered from the canonical reply.
Raw received blocks stay inspectable in `anthropicContent`. Refusal stop
reasons map to `stopReason: "content_filter"`; the loop never runs refused tool
calls and appends flagged tool results before continuing. Text deltas include
only visible answer text. `usage.input` includes cache reads, cache writes, and
uncached input, `usage.cached` counts cache reads, and optional
`usage.cacheWrite` reports `cache_creation_input_tokens` when present (absent
stays absent for complete and streamed cumulative usage).

Mid-conversation system messages are supported on Claude Fable/Mythos 5.x,
Opus 5.5/5/4.8, Sonnet 5.5, and Haiku 5.5 (not Sonnet 5 or older). Baton keeps
only leading system instructions in top-level `system` and emits later `role:
"system"` history entries in place. A content-bearing notice must follow a
user turn (including a complete `tool_result` batch) or an assistant ending in
a server tool result, and must precede an assistant or end the array; invalid
placement throws instead of reordering turns. For older models, put all
instructions before the first user turn in the leading system prompt.

For preserved-thinking prefix checks, keep requests append-only and opt into
binding controls explicitly:

```ts
const claude = createAnthropicClient({
  model: "claude-opus-5-5",
  thinking: { type: "adaptive", block_binding: { prefix_mismatch_behavior: "drop_block" } },
  beta: ["thinking-binding-controls-2026-08-01"],
});
for await (const ev of turn(history, tools, {
  call: claude.stream,
  prepareMessages: (messages) => messages.slice(),
})) {
  if (ev.kind === "done") console.log(ev.text);
}
```

`prepareMessages` disables built-in trimming so old tool results keep their
prefix; use `drop_block` only when you expect trimming, compaction, or tooling
changes (including the tool-free synthesis request at the tool budget).
[Claude Messages API](https://platform.claude.com/docs/en/api/http/messages) ·
[Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) ·
[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) ·
[Mid-conversation system messages](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages) ·
[Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback) ·
[Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use) ·
[Sonnet 5.5 changes](https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5)

## Use as a library

**Single agent — ~10 lines:**

```ts
// example.ts — run: bun example.ts
import { turn, makeTools, type Message } from "baton";

const history: Message[] = [
  { role: "system", content: "You are a helpful assistant with tools." },
  { role: "user", content: "List the files here and tell me how many there are." },
];

for await (const ev of turn(history, makeTools(process.cwd()))) {
  if (ev.kind === "call") console.log("⚙", ev.name, ev.args);
  if (ev.kind === "done") console.log(ev.text);
}
```

`turn()` runs the whole loop — model → tools → results → repeat — and yields
events you render however you like. (Shell is disabled unless you pass a
`confirmShell` hook; read/list work out of the box.)

**Resuming after a partial stream failure:**

```ts
import { ModelError, stream, turn, type Message, type ModelCall } from "baton";

const history: Message[] = [/* system + user */];
const call: ModelCall = (messages, tools, opts) => stream(messages, tools, opts);

for (let attempt = 0; attempt < 2; attempt++) {
  try {
    for await (const ev of turn(history, tools, { call })) {
      if (ev.kind === "delta") renderToken(ev.text);
      else if (ev.kind === "done") renderDone(ev.text);
    }
    break;
  } catch (err) {
    if (!(err instanceof ModelError && err.retryable)) throw err;
    renderReset(); // UI can discard partial output; history has no partial reply
    // Retry the same history; do not append another user message.
  }
}
```

When a retryable `ModelError` is thrown after partial text, the partial assistant
reply was never committed to `history`; the next `turn()` sends the exact same
wire messages. A failure after a completed tool batch also leaves that batch in
history, and the retry resends the same messages from the failed model request.

**Multi-agent — add a registry and a delegate tool:**

```ts
import { makeDelegateTool, newContext, turn, makeTools, type AgentSpec, type Message } from "baton";

const explorer: AgentSpec = {
  name: "explorer",
  description: "Reads the workspace; never writes.",
  systemPrompt: "You explore files read-only. Report findings with exact paths.",
  tools: makeTools(process.cwd()).filter((t) => t.readonly),
};
const registry = new Map([[explorer.name, explorer]]);

const history: Message[] = [
  { role: "system", content: "You orchestrate: delegate tasks, then synthesize the reports." },
  { role: "user", content: "What does this project do? Delegate the exploration." },
];

const delegate = makeDelegateTool(registry, newContext());
for await (const ev of turn(history, [delegate])) {
  if (ev.kind === "done") console.log(ev.text);
}
```

The child runs its own private loop; only its report comes back. Add more
specs to the registry for more specialists; set `canDelegate: true` on a spec
to let it delegate further (budgets and cycle checks are automatic).

**Routing policy.** A delegating spec can restrict its children with
`delegateTo: ["network", "explorer"]`. The generated `delegate_task` schema
lists only eligible, non-ancestor agents, and the same permission is enforced
at run time even if a model forges an argument. Omit `delegateTo` to keep the
registry-wide scope; an empty array permits no delegates (and omits the child's
delegate tool). Unknown names throw a clear validation error. Parallel-safety
analysis follows these configured edges, so an unreachable writer does not
serialize unrelated branches. The root orchestrator keeps the full registry
scope.

**Structured outcomes.** Delegation returns plain report strings by default.
Opt in with `runAgentResult(...)` or `runAgent(..., { structured: true })` to
get `{ status, report }`, where `status` is one of `completed`, `failed`,
`interrupted`, or `budget_exhausted`. `makeDelegateTool(registry, ctx, {
structuredResults: true })` does the same for `delegate_task.run()` (the loop
serializes the result as JSON in tool history; legacy callers still get the
plain string). Status comes from explicit runtime outcomes, never from reading
the report text.

**Delegation tracing.** Pass an observer when creating the context:

```ts
const ctx = newContext({}, undefined, undefined, {
  observer: (ev) => {
    // ev.phase: "start" | "end"; ev.invocationId; ev.parentInvocationId ("root" or parent ID)
    // ev.agent; ev.elapsedMs; ev.status ("running" on start, final status on end)
    // ev.usage: { input, output, cached } (aggregated for this invocation only)
    console.log(ev.invocationId, ev.agent, ev.phase, ev.status);
  },
});
```

Each invocation gets a unique ID (parallel siblings are distinguishable),
nested children point at their parent invocation ID, and `usage` aggregates
only the model calls made by that invocation itself. Lifecycle metadata never
includes brief or report text, and nothing is written or logged without an
observer. In the CLI, `--trace` prints concise start/end lines for
multi-agent delegation.

**Shared model-call budget.** `createModelBudget(limit)` returns a small
budget object; pass the *same* object to the root `turn(..., { modelBudget })`
and to `newContext(..., { modelBudget })` so root and every child loop share
it:

```ts
const budget = createModelBudget(12); // one fresh budget per top-level turn
const ctx = newContext({}, undefined, undefined, { modelBudget: budget });
for await (const ev of turn(history, [makeDelegateTool(registry, ctx)], {
  modelBudget: budget,
})) {
  if (ev.kind === "done" && ev.exhaustedBudget) console.log(ev.exhaustedBudget);
}
```

The count is per logical model round trip: each call to the model layer
consumes one unit, while internal provider retries inside that call are
outside the count. A unit is debited atomically immediately before dispatch,
so parallel branches cannot exceed the cap. Unlimited is the default when no
budget is supplied; each top-level turn should start with a fresh budget. In
the CLI, `--max-model-calls N` creates one shared budget per top-level turn.

## Library options (v0.3)

`CallOptions` (per call or bound with `createClient(defaults)`; per-call values win):

| Option | Default | Behavior |
| --- | --- | --- |
| `baseURL`, `apiKey`, `model`, `maxTokens`, `thinking`, `dataRetention`, `toolChoice`, `extraBody` | env / unset | Existing endpoint, thinking, routing, and escape-hatch fields. On Anthropic, `maxTokens` defaults to 64k streaming / 16k complete (legacy caps respected). API version `2026-10-21` rejects `temperature`, `top_p`, and `top_k`, including values sent through `extraBody`; remove them or pin `apiVersion: "2023-06-01"` where a model/gateway still needs them. |
| `signal` | none | Cancels a call or turn; user cancellation is never retried. |
| `sanitize` | `true` | Strips prose tool calls (` ```tool_call ``` `, `<tool_call>…`) and trims; `false` returns raw text exactly and preserves textual-only tool calls. |
| `retry` | `{ maxRetries: 1, baseDelayMs: 300 }` | Exponential backoff for HTTP 408/429/5xx, network failures, and temporary SSE errors. `Retry-After` (delta seconds or HTTP date) is honored and capped at 30 s; waits abort with `signal`. |
| `timeoutMs` | complete: `180000`; stream: none | For streaming this is a **total** timeout only when supplied; streams otherwise have no total limit. |
| `idleTimeoutMs` | `300000` | Streaming only: resets on every received chunk; a silent stream fails with a retryable `ModelError`. After `finish_reason`, a bounded terminal grace (up to 5 s, capped by this value if shorter) still collects usage and `[DONE]`. |
| `onRequest` | none | Receives a copy of the final request body before dispatch. Credentials stay in the headers. |

New model results carry optional `stopReason` (`"stop"`, `"length"`, `"tool_calls"`, `"content_filter"`, `"unknown"`), `rawStopReason` (the provider's original string), and `model` (the request model). None is sent back in `toWire`; sessions, `fromWire`, and `toWire`'s optional target model preserve provenance: generic `thinking`/`thinkingField` replay only when the assistant model and target model are both known and equal. Native Anthropic thinking stays in `anthropicContent` and never appears on OpenAI wire messages. Failures use `ModelError` with optional `status` and explicit `retryable`. SSE tool-call fragments assemble by `index`, then by `id` (unseen starts, seen resumes), else append to the latest call; missing ids get unique generated ones. Streams accept `finish_reason` or `[DONE]` individually, process a final line without a newline, and flush `TextDecoder`. An SSE error chunk always fails even after text (temporary overload/rate-limit errors remain retryable only before text is yielded, per v0.3.1). On `finish_reason`, streams open a bounded grace window for trailing usage/`[DONE]` and recover the completed reply on silence or transport failure after the terminal marker.

`TurnOptions` (plus legacy `turn(history, tools, maxSteps, call)`):

| Option | Default | Behavior |
| --- | --- | --- |
| `maxSteps` | `10` | Model round-trips; `Infinity` removes the step cap. |
| `maxToolCalls` | `25` | Tool-call cap per turn; `Infinity` removes the cap. When reached, one more tool-free model request synthesizes the final answer (`done.exhaustedBudget` is `tool_calls`); the shared `modelBudget` still applies. |
| `maxNudges` | `2` | Announcement follow-ups; `0` disables nudging. |
| `prepareMessages` | none | `(history: readonly Message[]) => Message[] \| Promise<Message[]>` runs before every model request, including final synthesis, and replaces built-in trimming; the hook's result is sent without mutating `history`. For append-only runs return a copy such as `history.slice()` so older tool results are not trimmed; tool-free synthesis still changes the `tools` prefix. |
| `validateArgs` | none | `(tool: ToolDef, args) => Record<string, unknown>` validates/normalizes parsed arguments; throwing produces a flagged error result and skips `run`. Normalized args are dispatched, summarized, and used for parallel vetoes. |
| `call`, `signal`, `modelBudget` | defaults | Existing injectable model, cancellation, and shared tree-wide call budget. |

Loop events are now: `delta`, `message` (every model reply before tools), `say`, `call` (`callId`, `name`, `args`), `result` (`callId`, `name`, `output`, `isError`, optional `details`), `usage`, `done`. Tools receive `run(args, ctx)` with optional `ToolContext` (`{ callId, signal }`), and may return a string, `ToolOutput` (`{ text, isError?, details? }`; `details` is event-only), or legacy `StructuredToolResult` (`{ status, report }`, still JSON in model history). Provider tool-call IDs are preserved and duplicates/missing IDs are uniquified per reply while keeping call/result history paired. On `stopReason: "length"`, all tool calls in that reply are refused with flagged results asking for a resend; the turn continues. On `stopReason: "content_filter"` (including Anthropic `refusal`), tool calls never run: each gets paired `call`/flagged `result` events and a flagged tool message with tool ID metadata and provider-safety-filter text, then the loop continues.

**Changed observables in v0.3:** streaming uses an idle timeout (300 s default, reset per chunk) and applies `timeoutMs` only as an optional caller-supplied total timeout (complete keeps its 180 s default); and parallel `result` events are now emitted as each tool finishes (finish order), while tool results in model history remain ordered by tool-call order.

## Handover 2 changes (v0.3.1)

- **Shared tool-argument replay** — one JSON-object test (`src/args.ts`) is used by both loop parsing and `toWire`. Valid object argument strings are replayed byte for byte (whitespace and key order included); malformed JSON, blank or empty text, arrays, primitives, and `null` replay as `{}`. All stored history arguments stay unchanged for inspection. Loop behavior is unchanged: blank input runs with `{}`, while malformed and non-object input is refused with an error result. Complete, stream, sessions, and compaction share `toWire`, so stored bad arguments no longer trigger provider 400s on continuation or later turns.
- **HTTP error extraction** — `complete` and `stream` both format failures as `Model API <status>: <message>`, using the shared SSE extractor for JSON `error.message` (nested or top-level `message`) or a string `error`. The whole body is parsed before the extracted message is shortened to 300 characters; plain-text and unrecognized bodies keep the raw-body fallback. `ModelError.status` and HTTP retryability/`Retry-After` behavior are unchanged.
- **Terminal stream recovery** — `finish_reason` marks the reply complete. Baton waits up to five seconds for usage and `[DONE]`, within the configured idle and total timeouts. If that wait expires or the connection fails, Baton returns the completed reply with any usage it received. Caller aborts and explicit SSE errors still throw. Silence before `finish_reason` still triggers a retryable idle timeout.
- **Temporary SSE errors** — SSE `error` chunks are retryable when they carry numeric HTTP-equivalent `code`/`status` 408/429/5xx, a clear overloaded/rate-limit symbolic `type`/`code` (`overloaded_error`, `rate_limit_exceeded`, ...), or a message identifying overload, rate limiting, too many requests, or temporary unavailability. Generic `server_error`/`api_error` alone is not enough; malformed or unreadable tool-argument errors stay nonretryable even with generic or numeric markers. The exact server message is preserved, and automatic retries remain limited to before any text delta is yielded.
- **Tool message metadata** — committed `role: "tool"` messages carry optional `toolName` and boolean `isError` for every outcome (successes, `ToolOutput` errors, throws, unknown tools, cut-off/truncated calls, budget refusals). Both fields are omitted from `toWire`, preserved through session save/load and `fromWire` for internally stored history, and optional in older sessions.
- **Resuming failed turns** — a retryable `ModelError` thrown after partial streamed text leaves no partial assistant message in `history`; retrying `turn()` on the same history without a new user message sends identical wire messages. The README example shows a UI discarding partial output before retrying; failures after a committed tool batch are also resumable on the same history.

## Handover 3 changes (v0.3.2)

- **Reasoning provenance** — assistant messages record their request `model` in OpenAI-compatible and native Anthropic complete/stream. `toWire(message, targetModel?)` replays generic thinking only when both model IDs are known and equal; legacy unknown-model messages omit it. `model` is persisted by sessions and `fromWire`, and omitted from all wire payloads. Native thinking remains in `anthropicContent`; the native adapter applies Anthropic's own replay rules.
- **Exact native replay and fallback** — unchanged native replies replay original blocks (including unknown types) when canonical text and tool calls match semantically; changed text/tools rebuild through the existing logic, preserving repaired inputs and normalized IDs, and never restoring stripped synthesis calls. Fallback markers keep their positions and all text blocks; before the final marker, discarded thinking/redacted/connector blocks, client tool calls, and unpaired server tool uses are removed on replay, and pre-fallback client calls are excluded from the canonical reply. Raw received blocks remain in `anthropicContent`.
- **System placement** — leading system messages stay in top-level `system`; later system messages stay in place as `role: "system"` messages. Content-bearing notices must follow a user/tool-result batch (or an assistant ending in a server tool result) and precede an assistant or end the array; Baton throws on invalid placement instead of reordering. Older models that do not support mid-conversation system messages need all instructions in the leading system prompt.
- **Refusals** — the shared loop treats `content_filter` alongside `length`: refused calls are never executed, paired flagged errors carry tool ID metadata and provider-safety-filter text, and the loop continues. Length wording and behavior are unchanged.
- **Anthropic token defaults** — `maxTokens` defaults to `64000` streaming and `16000` complete, capped for known legacy models such as Claude Opus 4.1 (`32000`) and Claude 3.5 (`8192`). Explicit `maxTokens` always wins; set it for models/gateways with smaller limits.
- **Forced choice and strict tools** — `required` still maps to `any` on supported models; known rejecting models (Opus 5.5, Sonnet 5.5, Fable/Mythos 5.1/5.2) fail early with guidance to use `auto` plus a prompt. `ToolDef.strict` serializes as Anthropic's top-level tool `strict` flag and leaves unset wire shapes unchanged.
- **Thinking binding controls** — adaptive thinking accepts optional `block_binding: {prefix_mismatch_behavior: "drop_block" | "error"}`, passed through untouched; pair it with beta `thinking-binding-controls-2026-08-01`. Prefix checks compare system, tools, and earlier messages, so Baton's trimming, compaction, tooling changes, and tool-free synthesis can invalidate thinking: keep `prepareMessages: (history) => history.slice()` for append-only runs and opt into `drop_block` explicitly when mutations are expected. Append-only history does not make a tool-budget synthesis transition append-only because `tools` becomes empty.
- **Anthropic credentials** — `apiKey` option, then `ANTHROPIC_API_KEY` (`x-api-key`), then `ANTHROPIC_AUTH_TOKEN` (`Authorization: Bearer`). Credentials stay in headers and never in bodies or `onRequest`.
- **Usage** — optional `Usage.cacheWrite` mirrors `cache_creation_input_tokens` when present; absent stays absent. `usage.input` continues to include cache writes and reads, and `usage.cached` counts reads.
- **SDK provenance and protocol limits** — no native SDK adapter or runtime dependency was added, and no silent provider switch occurs; generic same-model replay and native fallback rules stay separate. See [prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks) and the [2026-10-21 migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21) for sampling-parameter and thinking-binding details.

## CLI reference

```bash
bun start                              # interactive REPL (streaming)
bun start -- "your prompt"             # one-shot
bun start -- --multi                   # orchestrator mode: delegate to specialist agents
bun start -- --multi --yes "prompt"    # one-shot multi-agent, shell auto-approved
bun start -- --multi --trace "prompt"  # concise delegation lifecycle trace
bun start -- --max-model-calls 12 "..." # shared per-turn model-call cap (root + children)
bun start -- --thinking qwen "prompt"  # send reasoning fields: qwen | openai:effort | openrouter:effort
bun start -- --max-tokens 4096 "..."   # cap output tokens per call
bun start -- --no-stream "prompt"      # non-streaming mode
bun start -- --yes "prompt"            # auto-approve shell commands
bun start -- --session work "prompt"   # persistent session (.sessions/work.json)
bun test                               # offline tests, no API key needed
bun run typecheck
```

REPL commands: `exit`, `reset` (clear history). Sessions auto-save after every
turn and restore on startup; `--session` names are restricted to `[a-zA-Z0-9_-]`.

## Safety

- Shell commands require approval in the REPL (`y` once / `a` always / `n` deny);
  non-interactive runs deny unless `--yes`. As a library, shell is disabled
  without a `confirmShell` hook.
- File tools are confined to the workspace and symlink-safe.
- `http_get` is not workspace-bound: it can reach `localhost`, private IPs, and
  link-local metadata endpoints. Only expose it to agents you trust with
  network egress; there is no built-in SSRF deny-list.
- Subagents only get their spec's tools; delegation is bounded by depth, spawn,
  and concurrency budgets.

## Deeper docs

Architecture, context management, multi-agent internals, and design rationale:
[docs/DESIGN.md](docs/DESIGN.md).
