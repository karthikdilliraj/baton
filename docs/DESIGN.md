# baton — design & internals

Developer documentation. For usage, see the [README](../README.md).

## Architecture

```
main.ts   entry: REPL + one-shot mode, renders events
  │
  ▼
loop.ts   turn(): async generator — the agent loop
  │         model reply → tool calls → execute → results back → repeat
  │         yields events: delta | message | say | call | result | usage | done
  ▼
llm.ts    complete(): messages → next assistant message
  │         clean internal types, OpenAI wire format hidden inside
├─ anthropic.ts       native Claude Messages adapter for the same loop
├─ model-transport.ts  shared retries, error extraction, and cancellation
  ▼
args.ts   shared tool-argument JSON-object test (loop parsing + wire replay)
tools.ts  makeTools(workdir): read_file, write_file, list_dir, shell
            paths confined to the workspace; shell has a 30s timeout

context.ts  estimate / trim / compact — keeps history within a token budget
session.ts  save/load conversations as validated JSON (.sessions/<name>.json)
agent.ts    multi-agent: runAgent factory, recursive delegate_task, shared budgets
agents.ts   example registry: network / explorer / action / research-lead
```

### Anthropic Messages adapter

The adapter lifts system instructions into the request's `system` field,
maps tool schemas to `input_schema`, and groups consecutive results into a
user message with `tool_result` blocks. The loop's `isError` flag maps to
`is_error`. Malformed tool arguments are retained in history for inspection
and replay as an empty input object.

Streaming assembles content blocks by index and accumulates text, tool JSON,
thinking, and signature fragments independently. It saves native blocks in
`AssistantMessage.anthropicContent`. Anthropic replay preserves both signed
thinking and redacted thinking blocks in their original order and uses the
loop's tool IDs to keep results paired. OpenAI wire messages omit that field.
An interrupted Anthropic stream without `message_stop` produces a retryable
error. The transport retries only before emitting visible text.

`cacheControl` sets the API's automatic cache breakpoint. Cache counters
from `message_start` and cumulative `message_delta` usage are merged into the
final usage event. The adapter supports client-defined tools via `ToolDef`.
[Anthropic streaming protocol](https://platform.claude.com/docs/en/build-with-claude/streaming) ·
[Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

Design choices:
- **Messages are a discriminated union** (`llm.ts`), not loose objects — the
  compiler checks each role's shape.
- **The loop is an async generator** (`loop.ts`) — it yields events instead of
  taking callbacks, so the UI is just a `for await` consumer.
- **Errors are results** — a failing tool returns an error string to the model
  instead of crashing, so the model can recover.
- **Step limit** — `turn()` stops after 10 model round-trips per user turn.
- **Failed turns roll back** — history is restored to its pre-turn state on error.
- **Streaming** — `llm.stream()` parses SSE, yields text deltas live, and
  reassembles tool-call fragments (by `index`, then by `id`, else appended to
  the latest call). The loop takes any `ModelCall` (generator yielding chunks,
  returning the final message), so streaming and non-streaming share one code
  path.
- **Testable** — the model call is injectable; `test/` runs the whole harness
  offline against a scripted model.
- **Parallel tool batches** — batches run in parallel by default and only
  become sequential when a tool declares `sequential: true` (side-effecting
  tools that require ordering must set it), vetoes via `canParallel(args) ===
  false`, or a call is unknown/malformed/validation-failed. Results in model
  history always stay in tool-call order with matching `tool_call_id`s, while
  `result` events are yielded as each call finishes. Argument-level
  dependencies never appear in one batch — the model resolves those across
  loop steps, seeing each result before forming the next call.

## Context management

Context is the `history` array, re-sent in full on every call. Three layers
keep it within budget (`context.ts`), cheapest first:

1. **Trim** — inside the loop, tool results from *earlier* turns are clipped to
   400 chars (the current turn's results stay intact). Free and synchronous.
2. **Compact** — between turns, if history passes 60% of the budget, older
   turns (all but the last 2) are replaced by one model-written summary.
   Summaries are marked `summary: true` and are never dropped.
3. **Sliding window** — if still over budget, the oldest whole turns are
   dropped. Cuts only at turn boundaries so assistant tool-call/result pairs
   are never broken.

Token counts are estimated (~4 chars/token, no deps). Budget defaults to
64k tokens; override with `AGENT_CONTEXT_TOKENS` in `.env` or the environment.
The REPL prints the estimated context size after each turn.

## Multi-agent orchestration

An agent is just (system prompt + tools + model) run through the same `turn()`
loop. `delegate_task` is a tool whose `run()` starts a child loop; the child's
final answer becomes the tool result. **Brief down, report up** — parent and
child share no history, and siblings never talk directly.

- **Registry-driven** (`agents.ts`): any number of specialists, defined as
  configuration. The delegate tool's schema is generated from the registry.
- **Recursive**: agents with `canDelegate: true` get their own delegate tool
  (e.g. research-lead → network/explorer). Bounded by a shared orchestration
  context: depth limit (3), tree-wide spawn budget (10), tree-wide concurrency
  (3), and lineage-based cycle refusal. An agent holds a concurrency slot while
  running a model or its own tools. Delegates acquire slots independently,
  so a parent can wait for a child even with a single slot; the recursive
  `maxConcurrent: 1` deadlock fix remains covered by multi-agent tests.
- **Routing policy**: `AgentSpec.delegateTo` is an optional allowlist for a
  delegating agent (omitted = full registry, empty = no delegates). Unknown
  names fail validation. The generated schema lists only eligible non-ancestor
  targets; forged calls are rejected at run time while depth/cycle errors stay
  meaningful. When no targets are eligible the child gets no delegate tool.
  The root keeps its registry-wide scope.
- **Isolation by construction**: a child can only use its spec's tools —
  network can't write files, action can't fetch. Shell still hits the
  confirmation gate.
- **Subtree-aware parallelism**: a delegate batch runs concurrently only if
  every agent *reachable* from each named child through configured delegate
  edges is read-only — an unreachable writer does not serialize unrelated
  branches, and a cycle never hides a reachable sequential tool.
- **Structured outcomes**: opt-in `{ status, report }` results use the stable
  statuses `completed`, `failed`, `interrupted`, `budget_exhausted` derived
  from explicit runtime outcomes (never report prose). Legacy string results
  and `runAgent`/`turn` callers remain the default; `delegate_task` is still an
  ordinary tool (structured payloads are JSON-serialized in tool history).
- **Delegation tracing**: opt-in lifecycle observer events carry a unique
  invocation ID, parent invocation ID or `"root"`, agent, elapsed time, status,
  and per-invocation aggregated usage (excludes descendants). Parallel siblings
  have distinct IDs; brief/report text is never part of lifecycle metadata.
  CLI `--trace` renders concise start/end lines only when requested.
- **Shared model-call budget**: optional `createModelBudget(limit)` object
  shared by root `turn()` and child loops via the orchestration context
  (`newContext(..., { modelBudget })`). Counts logical model round trips
  (provider retries inside one call are outside the count), debits atomically
  immediately before dispatch so parallel branches cannot exceed the cap, and
  defaults to unlimited. Each top-level turn starts fresh; CLI
  `--max-model-calls N` shares one budget across root and children. Exhaustion
  sets `exhaustedBudget` on the `done` event and returns `budget_exhausted`
  from a structured delegate. The loop stops before a model call and preserves
  all tool-call/result pairs.
- Child events render indented by depth: `[research-lead] ⚙ …`

## Safety model

- **Shell confirmation** — every shell command asks first in the REPL:
  `[y]` once, `[a]` always for this session, `[n]` deny. Denied commands are
  reported to the model as results (it's told not to retry). Non-interactive
  runs deny shell by default; `--yes` is the explicit opt-out. As a library,
  `makeTools(workdir)` with no `confirmShell` hook disables shell entirely.
- **Workspace confinement** — file tools check both the string path *and* the
  real path (symlinks can't smuggle reads/writes outside the workspace; new
  nested paths are validated via their deepest existing ancestor).
## v0.2 model & loop behavior (per-model formats and operational hardening)

- **Per-call/per-chat endpoint config** — `complete/stream/messages` take a
  `CallOptions` ({baseURL, apiKey, model, maxTokens, thinking, signal, …});
  `createClient(defaults)` binds per-chat defaults. Env vars are the fallback.
- **Thinking, per provider format** — `thinking: {format:"openai"}` sends
  `reasoning_effort`; `qwen` sends `enable_thinking`/`thinking_budget`;
  `openrouter` sends `reasoning: {effort|enabled}` and `dataRetention:"deny"`
  routes via `provider.data_collection`. The model's thinking is captured and
  REPLAYED in the field it arrived in (`reasoning_content`/`reasoning`) —
  without this, thinking-enabled Qwen drifts off-task across turns.
- **Empty replies** are dropped from outgoing history (Ollama 400s on
  `content:null` without tool calls); internal fields never leak to the wire.
- **Usage** (input/output/cached tokens) is parsed per call and surfaced as
  `{kind:"usage"}` events.
- **Cancellation** — caller `AbortSignal` threads through fetch and the loop.
- **Retry** once by default for network failures, HTTP 408/429/5xx, and
  temporary SSE failures before the first text delta. Caller aborts stop retries.
- **Tool-call budget** — `maxToolCalls` per turn (default 25); calls past the
  budget are refused WITH a result (history stays protocol-valid). In v0.3 the
  turn then gets one tool-free synthesis request (see below).
- **Earlier results** are replaced by each tool's one-line summary
  (`tool.summarize`, default first line) instead of a blunt character clip.
- **Parallel by default** — a batch runs concurrently unless a tool declares
  `sequential:true` (order-dependent side effects) or vetoes via
  `canParallel(args)`. Delegate safety walks the reachable subtree along
  configured `delegateTo` edges (cycle-safe).
- **Answer hygiene** — textual tool calls (` ```tool_call ``` `,
  `<tool_call>…`) are stripped; an answer that is nothing else is an error.
- **Follow-up nudges** — an answer that merely announces a step
  ("I will now read…") is pushed once (max 2/turn) to act.
- **Restart from caller history** — `fromWire(stored)` rebuilds/validates a
  chat from the caller's persisted messages; `toWire` exports back.
- **Minimal requests** — `tool_choice` and `max_tokens` are sent only when
  configured; `stream_options.include_usage` on for streaming.

## Safety notes

- `http_get` is deliberately not workspace-bound: it can fetch `http(s)` URLs
  including `localhost`, private IP ranges, and link-local/metadata endpoints.
  There is no built-in SSRF deny-list; expose it only to agents trusted with
  network egress.

## v0.3 model-layer & loop handover

### Model layer (`llm.ts`)

- **Finish reasons** — `AssistantMessage` gains optional `stopReason`
  (`stop | length | tool_calls | content_filter | unknown`) and
  `rawStopReason` (provider string preserved verbatim). Unfamiliar values map
  to `unknown`. Both `complete` and `stream` populate them from
  `finish_reason`; `toWire` never emits them; `fromWire` and session load/save
  preserve them (sessions reject invalid `stopReason` types).
- **Typed errors** — `ModelError extends Error` has optional `status` and
  required `retryable`. Used for HTTP failures (`status`, retryable for
  408/429/5xx), SSE `error` chunks (message copied verbatim, non-retryable),
  streams ending without `finish_reason` or `[DONE]` (retryable), network
  failures/timeouts (retryable), and idle/total stream timeouts. SSE errors
  after yielded text still throw rather than returning partial success.
- **Completion markers** — a stream completes when it has seen either a
  non-empty `finish_reason` or `[DONE]`; missing both at EOF is an early-end
  error. `[DONE]` can end reading before connection EOF.
- **SSE parsing** — tool-call fragments use OpenAI `index` when present
  (ordered by index). Without index: a provider `id` starts an unseen call or
  resumes a seen one; a fragment with neither appends to the latest call.
  Missing ids get unique `call_N` ids that avoid provider ids. The final
  `TextDecoder` flush and a trailing `data:` line without a newline are
  processed.
- **Sanitize option** — `CallOptions.sanitize` defaults to `true`. `false`
  returns raw content exactly (no trim/strip) and allows textual-only prose
  tool calls to pass through unthrown. Bound client defaults merge under
  per-call overrides.
- **Retry policy** — `retry: { maxRetries?: number; baseDelayMs?: number }`
  defaults to one retry and 300 ms base. Delay is `base * 2^attempt`, capped at
  30 s; HTTP 408/429/5xx and network failures are eligible. `Retry-After`
  accepts delta seconds or an HTTP date, overrides computed backoff, and is
  clamped to [0, 30 s]. Waits use abortable timers and listeners are removed.
  User cancellation is never retried.
- **Stream retries** — eligible stream failures retry only before any text
  delta has been yielded. After text is shown, the retryable `ModelError` is
  thrown instead of replaying output. Per-attempt idle timers, deadline
  timers, abort listeners, and `ReadableStream` readers are cancelled/released
  on success, failure, retry, and early consumer return; total streaming
  timeout also interrupts backoff waits.
- **Streaming timeouts** — `idleTimeoutMs` defaults to 300 s and is re-armed
  for each chunk read (it does not count time the consumer spends rendering a
  yielded delta). `timeoutMs` is a caller-supplied total stream deadline only
  when set; without it streams have no total limit. `complete` keeps its 180 s
  default request timeout per attempt.
- **Request hook** — `CallOptions.onRequest(body)` receives the final wire
  body (including stream flags, thinking/routing fields, and `extraBody`) just
  before dispatch; credentials live only in headers and never appear in body.

### Agent loop (`loop.ts` & `agent.ts`)

- **Events** — every model reply yields `{kind:"message", message}` after it
  is assembled (and after ID normalization) and before any tool call/result.
  `call` and `result` carry `callId`; `result` always carries boolean
  `isError` and only carries `details` when a tool supplied them. Results are
  yielded as each call finishes in sequential and parallel modes, while tool
  messages are appended to history only after the batch in call order.
  Parallel task promises are settled with rejection handlers so overlapping
  failures never become unhandled rejections.
- **Tool call IDs** — the first occurrence of a provider ID in a reply is
  preserved; repeated IDs get suffixed, and missing/empty IDs get generated
  `call_N` values, all checked against every provider ID in that reply to
  avoid collisions. The assistant message in history is updated before push,
  so each `toolCallId` result matches its call, including same-name parallel
  calls.
- **Tool context & outputs** — `ToolContext = { callId, signal? }` is passed as
  the optional second `run(args, ctx)` argument (direct one-arg callers still
  work). `ToolOutput = { text, isError?, details? }` sends `text` to the model
  and surfaces `details` only on the result event. `StructuredToolResult`
  (`{status, report}`) remains a separate opt-in type and still serializes to
  JSON in tool history (non-`completed` statuses flag `isError`). Throws,
  invalid JSON, non-object JSON shapes, unknown tools, validation failures,
  budget/truncation refusals all set `isError: true`.
- **Stop-reason length** — when `reply.stopReason === "length"` and the reply
  contains tool calls, none run: call events are announced, each gets a
  flagged result asking the model to resend the complete call, history gets
  one tool message per id, and the loop continues to the next model step.
- **Message preparation hook** — `TurnOptions.prepareMessages` runs before
  every model request (regular and synthesis) and supplies the exact messages
  sent; when present, built-in `trimToolResults` mutation is skipped. Without
  the hook, default trimming stays in place.
- **Argument validation** — `TurnOptions.validateArgs(toolDef, parsedArgs)`
  runs after JSON/object parsing and before parallel-safety analysis. Its
  returned object is used for call events, dispatch, summarization, and
  `canParallel` vetoes. Throwing yields a flagged result and never invokes
  `run`; invalid calls serialize the batch.
- **Synthesis on tool budget** — once `maxToolCalls` is reached, the loop
  appends all batch results, checks abort/model budget, then makes one extra
  model request with `tools = []`. The shared `modelBudget` is consumed for
  this call; if unavailable the loop ends with `model_calls` exhaustion and no
  dispatch. Any tool calls in the synthesis reply are discarded (never run,
  never left dangling in history); the synthesized assistant message and
  usage are appended/emitted, `done.text` uses its content (or the legacy
  budget-stop text when empty), and `exhaustedBudget` is
  `{kind:"tool_calls", limit}`.
- **Unlimited/zero knobs** — `maxSteps: Infinity` and `maxToolCalls: Infinity`
  remove those caps; `maxNudges: 0` disables announcement nudges.
- **Signal propagation** — the loop passes its signal in every `ToolContext`;
  delegated worker wrappers forward the same context/signal to the underlying
  tool and delegate tools propagate their caller signal into child
  orchestration contexts when the context itself has none.
- **Legacy compatibility** — one-argument tools, legacy `StructuredToolResult`
  objects, positional `turn(history, tools, maxSteps, call)`, and
  `runAgent`/`delegate_task` string results keep their previous shapes;
  orchestration routing, tracing, shared budgets, structured outcomes, and
  the recursive single-slot deadlock fix remain intact.

### Changed observables (explicit)

1. **Streaming timeout meaning** — streaming now has a 300 s idle timeout by
   default reset on every chunk; `timeoutMs` no longer acts as a per-attempt
   request timeout for streams and is only an optional total stream deadline.
   `complete` keeps its 180 s default.
2. **Parallel result event order** — parallel `result` events now arrive in
   finish order instead of call order; model history tool messages remain in
   call order.

## v0.3.1 handover 2

### Shared parsing and wire replay

- **One argument classifier** — `args.ts` exports `inspectToolArgs(raw)`,
  returning `object` (parsed value), `blank`, `malformed` (with JSON error), or
  `non_object`. `loop.ts` derives its existing behavior from it: blank runs with
  `{}`, malformed returns `Error: invalid JSON arguments: ...`, and arrays,
  primitives, and `null` return `Error: invalid tool arguments: expected a JSON
  object`. `llm.ts` `toWire` uses the same classifier: valid JSON-object
  argument strings are replayed byte for byte (whitespace, escapes, and key
  order preserved); every other shape replays as `"{}"`. Stored `ToolCall.args`
  are never mutated, so history remains inspectable and session files keep the
  original text.
- **Shared path** — `buildBody` maps every message through `toWire`, so
  `complete`, `stream`, session reloads, and compaction requests all get fixed
  wire arguments through the same function. Tests cover table cases, byte-exact
  valid arguments, and a fake server that rejects invalid wire arguments with
  400 while accepting a broken call's continuation and later turns.

### HTTP error extraction

- **Shared extractor** — `sseErrorMessage` and the HTTP error path both use
  `errorMessageValue`, which recognizes a string error, an object `message`
  (nested or top-level), and recursively nested `error` values. Both `complete`
  and `stream` format failures as `Model API <status>: <message>`, parse the
  whole body first, and only then shorten the extracted message to 300
  characters. Plain text and unrecognized JSON fall back to raw body text.
  `httpModelError` centralizes status, retryability, and `Retry-After` storage.

### Terminal stream recovery

- **Bounded grace after finish_reason** — the first non-empty `finish_reason`
  marks the reply complete and arms one `graceTimer` of
  `min(5 s, idleTimeoutMs)` (or 5 s when idle is infinite). It is never re-armed
  by later chunks, so repeated keepalives cannot extend it. A trailing usage
  chunk and `[DONE]` are still consumed within the window; when the window
  expires or the reader fails at the transport layer, the stream recovers the
  assembled message and any usage already parsed and cancels/releases the
  reader. A shorter total `timeoutMs` bounds the grace period and returns the
  completed reply when it expires after `finish_reason`.
- **Preserved failures** — caller aborts abort the controller and throw the
  abort reason even during grace. Explicit SSE `error` chunks still fail,
  including after `finish_reason`. Silence before `finish_reason` still
  triggers the retryable idle timeout.
  Idle/grace timers and abort listeners are cleared in `finally`.

### Temporary SSE errors

- **Retryability rules** — `sseErrorRetryable` inspects the original error
  payload: numeric (or numeric-string) `code`/`status` 408/429/5xx; symbolic
  `type`/`code` containing overload or rate-limit markers (including
  `overloaded_error` and `rate_limit_exceeded`, plus too-many-requests and
  temporary-unavailability forms); or message text naming overload, rate
  limiting, too many requests, or temporary unavailability. Generic
  `server_error`/`api_error` alone is insufficient. `mentionsMalformedToolArgs`
  runs first so malformed/invalid/unreadable/parse-failed tool-argument errors
  stay nonretryable even with numeric or generic markers. The server message is
  copied verbatim. Retries still require `!anyTextYielded`, so temporary errors
  before text retry and errors after text throw with no additional request.

### Tool message metadata

- **`toolName` and `isError`** — the tool message variant gains optional
  `toolName?: string` and `isError?: boolean`. The loop sets both on every
  committed tool result: normal execution (success and `ToolOutput`/throw
  outcomes), unknown tools, malformed/validation failures, truncated
  `stopReason: "length"` refusals, and budget refusals. `toWire` emits only
  `role`, `tool_call_id`, and `content`; `fromWire` preserves the fields when
  present on internally stored messages, and session validation accepts them
  optionally so old session files load unchanged.

### Resumable failed turns

- **Same-history retry** — a model failure thrown before `history.push(reply)`
  (including a retryable stream error after partial text deltas) leaves no
  partial assistant message in `history`. Calling `turn()` again with the same
  history and no new user message sends the same wire messages; the UI can
  clear partial output before retrying. Failures after a committed tool batch
  leave the assistant tool-call message and tool results in place and resend
  the identical failed request history on retry. The README shows the pattern.

## v0.3.2 handover 3

### Reasoning provenance and replay boundaries

- **Assistant `model`** — OpenAI-compatible `complete`/`stream` and native
  Anthropic complete/stream store the request model on each assistant reply.
  Session validation, `saveSession`/`loadSession`, and `fromWire` preserve it;
  `toWire` never emits it (or any native `anthropicContent`) on OpenAI wire
  payloads. `toWire(message, targetModel?)` replays generic
  `thinking`/`thinkingField` only when both model IDs are non-empty and equal;
  legacy messages without `model` omit reasoning. Each OpenAI-compatible
  request passes its target through an explicit map callback.
- **Native thinking is separate** — Anthropic thinking stays in
  `anthropicContent` and follows Anthropic's own model/prefix rules; native
  replay does not gate on Baton's generic provenance check. Generic thinking
  is never reconstructed into Anthropic thinking blocks, and native blocks are
  never sent to OpenAI-compatible endpoints.
- **Exact replay** — `replayAssistant` filters fallback boundaries, then checks
  canonical `content` and `toolCalls` against native projections: text must
  match and every `tool_use` must match ID, name, and semantic object input
  (parsed JSON equality, so formatting/key order alone is not an edit). On a
  match the original blocks and order are replayed, preserving unknown native
  block types and opaque signatures. Mismatches (edited text, changed tools,
  normalized duplicate IDs, malformed inputs, deleted synthesis calls) use the
  existing rebuild path: signed/redacted blocks remain, fallback markers stay in
  order, text is updated, and tool inputs/IDs come from canonical calls so
  repaired inputs (`{}`) and normalized IDs remain protocol-valid. Stripped
  synthesis tool calls are never restored because native `tool_use` count
  mismatches canonical calls.
- **Server-side fallback** — one native fallback response can contain multiple
  `fallback` markers. Replay keeps every `fallback` marker in its original
  position and keeps all `text` blocks on both sides. Before the final marker it
  discards `thinking`, `redacted_thinking`, `connector_text`, client
  `tool_use`, and `server_tool_use` without a matching result (`tool_use_id`);
  paired server tool uses and results are kept, and every block after the final
  marker is kept. `assistant()` also builds canonical `toolCalls` only from
  `tool_use` blocks after the final marker so abandoned pre-fallback calls never
  execute. Raw received blocks remain untouched in `anthropicContent` for
  inspection; this is filtering at replay, not a separate fallback engine.
- **Tests** cover same/different/legacy unknown models, whole OpenAI
  complete/stream requests, session/fromWire persistence, exact unknown-block
  replay, edited rebuild, synthesis stripping, and fallback with stale/live
  client calls and opaque thinking on both sides.

### Mid-conversation system messages

- Leading system messages (initial contiguous `role: "system"` entries) map to
  Anthropic top-level `system`. Any later system entry is emitted in-place as a
  `role: "system"` message after the surrounding turns rather than being moved
  into top-level `system` or reordered.
- Content-bearing notices are validated against the protocol placement rule:
  they must follow a `user` turn (including a complete `tool_result` batch) or
  an assistant turn ending in a server tool result, and must precede an
  assistant turn or end the message array. Consecutive system messages are
  validated as one group. Misplaced notices throw a non-retryable `ModelError`
  before dispatch instead of silently rewriting earlier turns.
- Supported models: Claude Fable/Mythos 5.2/5.1/5, Opus 5.5/5/4.8, Sonnet 5.5,
  and Haiku 5.5; not Claude Sonnet 5 or older. Older models must receive all
  instructions in the leading top-level system prompt. See
  https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages

### Refusal handling and Anthropic defaults

- The shared loop handles `stopReason: "content_filter"` alongside `"length"`.
  For refusals, every tool call in the reply is announced with paired `call`
  and flagged `result` events; none executes. History receives flagged tool
  messages with `toolCallId`, `toolName`, `isError: true`, and
  provider-safety-filter text naming the tool, then the loop continues. Length
  refusal wording and behavior are unchanged. Anthropic `refusal` maps to
  `content_filter` via the existing stop-reason table.
- Anthropic `max_tokens` defaults are 64,000 for streaming and 16,000 for
  complete. Known legacy output caps are respected by clamping the default:
  Opus 4.1 and Opus 4 snapshots/aliases 32,000; Claude 3.5 Sonnet/Haiku 8,192;
  Claude 3 Opus/Sonnet/Haiku and Claude 2/instant 4,096. Explicit `maxTokens`
  bypasses the clamp; callers must size it for custom models/gateways with
  smaller caps.
- Forced tool choice keeps `required -> {type:"any"}` on supported models.
  Models known to reject forcing (Opus 5.5, Sonnet 5.5, Fable/Mythos 5.1/5.2)
  fail early with a non-retryable guidance error before fetch; use
  `toolChoice: "auto"` with prompt wording.
- `ToolDef.strict?: boolean` serializes as Anthropic's top-level tool `strict`
  flag when defined (`true` or `false`), validating argument shape rather than
  forcing a call. When unset no `strict` key is emitted; OpenAI-compatible
  function serialization stays unchanged when unset and forwards `strict`
  under `function` only when explicitly set. See
  https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5

### Thinking binding, auth, usage

- `AnthropicThinking` adaptive accepts
  `block_binding?: { prefix_mismatch_behavior: "drop_block" | "error" }` and
  passes it through untouched. Pair it with beta
  `thinking-binding-controls-2026-08-01`; Baton never injects `drop_block`.
  Prefix checks cover `system`, `tools`, and earlier messages. Baton's default
  trimming (`trimToolResults`), compaction (`compactHistory`), tool-list
  changes, and final tool-free synthesis can all invalidate the prefix:
  append-only callers should use `prepareMessages: (history) => history.slice()`
  (which disables built-in trimming) with stable system/tools, and opt into
  `drop_block` explicitly when mutations are expected. Append-only history is
  distinct from a tool-budget transition: synthesis sends `tools = []`, changing
  the tools prefix. See
  https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
- Anthropic credentials: explicit `apiKey`, then `ANTHROPIC_API_KEY`
  (`x-api-key`), then `ANTHROPIC_AUTH_TOKEN` (`Authorization: Bearer`).
  Credentials live only in headers and never enter the body or `onRequest`.
- `Usage.cacheWrite?: number` mirrors `cache_creation_input_tokens` when the
  numeric field is present (absent stays absent). `usage.input` still totals
  uncached + cache creation + cache reads; `usage.cached` counts reads.
  Streamed cumulative `message_delta` usage overwrites prior counts as before.
- API version `2026-10-21` rejects `temperature`, `top_p`, and `top_k` (even
  default values), including values placed in `extraBody`; omit them or pin
  `apiVersion: "2023-06-01"` for models/gateways that still need them. See
  https://platform.claude.com/docs/en/api/migration-2026-10-21
- No runtime dependencies, native SDK adapter, or silent provider switch were
  added. Tests include a multi-turn fake Anthropic server with parallel client
  tools, signed thinking, fallback filtering, a correctly placed
  mid-conversation notice, stop-status/grouping checks, abandoned-call checks,
  session/fromWire persistence, and a separate edited-reply rebuild case.
