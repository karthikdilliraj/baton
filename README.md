# my-agent

My own agent harness, built from scratch. Zero runtime dependencies — Node
built-ins only (`fetch`, `fs`, `child_process`, `readline`). Talks to any
OpenAI-compatible API (configured for Alibaba Token Plan / Qwen via `.env`).

## Run

```bash
npm start                              # interactive REPL (streaming)
npm start -- "your prompt"             # one-shot
npm start -- --no-stream "prompt"      # non-streaming mode
npm start -- --yes "prompt"            # auto-approve shell commands
npm start -- --session work "prompt"   # persistent session (.sessions/work.json)
npm test                               # offline tests, no API key needed
npm run typecheck
```

REPL commands: `exit`, `reset` (clear history). Sessions auto-save after every
turn and restore on startup; `--session` names are restricted to `[a-zA-Z0-9_-]`.

## Safety

- **Shell confirmation** — every shell command asks first in the REPL:
  `[y]` once, `[a]` always for this session, `[n]` deny. Denied commands are
  reported to the model as results (it's told not to retry). Non-interactive
  runs deny shell by default; `--yes` is the explicit opt-out. As a library,
  `makeTools(workdir)` with no `confirmShell` hook disables shell entirely.
- **Workspace confinement** — file tools check both the string path *and* the
  real path (symlinks can't smuggle reads/writes outside the workspace; new
  nested paths are validated via their deepest existing ancestor).

## Architecture

```
main.ts   entry: REPL + one-shot mode, renders events
  │
  ▼
loop.ts   turn(): async generator — the agent loop
  │         model reply → tool calls → execute → results back → repeat
  │         yields events: say | call | result | done
  ▼
llm.ts    complete(): messages → next assistant message
  │         clean internal types, OpenAI wire format hidden inside
  ▼
tools.ts  makeTools(workdir): read_file, write_file, list_dir, shell
            paths confined to the workspace; shell has a 30s timeout

context.ts  estimate / trim / compact — keeps history within a token budget
session.ts  save/load conversations as validated JSON (.sessions/<name>.json)
```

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
  reassembles tool calls from indexed fragments. The loop takes any `ModelCall`
  (generator yielding chunks, returning the final message), so streaming and
  non-streaming share one code path.
- **Testable** — the model call is injectable; `test/` runs the whole harness
  offline against a scripted model.
- **Parallel tool batches** — when the model requests several tools at once,
  the batch runs concurrently *only if every call is a known read-only tool*
  (`readonly: true`). Writers/shell/unknown tools force sequential execution,
  because independent arguments don't guarantee independent side effects.
  Results always go back in call order with matching `tool_call_id`s.
  Argument-level dependencies never appear in one batch — the model resolves
  those across loop steps, seeing each result before forming the next call.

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

## Build history (one commit per step)

1. Model layer: one chat-completions call
2. Multi-turn REPL: the history array is the memory
3. Agent loop + first tool (`current_time`)
4. Real tools + guardrails, one-shot mode
5. Context management: estimate, trim, compact, sliding window
6. Injectable model call + offline test suite
7. SSE streaming with tool-call fragment assembly
8. Persistent sessions with validated save/load
9. Parallel read-only tool batches, order-preserving results
10. Safety: shell confirmation gate, symlink-safe workspace confinement

## Ideas for next steps

- More tools: web fetch, grep, git
- Token-accurate counting (provider usage fields) instead of estimates
- A permission prompt before dangerous shell commands