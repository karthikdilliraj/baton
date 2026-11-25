# baton — design & internals

Developer documentation. For usage, see the [README](../README.md).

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
agent.ts    multi-agent: runAgent factory, recursive delegate_task, shared budgets
agents.ts   example registry: network / explorer / action / research-lead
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

## Multi-agent orchestration

An agent is just (system prompt + tools + model) run through the same `turn()`
loop. `delegate_task` is a tool whose `run()` starts a child loop; the child's
final answer becomes the tool result. **Brief down, report up** — parent and
child share no history, and siblings never talk directly.

- **Registry-driven** (`agents.ts`): any number of specialists, defined as
  configuration. The delegate tool's schema is generated from the registry.
- **Recursive**: agents with `canDelegate: true` get their own delegate tool
  (e.g. research-lead → network). Bounded by a shared orchestration context:
  depth limit (3), tree-wide spawn budget (10), tree-wide concurrency (3),
  and lineage-based cycle refusal.
- **Isolation by construction**: a child can only use its spec's tools —
  network can't write files, action can't fetch. Shell still hits the
  confirmation gate.
- **Subtree-aware parallelism**: a delegate batch runs concurrently only if
  every agent *reachable* from each named child is read-only — a read-only
  child that could delegate to a writer is not safe.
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