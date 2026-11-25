# baton

*Pass the baton: brief down, report up.*

A minimal agent harness for TypeScript/Node. It runs the loop that turns an
LLM into an agent: send the conversation and tool definitions to the model,
execute the tool calls it requests, feed the results back, and repeat until it
produces a final answer. Ships with workspace-safe tools, streaming output,
context management, persistent sessions, and multi-agent orchestration with
operator approval gates. Zero runtime dependencies; runs on Bun using
Node-compatible built-ins, and works with any OpenAI-compatible API.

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

A full real-world example — three specialists, frozen proposals, operator
approval gates, audit trail — lives in
[optical-assistant](../optical-assistant), built entirely on this library.

## CLI reference

```bash
bun start                              # interactive REPL (streaming)
bun start -- "your prompt"             # one-shot
bun start -- --multi                   # orchestrator mode: delegate to specialist agents
bun start -- --multi --yes "prompt"    # one-shot multi-agent, shell auto-approved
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
- Subagents only get their spec's tools; delegation is bounded by depth, spawn,
  and concurrency budgets.

## Deeper docs

Architecture, context management, multi-agent internals, and design rationale:
[docs/DESIGN.md](docs/DESIGN.md).
