# my-agent

My own agent harness, built from scratch. Zero runtime dependencies — Node
built-ins only (`fetch`, `fs`, `child_process`, `readline`). Talks to any
OpenAI-compatible API (configured for Alibaba Token Plan / Qwen via `.env`).

## Run

```bash
npm start                     # interactive REPL
npm start -- "your prompt"    # one-shot
npm run typecheck
```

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
```

Design choices:
- **Messages are a discriminated union** (`llm.ts`), not loose objects — the
  compiler checks each role's shape.
- **The loop is an async generator** (`loop.ts`) — it yields events instead of
  taking callbacks, so the UI is just a `for await` consumer.
- **Errors are results** — a failing tool returns an error string to the model
  instead of crashing, so the model can recover.
- **Step limit** — `turn()` stops after 10 model round-trips per user turn.

## Build history (one commit per step)

1. Model layer: one chat-completions call
2. Multi-turn REPL: the history array is the memory
3. Agent loop + first tool (`current_time`)
4. Real tools + guardrails, one-shot mode

## Ideas for next steps

- Streaming responses (SSE) for live token output
- Offline tests with a scripted fake model
- More tools: web fetch, grep, git
- Conversation save/load, context trimming for long chats