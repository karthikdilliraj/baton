// Step 11: --multi turns the harness into an orchestrator over specialist agents.
//   npm start                            → single-agent REPL
//   npm start -- --multi                 → orchestrator REPL (delegates to children)
//   npm start -- --multi --yes "prompt"  → one-shot, shell auto-approved
//   --trace                              → concise delegation lifecycle trace
//   --max-model-calls N                  → shared per-turn model-call budget
import path from "node:path";
import readline from "node:readline";
import { makeDelegateTool, newContext, type DelegateLifecycleEvent } from "./agent.js";
import { buildRegistry } from "./agents.js";
import { createAnthropicClient, type AnthropicThinking } from "./anthropic.js";
import { defaultContextOptions, estimateTokens, manageContext } from "./context.js";
import { createClient, type Message, type ThinkingOptions } from "./llm.js";
import { createModelBudget, fromComplete, turn, type Event, type ModelCall, type Tool } from "./loop.js";
import { loadSession, saveSession } from "./session.js";
import { makeTools } from "./tools.js";

const argv = process.argv.slice(2);
let useStream = true;
let provider: string | undefined = "openai";
let allowAllShell = false;
let multi = false;
let sessionName: string | undefined;
let thinkingArg: string | undefined;
let maxTokensArg: number | undefined;
let traceDelegates = false;
let maxModelCallsArg: number | undefined;
const rest: string[] = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === "--no-stream") useStream = false;
  else if (argv[i] === "--provider") provider = argv[++i];
  else if (argv[i].startsWith("--provider=")) provider = argv[i].slice("--provider=".length);
  else if (argv[i] === "--yes") allowAllShell = true;
  else if (argv[i] === "--multi") multi = true;
  else if (argv[i] === "--trace" || argv[i] === "--trace-delegates") traceDelegates = true;
  else if (argv[i] === "--thinking") thinkingArg = argv[++i];
  else if (argv[i].startsWith("--thinking=")) thinkingArg = argv[i].slice("--thinking=".length);
  else if (argv[i] === "--max-tokens") maxTokensArg = Number(argv[++i]);
  else if (argv[i].startsWith("--max-tokens=")) maxTokensArg = Number(argv[i].slice("--max-tokens=".length));
  else if (argv[i] === "--max-model-calls") maxModelCallsArg = Number(argv[++i]);
  else if (argv[i].startsWith("--max-model-calls=")) maxModelCallsArg = Number(argv[i].slice("--max-model-calls=".length));
  else if (argv[i] === "--session") sessionName = argv[++i];
  else if (argv[i].startsWith("--session=")) sessionName = argv[i].slice("--session=".length);
  else rest.push(argv[i]);
}
if (maxModelCallsArg !== undefined && (!Number.isInteger(maxModelCallsArg) || maxModelCallsArg < 0)) {
  console.error("--max-model-calls must be a non-negative integer");
  process.exit(1);
}
if (provider !== "openai" && provider !== "anthropic") {
  console.error("--provider must be openai or anthropic");
  process.exit(1);
}
let thinking: ThinkingOptions | undefined;
let anthropicThinking: AnthropicThinking | undefined;
if (thinkingArg && provider === "anthropic") {
  if (thinkingArg === "adaptive") anthropicThinking = { type: "adaptive" };
  else if (thinkingArg === "disabled") anthropicThinking = { type: "disabled" };
  else if (/^\d+$/.test(thinkingArg) && Number(thinkingArg) >= 1024) {
    anthropicThinking = { type: "enabled", budget_tokens: Number(thinkingArg) };
  } else {
    console.error("Anthropic --thinking must be adaptive, disabled, or a token budget of at least 1024");
    process.exit(1);
  }
} else if (thinkingArg) {
  const [format, effort] = thinkingArg.split(":") as [string, string | undefined];
  if (format === "qwen") thinking = { format: "qwen" };
  else if (format === "openai") thinking = { format: "openai", effort: (effort as ThinkingOptions["effort"]) ?? "medium" };
  else if (format === "openrouter") thinking = { format: "openrouter", effort: (effort as ThinkingOptions["effort"]) ?? "medium" };
  else {
    console.error("--thinking must be: qwen | openai[:low|medium|high] | openrouter[:low|medium|high]");
    process.exit(1);
  }
}
if (sessionName !== undefined && !/^[a-zA-Z0-9_-]+$/.test(sessionName)) {
  console.error("Error: session name may only contain letters, digits, '-' and '_'");
  process.exit(1);
}
const sessionFile = sessionName ? path.join(".sessions", `${sessionName}.json`) : undefined;
const oneShot = rest.join(" ").trim();
const client = provider === "anthropic"
  ? createAnthropicClient({ thinking: anthropicThinking, maxTokens: maxTokensArg })
  : createClient({ thinking, maxTokens: maxTokensArg });
const call: ModelCall = useStream ? client.stream : fromComplete(client.complete);

// --- input: one readline, a line queue, consumers pull ---------------------
// A queue (instead of for-await) lets mid-turn confirmation prompts share
// stdin with the REPL without two interfaces fighting over the stream.
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
const queue: string[] = [];
let inputClosed = false;
let wake: (() => void) | null = null;
rl.on("line", (l) => {
  queue.push(l);
  wake?.();
});
rl.on("close", () => {
  inputClosed = true;
  wake?.();
});

async function nextLine(): Promise<string | null> {
  while (queue.length === 0 && !inputClosed) {
    await new Promise<void>((resolve) => {
      wake = resolve;
    });
    wake = null;
  }
  return queue.shift() ?? null;
}

// --- shell policy -----------------------------------------------------------
let currentAbort: AbortController | null = null;
process.on("SIGINT", () => {
  if (currentAbort) {
    currentAbort.abort(); // interrupt the in-flight turn; history rolls back
  } else {
    process.exit(0);
  }
});

async function confirmShell(command: string): Promise<boolean> {
  if (allowAllShell) return true;
  if (!process.stdin.isTTY || inputClosed) return false; // can't ask → don't run
  console.log(`\n  ⚠ shell wants to run:\n    ${command}`);
  for (;;) {
    process.stdout.write("  allow? [y]es once / [a]lways this session / [n]o › ");
    const answer = (await nextLine())?.trim().toLowerCase();
    if (answer === "a") {
      allowAllShell = true;
      console.log("  (shell auto-approved for the rest of this session)");
      return true;
    }
    if (answer === "y") return true;
    if (answer === "n" || answer === null || answer === "") return false;
  }
}

const tools: Tool[] = [
  {
    def: {
      name: "current_time",
      description: "Get the current date and time.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
    },
    readonly: true,
    async run() {
      return new Date().toString();
    },
  },
  ...makeTools(process.cwd(), { confirmShell }),
];

// --- multi-agent mode ---------------------------------------------------------
const registry = multi ? buildRegistry(process.cwd(), { confirmShell }) : undefined;
if (provider === "anthropic" && registry) {
  for (const spec of registry.values()) spec.model ??= call;
}

function renderChildEvent(agentPath: string, ev: Event): void {
  const depth = agentPath.split("/").length - 1;
  const pad = "  ".repeat(depth + 1);
  const who = `[${agentPath.split("/").at(-1)}]`;
  if (ev.kind === "call") {
    console.log(`${pad}${who} ⚙ ${ev.name}(${JSON.stringify(ev.args).slice(0, 120)})`);
  } else if (ev.kind === "result") {
    console.log(`${pad}${who} ↳ ${ev.output.slice(0, 160).replace(/\n/g, " ⏎ ")}`);
  }
  // child deltas/done are noise for the parent UI; the report arrives as the
  // parent's own delegate_task result
}

function renderDelegateTrace(ev: DelegateLifecycleEvent): void {
  const who = `${ev.invocationId} (parent ${ev.parentInvocationId}) ${ev.agent}`;
  if (ev.phase === "start") {
    console.log(`  [trace] ${who} started`);
  } else {
    console.log(
      `  [trace] ${who} ${ev.status} in ${ev.elapsedMs}ms · tokens in ${ev.usage.input} / out ${ev.usage.output} / cached ${ev.usage.cached}`,
    );
  }
}

const history: Message[] = [
  {
    role: "system",
    content: multi
      ? "You are an orchestrator. You do not do work yourself — you delegate to specialist agents " +
        "with delegate_task and synthesize their reports. Write self-contained briefs: each agent " +
        "shares no memory with you, so include every fact it needs (paths, URLs, prior findings) and " +
        "the expected output. Delegate independent tasks in ONE batch so they run in parallel. " +
        "If a report shows failure, re-delegate with better context or report the limitation honestly. " +
        "When done, give the user a concise synthesized answer."
      : "You are a helpful agent with tools. Use tools when they help you answer accurately. " +
        "Inspect before changing things, and verify the results of your changes. " +
        "Shell commands require user approval; if one is denied, do not retry it. " +
        "When done, give a concise final answer.",
  },
];

if (sessionFile) {
  const loaded = await loadSession(sessionFile);
  if (loaded) {
    history.length = 0;
    history.push(...loaded);
    if (history[0]?.role !== "system") history.unshift({ role: "system", content: "You are a helpful agent with tools." });
    console.log(`(session '${sessionName}' restored: ${history.length} messages)`);
  }
}

async function runTurn(input: string): Promise<void> {
  const mark = history.length; // rollback point if the turn fails
  history.push({ role: "user", content: input });
  // Fresh orchestration budgets per top-level turn; shared across the whole tree.
  const abort = new AbortController();
  currentAbort = abort;
  const modelBudget = maxModelCallsArg !== undefined ? createModelBudget(maxModelCallsArg) : undefined;
  const ctx = multi
    ? newContext({}, renderChildEvent, abort.signal, {
        modelBudget,
        observer: traceDelegates ? renderDelegateTrace : undefined,
      })
    : undefined;
  const turnTools: Tool[] = multi ? [makeDelegateTool(registry!, ctx!)] : tools;
  let printed = false; // did we stream raw text for the current reply?
  const usage = { input: 0, output: 0, cached: 0 };
  try {
    for await (const ev of turn(history, turnTools, { maxSteps: 10, call, signal: abort.signal, modelBudget })) {
      if (ev.kind === "delta") {
        process.stdout.write(ev.text);
        printed = true;
      } else if (ev.kind === "usage") {
        usage.input += ev.usage.input;
        usage.output += ev.usage.output;
        usage.cached += ev.usage.cached;
      } else if (ev.kind === "call") {
        if (printed) {
          process.stdout.write("\n");
          printed = false;
        }
        console.log(`  ⚙ ${ev.name}(${JSON.stringify(ev.args).slice(0, 160)})`);
      } else if (ev.kind === "result") {
        console.log(`    ↳ ${ev.output.slice(0, 200).replace(/\n/g, " ⏎ ")}`);
      } else if (ev.kind === "say") {
        console.log(ev.text);
      } else if (ev.kind === "message") {
        // Reply content is rendered via deltas/say/done; message is metadata.
      } else {
        if (printed) process.stdout.write("\n\n");
        else console.log(`\n${ev.text}\n`);
        printed = false;
      }
    }
    const { compacted, dropped } = await manageContext(
      history, defaultContextOptions, provider === "anthropic" ? (messages) => client.complete(messages) : undefined,
    );
    if (compacted) console.log("(context: older turns compacted into a summary)");
    if (dropped > 0) console.log(`(context: dropped ${dropped} old turn(s) to fit the budget)`);
    console.log(`(context: ~${estimateTokens(history)} tokens · api: in ${usage.input} / out ${usage.output} / cached ${usage.cached})\n`);
    if (sessionFile) await saveSession(sessionFile, history);
  } catch (err) {
    if (printed) process.stdout.write("\n");
    history.length = mark; // forget the failed turn entirely so retry starts clean
    if ((err as Error).name === "AbortError") console.log("(turn interrupted)\n");
    else console.error(`\nerror: ${(err as Error).message}\n`);
  } finally {
    currentAbort = null;
  }
}

if (oneShot) {
  await runTurn(oneShot);
  rl.close();
  process.exit(0);
}

console.log(
  multi
    ? `baton (orchestrator) — agents: ${[...registry!.keys()].join(", ")}`
    : `baton — tools: ${tools.map((t) => t.def.name).join(", ")}`,
);
console.log(
  `mode: ${useStream ? "streaming" : "non-streaming"} · shell: ${allowAllShell ? "auto-approve (--yes)" : "confirm each command"}` +
    `${maxModelCallsArg !== undefined ? ` · model calls/turn: ${maxModelCallsArg}` : ""}` +
    `${traceDelegates ? " · delegate trace: on" : ""}` +
    `${sessionName ? ` · session: ${sessionName}` : ""} · 'exit' to quit, 'reset' to clear\n`,
);

for (;;) {
  process.stdout.write("you › ");
  const line = await nextLine();
  if (line === null) break;
  const input = line.trim();
  if (input === "exit" || input === "quit") break;
  if (input === "reset") {
    history.length = 1; // keep the system prompt only
    if (sessionFile) await saveSession(sessionFile, history);
    console.log("(history cleared)\n");
  } else if (input) {
    await runTurn(input);
  }
}
rl.close();
