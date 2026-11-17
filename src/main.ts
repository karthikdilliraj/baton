// Step 8: persistent sessions (--session <name>), auto-saved after each turn.
//   npm start                            → REPL
//   npm start -- "prompt"                → run once and exit
//   npm start -- --no-stream "prompt"    → non-streaming mode
//   npm start -- --session work "prompt" → save/load .sessions/work.json
import path from "node:path";
import readline from "node:readline";
import { defaultContextOptions, estimateTokens, manageContext } from "./context.js";
import { complete, stream, type Message } from "./llm.js";
import { fromComplete, turn, type ModelCall, type Tool } from "./loop.js";
import { loadSession, saveSession } from "./session.js";
import { makeTools } from "./tools.js";

const argv = process.argv.slice(2);
let useStream = true;
let sessionName: string | undefined;
const rest: string[] = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === "--no-stream") useStream = false;
  else if (argv[i] === "--session") sessionName = argv[++i];
  else if (argv[i].startsWith("--session=")) sessionName = argv[i].slice("--session=".length);
  else rest.push(argv[i]);
}
if (sessionName !== undefined && !/^[a-zA-Z0-9_-]+$/.test(sessionName)) {
  console.error("Error: session name may only contain letters, digits, '-' and '_'");
  process.exit(1);
}
const sessionFile = sessionName ? path.join(".sessions", `${sessionName}.json`) : undefined;
const oneShot = rest.join(" ").trim();
const call: ModelCall = useStream ? stream : fromComplete(complete);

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
  ...makeTools(process.cwd()),
];

const history: Message[] = [
  {
    role: "system",
    content:
      "You are a helpful agent with tools. Use tools when they help you answer accurately. " +
      "Inspect before changing things, and verify the results of your changes. " +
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
  let printed = false; // did we stream raw text for the current reply?
  try {
    for await (const ev of turn(history, tools, 10, call)) {
      if (ev.kind === "delta") {
        process.stdout.write(ev.text);
        printed = true;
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
      } else {
        // done: streamed text just needs a newline; otherwise print the answer
        if (printed) process.stdout.write("\n\n");
        else console.log(`\n${ev.text}\n`);
        printed = false;
      }
    }
    const { compacted, dropped } = await manageContext(history, defaultContextOptions);
    if (compacted) console.log("(context: older turns compacted into a summary)");
    if (dropped > 0) console.log(`(context: dropped ${dropped} old turn(s) to fit the budget)`);
    console.log(`(context: ~${estimateTokens(history)} tokens)\n`);
    if (sessionFile) await saveSession(sessionFile, history);
  } catch (err) {
    if (printed) process.stdout.write("\n");
    history.length = mark; // forget the failed turn entirely so retry starts clean
    console.error(`\nerror: ${(err as Error).message}\n`);
  }
}

if (oneShot) {
  await runTurn(oneShot);
  process.exit(0);
}

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
console.log(`my-agent — tools: ${tools.map((t) => t.def.name).join(", ")}`);
console.log(
  `mode: ${useStream ? "streaming" : "non-streaming"}${sessionName ? ` · session: ${sessionName}` : ""} · type 'exit' to quit, 'reset' to clear\n`,
);

process.stdout.write("you › ");
for await (const line of rl) {
  const input = line.trim();
  if (input === "exit" || input === "quit") break;
  if (input === "reset") {
    history.length = 1; // keep the system prompt only
    if (sessionFile) await saveSession(sessionFile, history);
    console.log("(history cleared)\n");
  } else if (input) {
    await runTurn(input);
  }
  process.stdout.write("you › ");
}
rl.close();