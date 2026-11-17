// Step 7: streaming output by default (--no-stream to disable).
//   npm start                            → REPL
//   npm start -- "prompt"                → run once and exit
//   npm start -- --no-stream "prompt"    → non-streaming mode
import readline from "node:readline";
import { defaultContextOptions, estimateTokens, manageContext } from "./context.js";
import { complete, stream, type Message } from "./llm.js";
import { fromComplete, turn, type ModelCall, type Tool } from "./loop.js";
import { makeTools } from "./tools.js";

const argv = process.argv.slice(2);
const useStream = !argv.includes("--no-stream");
const oneShot = argv.filter((a) => a !== "--no-stream").join(" ").trim();
const call: ModelCall = useStream ? stream : fromComplete(complete);

const tools: Tool[] = [
  {
    def: {
      name: "current_time",
      description: "Get the current date and time.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
    },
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
console.log(`mode: ${useStream ? "streaming" : "non-streaming"} · type 'exit' to quit\n`);

process.stdout.write("you › ");
for await (const line of rl) {
  const input = line.trim();
  if (input === "exit" || input === "quit") break;
  if (input) await runTurn(input);
  process.stdout.write("you › ");
}
rl.close();