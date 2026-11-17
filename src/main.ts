// Step 3: REPL wired to the agent loop, with one harmless first tool.
import readline from "node:readline";
import type { Message } from "./llm.js";
import { turn, type Tool } from "./loop.js";

const currentTime: Tool = {
  def: {
    name: "current_time",
    description: "Get the current date and time. Use when the user asks about the time or date.",
    parameters: { type: "object", properties: {}, additionalProperties: false },
  },
  async run() {
    return new Date().toString();
  },
};

const history: Message[] = [
  {
    role: "system",
    content:
      "You are a helpful assistant with tools. Use a tool when it helps you answer accurately. " +
      "When done, give a concise final answer.",
  },
];

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
console.log("my-agent — now with tools. Type 'exit' to quit.\n");

process.stdout.write("you › ");
for await (const line of rl) {
  const input = line.trim();
  if (input === "exit" || input === "quit") break;
  if (input) {
    history.push({ role: "user", content: input });
    try {
      for await (const ev of turn(history, [currentTime])) {
        if (ev.kind === "call") console.log(`  ⚙ ${ev.name}(${JSON.stringify(ev.args)})`);
        else if (ev.kind === "result") console.log(`    ↳ ${ev.output}`);
        else if (ev.kind === "say") console.log(ev.text);
        else console.log(`\n${ev.text}\n`);
      }
    } catch (err) {
      console.error(`\nerror: ${(err as Error).message}\n`);
    }
  }
  process.stdout.write("you › ");
}
rl.close();