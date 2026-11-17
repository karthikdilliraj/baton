// Step 2: multi-turn conversation. The history array IS the agent's memory.
import readline from "node:readline";
import { complete, type Message } from "./llm.js";

const history: Message[] = [
  { role: "system", content: "You are a helpful, concise assistant." },
];

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
console.log("my-agent — chat with the model. Type 'exit' to quit.\n");

// Async iteration buffers input lines and ends cleanly at EOF (Ctrl+D or pipe).
process.stdout.write("you › ");
for await (const line of rl) {
  const input = line.trim();
  if (input === "exit" || input === "quit") break;
  if (input) {
    history.push({ role: "user", content: input });
    try {
      const reply = await complete(history);
      history.push(reply);
      console.log(`\n${reply.content ?? "(no text)"}\n`);
    } catch (err) {
      history.pop(); // drop the failed turn so it doesn't pollute history
      console.error(`\nerror: ${(err as Error).message}\n`);
    }
  }
  process.stdout.write("you › ");
}
rl.close();