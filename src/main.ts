// Step 1: one model call, print the reply.
import { complete } from "./llm.js";

const reply = await complete([{ role: "user", content: "Say hello in one short sentence." }]);
console.log(reply.content);