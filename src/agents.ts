// Step 11: example agent registry. These are CONFIGURATION, not machinery —
// add/remove specs freely; the delegate tool and safety analysis adapt.
import type { AgentSpec } from "./agent.js";
import { httpGetTool, makeTools, type ToolHooks } from "./tools.js";

const REPORT_FORMAT =
  "Finish with a report in this format:\nResult: <what you found/did>\nEvidence: <URLs, paths, outputs>\nFailures: <what went wrong, or 'none'>";

export function buildRegistry(workdir: string, hooks: ToolHooks): Map<string, AgentSpec> {
  const fileTools = makeTools(workdir, hooks);
  const readOnlyFileTools = fileTools.filter((t) => t.readonly === true);

  const specs: AgentSpec[] = [
    {
      name: "network",
      description: "Fetches and inspects remote data over HTTP (pages, APIs). Cannot modify local files.",
      systemPrompt:
        "You are a network specialist. Use http_get to fetch and verify remote data. " +
        "You never modify local files — you have no tools for that. Be precise about URLs and status codes.\n" +
        REPORT_FORMAT,
      tools: [httpGetTool],
      maxSteps: 6,
    },
    {
      name: "explorer",
      description: "Explores the local workspace read-only: reads files, lists directories. Never writes.",
      systemPrompt:
        "You are a workspace explorer. Read and list files to answer questions about the local project. " +
        "You never modify anything — you have no write tools. Cite exact paths.\n" +
        REPORT_FORMAT,
      tools: readOnlyFileTools,
      maxSteps: 8,
    },
    {
      name: "action",
      description: "Executes local work: writes files and runs shell commands (each shell command needs user approval). No network access.",
      systemPrompt:
        "You are an execution specialist. Write files and run shell commands to accomplish local tasks. " +
        "You have no network tools. Shell commands may be denied by the user — if denied, do not retry; adapt or report.\n" +
        REPORT_FORMAT,
      tools: fileTools,
      maxSteps: 10,
    },
    {
      name: "research-lead",
      description: "Leads multi-step research: breaks a question into subtasks, delegates to network/explorer, synthesizes. Use for complex research questions.",
      systemPrompt:
        "You are a research lead. Break the task into subtasks and delegate them with self-contained briefs " +
        "(task + context + expected_output). You may inspect files yourself, but delegate fetching to network " +
        "and broad exploration to explorer. Synthesize the reports into one coherent answer; do not just paste them.\n" +
        REPORT_FORMAT,
      tools: readOnlyFileTools,
      canDelegate: true, // middle manager: gets its own delegate_task tool
      delegateTo: ["network", "explorer"], // explicit routing policy: never action
      maxSteps: 8,
    },
  ];

  return new Map(specs.map((s) => [s.name, s]));
}