// Step 11: multi-agent orchestration.
// An agent = (system prompt + tools + model) run through the SAME turn() loop.
// Delegation is a tool whose run() spins up a child loop; recursion is bounded
// by a shared orchestration context (depth, lineage, spawn budget, semaphore).
import { complete, type Message } from "./llm.js";
import { fromComplete, turn, type Event, type ModelCall, type Tool } from "./loop.js";

export interface AgentSpec {
  name: string;
  /** Shown to the parent's model: WHEN to pick this agent. */
  description: string;
  systemPrompt: string;
  tools: Tool[];
  /** Per-agent model (cheap workers, strong orchestrators). Default: the real API. */
  model?: ModelCall;
  maxSteps?: number;
  /** May this agent delegate further? Default false (leaf specialist). */
  canDelegate?: boolean;
}

export interface OrchestrLimits {
  maxDepth: number; // deepest agent level (root = 0)
  maxSpawns: number; // total agents spawned per top-level turn
  maxConcurrent: number; // agents running at once, tree-wide
}

export const DEFAULT_LIMITS: OrchestrLimits = { maxDepth: 3, maxSpawns: 10, maxConcurrent: 3 };

/** Shared down the whole tree: counters are shared, histories are private. */
export interface OrchestrationContext {
  depth: number;
  lineage: string[]; // root..current owner, for cycle refusal
  spawned: { count: number };
  active: { count: number };
  waiters: Array<() => void>;
  limits: OrchestrLimits;
  signal?: AbortSignal;
  onEvent?: (path: string, ev: Event) => void;
}

export function newContext(
  limits: Partial<OrchestrLimits> = {},
  onEvent?: (path: string, ev: Event) => void,
  signal?: AbortSignal,
): OrchestrationContext {
  return {
    depth: 0,
    lineage: ["root"],
    spawned: { count: 0 },
    active: { count: 0 },
    waiters: [],
    limits: { ...DEFAULT_LIMITS, ...limits },
    signal,
    onEvent,
  };
}

// --- tree-wide concurrency semaphore ----------------------------------------
async function acquire(ctx: OrchestrationContext): Promise<void> {
  if (ctx.active.count < ctx.limits.maxConcurrent) {
    ctx.active.count++;
    return;
  }
  await new Promise<void>((resolve) => ctx.waiters.push(resolve));
  // slot handed off directly by release(); count unchanged
}

function release(ctx: OrchestrationContext): void {
  const next = ctx.waiters.shift();
  if (next) next();
  else ctx.active.count--;
}

// --- parallel-safety analysis ------------------------------------------------
/**
 * A delegate call is parallel-safe iff NO agent reachable from the named
 * child (itself + anything it may delegate to, transitively) has an
 * order-dependent (sequential) tool. Cycle-aware, memoized.
 */
export function parallelSafeSubtrees(registry: Map<string, AgentSpec>): Set<string> {
  const cache = new Map<string, boolean>();
  const visiting = new Set<string>();

  const noSequential = (spec: AgentSpec): boolean => spec.tools.every((t) => t.sequential !== true);

  const safe = (name: string): boolean => {
    if (cache.has(name)) return cache.get(name)!;
    if (visiting.has(name)) return true; // cycle: assume safe, outer frames decide
    visiting.add(name);
    const spec = registry.get(name);
    let result = false;
    if (spec) {
      result = noSequential(spec);
      if (result && spec.canDelegate) {
        for (const other of registry.keys()) {
          if (other !== name && !safe(other)) {
            result = false;
            break;
          }
        }
      }
    }
    visiting.delete(name);
    cache.set(name, result);
    return result;
  };

  const out = new Set<string>();
  for (const name of registry.keys()) if (safe(name)) out.add(name);
  return out;
}

// --- the agent factory --------------------------------------------------------
/** Run one child agent to completion; its final answer becomes the report. */
export async function runAgent(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext, // already set for THIS child (depth/lineage updated)
  registry: Map<string, AgentSpec>,
): Promise<string> {
  if (ctx.spawned.count >= ctx.limits.maxSpawns) {
    return `Error: agent spawn budget exhausted (${ctx.limits.maxSpawns}). Do the work yourself with your own tools or report back.`;
  }
  ctx.spawned.count++;
  await acquire(ctx);
  const path = ctx.lineage.join("/");
  try {
    const tools = spec.tools.filter((t) => t.def.name !== "delegate_task");
    if (spec.canDelegate && ctx.depth < ctx.limits.maxDepth) {
      tools.push(makeDelegateTool(registry, ctx));
    }
    const history: Message[] = [
      { role: "system", content: spec.systemPrompt },
      { role: "user", content: brief },
    ];
    let report = "";
    for await (const ev of turn(history, tools, {
      maxSteps: spec.maxSteps ?? 8,
      call: spec.model ?? fromComplete(complete),
      signal: ctx.signal,
    })) {
      if (ev.kind === "done") report = ev.text;
      ctx.onEvent?.(path, ev);
    }
    return report || "(agent produced no final answer)";
  } catch (err) {
    return `Error: agent '${spec.name}' failed: ${(err as Error).message}`;
  } finally {
    release(ctx);
  }
}

// --- the delegate tool ---------------------------------------------------------
/** Build delegate_task for one owner (root or any child) against a registry. */
export function makeDelegateTool(registry: Map<string, AgentSpec>, ctx: OrchestrationContext): Tool {
  const names = [...registry.keys()];
  const safe = parallelSafeSubtrees(registry);
  return {
    def: {
      name: "delegate_task",
      description:
        "Delegate a task to a specialist agent and receive its report. Available agents:\n" +
        names.map((n) => `- ${n}: ${registry.get(n)!.description}`).join("\n") +
        "\nThe agent shares NO memory with you: the brief must be self-contained. " +
        "Independent tasks may be delegated in one batch to run in parallel.",
      parameters: {
        type: "object",
        properties: {
          agent: { type: "string", enum: names, description: "which specialist to run" },
          task: { type: "string", description: "what to accomplish" },
          context: { type: "string", description: "every fact the agent needs (files, URLs, prior findings)" },
          expected_output: { type: "string", description: "what the report should contain/format" },
        },
        required: ["agent", "task"],
        additionalProperties: false,
      },
    },
    canParallel: (args) => safe.has(String(args.agent)),
    async run(args) {
      const name = String(args.agent ?? "");
      const spec = registry.get(name);
      if (!spec) return `Error: unknown agent '${name}'. Available: ${names.join(", ")}`;
      if (ctx.lineage.includes(name)) {
        return `Error: delegation cycle — '${name}' is already in this chain (${ctx.lineage.join(" → ")}). Do the work yourself.`;
      }
      const childDepth = ctx.depth + 1;
      if (childDepth > ctx.limits.maxDepth) {
        return `Error: delegation depth limit (${ctx.limits.maxDepth}) reached. Do the work yourself with your own tools.`;
      }
      if (typeof args.task !== "string" || !args.task.trim()) {
        return "Error: 'task' must be a non-empty string.";
      }
      const brief = [
        `Task: ${args.task}`,
        typeof args.context === "string" && args.context ? `Context: ${args.context}` : null,
        typeof args.expected_output === "string" && args.expected_output ? `Expected output: ${args.expected_output}` : null,
      ]
        .filter(Boolean)
        .join("\n\n");
      const childCtx: OrchestrationContext = {
        ...ctx,
        depth: childDepth,
        lineage: [...ctx.lineage, name],
      };
      return await runAgent(spec, brief, childCtx, registry);
    },
  };
}