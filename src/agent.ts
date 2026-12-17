// Step 11: multi-agent orchestration.
// An agent = (system prompt + tools + model) run through the SAME turn() loop.
// Delegation is a tool whose run() spins up a child loop; recursion is bounded
// by a shared orchestration context (depth, lineage, spawn budget, semaphore).
import { complete, type Message, type Usage } from "./llm.js";
import {
  fromComplete,
  modelBudgetExhaustedText,
  turn,
  type AnyTool,
  type Event,
  type ModelCall,
  type ModelCallBudget,
  type StructuredTool,
  type Tool,
  type ToolContext,
  type ToolOutput,
} from "./loop.js";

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
  /**
   * Optional routing allowlist for a delegating agent: names this agent may
   * delegate to. Omitted = the whole registry; empty = no delegates. Unknown
   * names are rejected when the delegate tool is built.
   */
  readonly delegateTo?: readonly string[];
}

export interface OrchestrLimits {
  maxDepth: number; // deepest agent level (root = 0)
  maxSpawns: number; // total agents spawned per top-level turn
  maxConcurrent: number; // agents running models or their own tools at once, tree-wide
}

export const DEFAULT_LIMITS: OrchestrLimits = { maxDepth: 3, maxSpawns: 10, maxConcurrent: 3 };

export type DelegateStatus = "completed" | "failed" | "interrupted" | "budget_exhausted";

/** Opt-in structured result of one delegation (stable status + report). */
export interface DelegateResult {
  status: DelegateStatus;
  report: string;
}

export type DelegateLifecyclePhase = "start" | "end";

/**
 * Lifecycle metadata for one delegate invocation. Deliberately contains no
 * brief/report text: only identity, timing, status, and token usage.
 */
export interface DelegateLifecycleEvent {
  phase: DelegateLifecyclePhase;
  invocationId: string; // unique per invocation (parallel siblings differ)
  parentInvocationId: string; // parent invocation ID, or "root"
  agent: string;
  elapsedMs: number; // 0 on start; wall time on end
  status: DelegateStatus | "running"; // "running" on start; stable status on end
  usage: Usage; // aggregated model usage for this invocation only
}

export type DelegateObserver = (event: DelegateLifecycleEvent) => void;

export interface OrchestrationOptions {
  /** Shared per-turn model-call cap inherited by root/children via context. */
  modelBudget?: ModelCallBudget;
  /** Opt-in lifecycle observer for delegation tracing. */
  observer?: DelegateObserver;
}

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
  /** Shared per-turn model-call cap, inherited by every child loop. */
  modelBudget?: ModelCallBudget;
  /** Opt-in lifecycle observer, inherited by every child loop. */
  observer?: DelegateObserver;
  /** Internal: structured result opt-in propagated to descendants. */
  structuredResults?: boolean;
  /** Internal: invocation ID of the caller that spawned this context. */
  parentInvocationId?: string;
}

export function newContext(
  limits: Partial<OrchestrLimits> = {},
  onEvent?: (path: string, ev: Event) => void,
  signal?: AbortSignal,
  options: OrchestrationOptions = {},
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
    modelBudget: options.modelBudget,
    observer: options.observer,
  };
}

// --- invocation tracing -------------------------------------------------------
let invocationCounter = 0;
function nextInvocationId(): string {
  invocationCounter++;
  return `inv-${invocationCounter}`;
}

function emitObserver(observer: DelegateObserver | undefined, event: DelegateLifecycleEvent): void {
  if (!observer) return;
  try {
    observer(event);
  } catch {
    // Tracing is observational: a broken observer must not change delegation outcomes.
  }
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

// --- routing policy -----------------------------------------------------------
/** Validate explicit delegateTo lists; unknown names are a configuration error. */
export function validateDelegateRoutes(registry: Map<string, AgentSpec>): void {
  const available = [...registry.keys()].join(", ");
  for (const [name, spec] of registry) {
    if (spec.delegateTo === undefined) continue;
    for (const target of spec.delegateTo) {
      if (!registry.has(target)) {
        throw new Error(
          `Agent '${name}' has unknown delegate target '${target}' in delegateTo` +
            (available ? ` (available: ${available})` : " (registry is empty)"),
        );
      }
    }
  }
}

/** Names reachable from an agent through configured delegate edges. */
function delegateTargets(spec: AgentSpec, registry: Map<string, AgentSpec>): readonly string[] {
  if (!spec.canDelegate) return [];
  return spec.delegateTo !== undefined ? spec.delegateTo : [...registry.keys()];
}

/** Eligible targets for one owner: routing policy minus ancestors/current. */
export function eligibleDelegateTargets(
  registry: Map<string, AgentSpec>,
  owner: AgentSpec | undefined,
  lineage: readonly string[],
): string[] {
  validateDelegateRoutes(registry);
  const base = owner ? delegateTargets(owner, registry) : registry.keys();
  const seen = new Set<string>();
  const out: string[] = [];
  for (const name of base) {
    if (lineage.includes(name) || seen.has(name)) continue;
    if (owner && owner.name === name) continue; // current agent/self
    if (!registry.has(name)) continue; // validated above
    seen.add(name);
    out.push(name);
  }
  return out;
}

// --- parallel-safety analysis ------------------------------------------------
/**
 * A delegate call is parallel-safe iff NO agent reachable from the named
 * child (itself + anything it may delegate to, transitively, using configured
 * delegateTo edges) has an order-dependent (sequential) tool. Cycle-safe;
 * reachability is evaluated per root so a cycle can never mask a reachable
 * sequential tool.
 */
export function parallelSafeSubtrees(registry: Map<string, AgentSpec>): Set<string> {
  validateDelegateRoutes(registry);
  const out = new Set<string>();
  for (const name of registry.keys()) {
    const seen = new Set<string>();
    const stack = [name];
    let safe = true;
    while (stack.length) {
      const current = stack.pop()!;
      if (seen.has(current)) continue;
      seen.add(current);
      const spec = registry.get(current);
      if (!spec) {
        safe = false;
        break;
      }
      if (spec.tools.some((t) => t.sequential === true)) {
        safe = false;
        break;
      }
      for (const target of delegateTargets(spec, registry)) {
        if (target === current) continue;
        stack.push(target);
      }
    }
    if (safe) out.add(name);
  }
  return out;
}

// --- the agent factory --------------------------------------------------------
class ModelCallBudgetExhaustedError extends Error {
  constructor(readonly limit: number) {
    super(modelBudgetExhaustedText(limit));
    this.name = "ModelCallBudgetExhaustedError";
  }
}

/**
 * Run one child agent and return an explicit runtime outcome. The report is
 * always a string (legacy-compatible); status comes from runtime events, never
 * from inspecting report prose. Existing callers normally use runAgent().
 */
export async function runAgentResult(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext, // already set for THIS child (depth/lineage updated)
  registry: Map<string, AgentSpec>,
): Promise<DelegateResult> {
  if (ctx.spawned.count >= ctx.limits.maxSpawns) {
    return {
      status: "budget_exhausted",
      report: `Error: agent spawn budget exhausted (${ctx.limits.maxSpawns}). Do the work yourself with your own tools or report back.`,
    };
  }
  ctx.spawned.count++;
  const path = ctx.lineage.join("/");
  const invocationId = nextInvocationId();
  const parentInvocationId = ctx.parentInvocationId ?? "root";
  const startedAt = Date.now();
  const usage: Usage = { input: 0, output: 0, cached: 0 };
  let cacheWrite: number | undefined;
  const usageSnapshot = (): Usage => cacheWrite === undefined ? { ...usage } : { ...usage, cacheWrite };
  emitObserver(ctx.observer, {
    phase: "start",
    invocationId,
    parentInvocationId,
    agent: spec.name,
    elapsedMs: 0,
    status: "running",
    usage: usageSnapshot(),
  });

  let status: DelegateStatus = "completed";
  let report = "";

  // Overlapping tools from the same agent share a slot. Waiting for a
  // delegate does not use a slot: that child acquires its own when it runs.
  let activeOperations = 0;
  let slot: Promise<void> | undefined;
  function startActivity(): Promise<void> {
    activeOperations++;
    return (slot ??= acquire(ctx));
  }

  function endActivity(): void {
    activeOperations--;
    if (activeOperations === 0) {
      slot = undefined;
      release(ctx);
    }
  }

  try {
    const tools: AnyTool[] = spec.tools.filter((tool) => tool.def.name !== "delegate_task").map((tool): Tool => ({
      def: tool.def,
      readonly: tool.readonly,
      sequential: tool.sequential,
      canParallel: tool.canParallel?.bind(tool),
      summarize: tool.summarize?.bind(tool),
      async run(args, toolCtx): Promise<string | ToolOutput> {
        await startActivity();
        try {
          if (ctx.signal?.aborted || toolCtx?.signal?.aborted) {
            return { text: "(interrupted)", isError: true };
          }
          return await tool.run(args, toolCtx);
        } finally {
          endActivity();
        }
      },
    }));
    // Descendants see this invocation as their parent, and inherit its
    // structured-result opt-in through the child context.
    const toolCtx: OrchestrationContext = { ...ctx, parentInvocationId: invocationId };
    if (spec.canDelegate && ctx.depth < ctx.limits.maxDepth) {
      const targets = eligibleDelegateTargets(registry, spec, ctx.lineage);
      if (targets.length > 0) {
        tools.push(
          ctx.structuredResults
            ? makeDelegateTool(registry, toolCtx, { owner: spec, structuredResults: true })
            : makeDelegateTool(registry, toolCtx, { owner: spec, structuredResults: false }),
        );
      }
    }
    const history: Message[] = [
      { role: "system", content: spec.systemPrompt },
      { role: "user", content: brief },
    ];
    const call = spec.model ?? fromComplete(complete);
    const limitedCall: ModelCall = async function* (messages, definitions, options) {
      await startActivity();
      try {
        if (options?.signal?.aborted) return { role: "assistant", content: "(interrupted)" };
        // Debit atomically right before dispatching this child's model call.
        if (ctx.modelBudget && !ctx.modelBudget.tryConsume()) {
          throw new ModelCallBudgetExhaustedError(ctx.modelBudget.limit);
        }
        return yield* call(messages, definitions, options);
      } finally {
        endActivity();
      }
    };
    for await (const ev of turn(history, tools, {
      maxSteps: spec.maxSteps ?? 8,
      call: limitedCall,
      signal: ctx.signal,
    })) {
      if (ev.kind === "done") {
        report = ev.text;
        if (ev.exhaustedBudget) status = "budget_exhausted";
      } else if (ev.kind === "usage") {
        usage.input += ev.usage.input;
        usage.output += ev.usage.output;
        usage.cached += ev.usage.cached;
        if (ev.usage.cacheWrite !== undefined) cacheWrite = (cacheWrite ?? 0) + ev.usage.cacheWrite;
      }
      ctx.onEvent?.(path, ev);
    }
    if (ctx.signal?.aborted) status = "interrupted";
    report = report || "(agent produced no final answer)";
    return { status, report };
  } catch (err) {
    if (err instanceof ModelCallBudgetExhaustedError) {
      status = "budget_exhausted";
      report = modelBudgetExhaustedText(err.limit);
      try {
        ctx.onEvent?.(path, {
          kind: "done",
          text: report,
          exhaustedBudget: { kind: "model_calls", limit: err.limit },
        });
      } catch {
        // Event rendering must not change the explicit outcome.
      }
      return { status, report };
    }
    if (ctx.signal?.aborted || (err as Error)?.name === "AbortError") status = "interrupted";
    else status = "failed";
    report = `Error: agent '${spec.name}' failed: ${(err as Error).message}`;
    return { status, report };
  } finally {
    emitObserver(ctx.observer, {
      phase: "end",
      invocationId,
      parentInvocationId,
      agent: spec.name,
      elapsedMs: Date.now() - startedAt,
      status,
      usage: usageSnapshot(),
    });
  }
}

export interface RunAgentOptions {
  /** Resolve to {status, report} instead of the legacy report string. */
  structured?: boolean;
}

/** Run one child agent to completion; its final answer becomes the report. */
export function runAgent(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext,
  registry: Map<string, AgentSpec>,
  options: { structured: true },
): Promise<DelegateResult>;
export function runAgent(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext,
  registry: Map<string, AgentSpec>,
  options?: { structured?: false },
): Promise<string>;
export function runAgent(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext,
  registry: Map<string, AgentSpec>,
  options?: RunAgentOptions,
): Promise<string | DelegateResult>;
export async function runAgent(
  spec: AgentSpec,
  brief: string,
  ctx: OrchestrationContext,
  registry: Map<string, AgentSpec>,
  options: RunAgentOptions = {},
): Promise<string | DelegateResult> {
  const result = await runAgentResult(spec, brief, ctx, registry);
  return options.structured ? result : result.report;
}

// --- the delegate tool ---------------------------------------------------------
export interface DelegateToolOptions {
  /** Opt-in: run() resolves to {status, report} instead of the legacy string. */
  structuredResults?: boolean;
  /** Owning parent spec for delegateTo routing; inferred from ctx lineage if omitted. */
  owner?: AgentSpec;
}

/** Build delegate_task for one owner (root or any child) against a registry. */
export function makeDelegateTool(
  registry: Map<string, AgentSpec>,
  ctx: OrchestrationContext,
  options: DelegateToolOptions & { structuredResults: true },
): StructuredTool<DelegateResult>;
export function makeDelegateTool(
  registry: Map<string, AgentSpec>,
  ctx: OrchestrationContext,
  options?: DelegateToolOptions & { structuredResults?: false },
): Tool;
export function makeDelegateTool(
  registry: Map<string, AgentSpec>,
  ctx: OrchestrationContext,
  options?: DelegateToolOptions,
): Tool | StructuredTool<DelegateResult>;
export function makeDelegateTool(
  registry: Map<string, AgentSpec>,
  ctx: OrchestrationContext,
  options: DelegateToolOptions = {},
): Tool | StructuredTool<DelegateResult> {
  validateDelegateRoutes(registry);
  const owner = options.owner ?? (ctx.depth > 0 ? registry.get(ctx.lineage.at(-1) ?? "") : undefined);
  const names = eligibleDelegateTargets(registry, owner, ctx.lineage);
  const eligible = new Set(names);
  const safe = parallelSafeSubtrees(registry);
  const structured = options.structuredResults === true;

  const runDelegate = async (args: Record<string, unknown>, toolCtx?: ToolContext): Promise<DelegateResult> => {
    const name = String(args.agent ?? "");
    const spec = registry.get(name);
    const failed = (report: string): DelegateResult => ({ status: "failed", report });
    if (!spec) return failed(`Error: unknown agent '${name}'. Available: ${names.join(", ")}`);
    if (ctx.lineage.includes(name)) {
      return failed(`Error: delegation cycle — '${name}' is already in this chain (${ctx.lineage.join(" → ")}). Do the work yourself.`);
    }
    const childDepth = ctx.depth + 1;
    if (childDepth > ctx.limits.maxDepth) {
      return failed(`Error: delegation depth limit (${ctx.limits.maxDepth}) reached. Do the work yourself with your own tools.`);
    }
    if (!eligible.has(name)) {
      const ownerName = owner?.name ?? ctx.lineage.at(-1) ?? "root";
      return failed(
        `Error: delegation to '${name}' is not permitted for '${ownerName}'. ` +
          `Allowed agents: ${names.length ? names.join(", ") : "(none)"}.`,
      );
    }
    if (typeof args.task !== "string" || !args.task.trim()) {
      return failed("Error: 'task' must be a non-empty string.");
    }
    const brief = [
      `Task: ${args.task}`,
      typeof args.context === "string" && args.context ? `Context: ${args.context}` : null,
      typeof args.expected_output === "string" && args.expected_output ? `Expected output: ${args.expected_output}` : null,
    ]
      .filter(Boolean)
      .join("\n\n");
    const signal = ctx.signal && toolCtx?.signal && ctx.signal !== toolCtx.signal
      ? AbortSignal.any([ctx.signal, toolCtx.signal])
      : ctx.signal ?? toolCtx?.signal;
    const childCtx: OrchestrationContext = {
      ...ctx,
      depth: childDepth,
      lineage: [...ctx.lineage, name],
      signal,
      structuredResults: structured,
    };
    return await runAgentResult(spec, brief, childCtx, registry);
  };

  const common = {
    def: {
      name: "delegate_task",
      description:
        "Delegate a task to a specialist agent and receive its report. Available agents:\n" +
        (names.length
          ? names.map((n) => `- ${n}: ${registry.get(n)!.description}`).join("\n")
          : "(none — no eligible agents)") +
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
    canParallel: (args: Record<string, unknown>) => {
      const name = String(args.agent);
      return eligible.has(name) && safe.has(name);
    },
  };

  if (structured) {
    return {
      ...common,
      async run(args: Record<string, unknown>, toolCtx?: ToolContext): Promise<DelegateResult> {
        return runDelegate(args, toolCtx);
      },
    };
  }
  return {
    ...common,
    async run(args: Record<string, unknown>, toolCtx?: ToolContext): Promise<string> {
      return (await runDelegate(args, toolCtx)).report;
    },
  };
}
