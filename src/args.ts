// Shared classification for tool-call argument strings (loop + wire replay).
export type ToolArgsInspection =
  | { kind: "object"; value: Record<string, unknown> }
  | { kind: "blank" }
  | { kind: "malformed"; message: string }
  | { kind: "non_object" };

/** One JSON-object test for loop parsing and toWire replay. */
export function inspectToolArgs(raw: unknown): ToolArgsInspection {
  if (typeof raw !== "string") return { kind: "non_object" };
  if (raw.trim().length === 0) return { kind: "blank" };
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return { kind: "malformed", message: (err as Error).message };
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return { kind: "non_object" };
  return { kind: "object", value: parsed as Record<string, unknown> };
}
