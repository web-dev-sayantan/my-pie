export type WorkspaceAction =
  | { kind: "file"; requestedPath: string }
  | { kind: "command" }
  | { kind: "other" };

export type WorkspaceEffectUpdate =
  | {
      type: "tool_effect_intent";
      invocationId: string;
      tool: string;
      action: WorkspaceAction;
    }
  | {
      type: "tool_effect_result";
      invocationId: string;
      result: "returned" | "failed";
    };

export type WorkspaceEffectEvent = WorkspaceEffectUpdate & { turnId: string };

export interface WorkspaceEffect {
  invocationId: string;
  tool: string;
  action: WorkspaceAction;
  status: "confirmed" | "possible" | "uncertain";
}

export function summarizeWorkspaceEffects(
  events: Iterable<WorkspaceEffectEvent>,
  turnId: string,
): WorkspaceEffect[] {
  const effects = new Map<string, WorkspaceEffect>();
  for (const event of events) {
    if (event.turnId !== turnId) continue;
    if (event.type === "tool_effect_intent") {
      effects.set(event.invocationId, {
        invocationId: event.invocationId,
        tool: event.tool,
        action: event.action,
        status: "uncertain",
      });
    } else {
      const effect = effects.get(event.invocationId);
      if (!effect) continue;
      effect.status = effect.action.kind === "file" && event.result === "returned"
        ? "confirmed"
        : "possible";
    }
  }
  return [...effects.values()];
}
