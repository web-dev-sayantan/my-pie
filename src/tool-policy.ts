import type {
  ToolContext,
  ToolDefinition,
  ToolOutput,
  ToolPolicy,
  ToolResult,
} from "./types.js";
import type { WorkspaceAction, WorkspaceEffectUpdate } from "./workspace-effects.js";

export const defaultToolPolicy: ToolPolicy = { mode: "workspace-write" };

function parseInput(tool: ToolDefinition<any>, input: unknown): unknown {
  const parsed = tool.inputSchema.safeParse(input);
  if (!parsed.success) {
    throw new Error(`Invalid arguments for "${tool.name}": ${parsed.error.message}`);
  }
  return parsed.data;
}

function toolFailure(name: string, error: unknown, signal?: AbortSignal) {
  signal?.throwIfAborted();
  if (error instanceof Error && (error.name === "AbortError" || error.name === "APIUserAbortError")) {
    throw error;
  }
  const message = error instanceof Error ? error.message : String(error);
  return { output: `Error executing "${name}": ${message}`, isError: true };
}

/** Resolve the actual capability and dispatch it through one authorization check. */
export async function dispatchToolCall(
  exposedTool: ToolDefinition<any>,
  input: unknown,
  context: ToolContext,
  policy: ToolPolicy,
  observer?: {
    invocationId: string;
    record: (effect: WorkspaceEffectUpdate) => void;
  },
): Promise<Omit<ToolResult, "toolCallId" | "name">> {
  const { signal, cwd, sessionId } = context;
  let name = exposedTool.name;
  let execute: () => ToolOutput | Promise<ToolOutput>;
  let action: WorkspaceAction | undefined;
  try {
    signal?.throwIfAborted();
    const exposedInput = parseInput(exposedTool, input);
    const resolved = exposedTool.resolve?.(exposedInput);
    const tool = resolved?.tool ?? exposedTool;
    if (!tool.execute) throw new Error("Tool route did not resolve to an executor.");
    name = tool.name;
    const validatedInput = resolved ? parseInput(tool, resolved.input) : exposedInput;
    signal?.throwIfAborted();

    let reason: string | undefined;
    const sandboxedShell = policy.shellSandbox === "required" && tool.access === "shell" && tool.sandboxedShell;
    if (policy.mode === "read-only" && tool.access !== "read" && !sandboxedShell) {
      reason = "This session permits read-only tools.";
    } else if (policy.shellSandbox === "required" && tool.access === "shell" && !sandboxedShell) {
      reason = "This session requires an OS sandbox for shell commands.";
    } else {
      reason = policy.authorize?.({ toolName: tool.name, access: tool.access, input: validatedInput, cwd, sessionId });
    }
    signal?.throwIfAborted();
    if (reason !== undefined) {
      return {
        output: `Tool "${tool.name}" denied by ${policy.mode} policy: ${reason}`,
        isError: true,
        denial: { code: "tool_policy_denied", toolName: tool.name, mode: policy.mode, reason },
      };
    }

    const executor = tool.execute;
    execute = () => executor.call(tool, validatedInput, context);
    if (observer && tool.access !== "read") {
      action = tool.fileEffectPath
        ? { kind: "file", requestedPath: tool.fileEffectPath(validatedInput) }
        : { kind: tool.access === "shell" ? "command" : "other" };
    }
  } catch (error) {
    return toolFailure(name, error, signal);
  }

  if (action && observer) {
    observer.record({ type: "tool_effect_intent", invocationId: observer.invocationId, tool: name, action });
  }
  signal?.throwIfAborted();
  let output: ToolOutput;
  try {
    output = await execute();
  } catch (error) {
    if (action && observer) {
      observer.record({ type: "tool_effect_result", invocationId: observer.invocationId, result: "failed" });
    }
    return toolFailure(name, error, signal);
  }
  if (action && observer) {
    observer.record({ type: "tool_effect_result", invocationId: observer.invocationId, result: "returned" });
  }
  signal?.throwIfAborted();
  return { output, isError: false };
}
