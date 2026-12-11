import { randomUUID } from "node:crypto";
import { formatToolOutputText, type ToolOutput } from "./types.js";

export const MAX_CAPTURED_TOOL_OUTPUT_BYTES = 128 * 1024;
export const MAX_CAPTURED_TOOL_OUTPUTS_PER_SESSION = 128;
export const TOOL_OUTPUT_PATH_PREFIX = "tool-output:";

export function toolOutputRefFromPath(filePath: string): string | undefined {
  if (!filePath.startsWith(TOOL_OUTPUT_PATH_PREFIX)) return;
  const ref = filePath.slice(TOOL_OUTPUT_PATH_PREFIX.length);
  if (/^out_[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(ref)) return ref;
}

export interface CapturedToolOutput {
  ref: string;
  output: ToolOutput;
  /** Whether the archive had to reduce the result to fit its byte limit. */
  truncated: boolean;
}

export function captureToolOutput(output: ToolOutput): CapturedToolOutput {
  const ref = `out_${randomUUID()}`;
  if (Buffer.byteLength(JSON.stringify(output)) <= MAX_CAPTURED_TOOL_OUTPUT_BYTES) {
    return { ref, output, truncated: false };
  }

  // Large text and multimodal results retain a text preview. JSON string
  // escaping can use up to six bytes per character, so reserve that space.
  const text = formatToolOutputText(output);
  const preview = text.slice(0, Math.floor((MAX_CAPTURED_TOOL_OUTPUT_BYTES - 2) / 6));
  return { ref, output: preview, truncated: true };
}

export function formatToolReplayPreview(output: ToolOutput): string {
  const text = formatToolOutputText(output);
  const maxChars = 2_048;
  return text.length <= maxChars
    ? text
    : `${text.slice(0, maxChars)}\n[preview clipped; use the captured output reference]`;
}
