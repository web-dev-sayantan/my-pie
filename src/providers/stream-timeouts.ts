import type { LLMProvider } from "../types.js";

/** Keep SDK error classes inside the adapters and preserve the caller's abort reason. */
export function normalizeStreamTimeouts(
  SdkTimeoutError: abstract new (...args: never[]) => Error,
  streamTurn: LLMProvider["streamTurn"],
): LLMProvider["streamTurn"] {
  return async function* (request) {
    request.signal?.throwIfAborted();
    try {
      yield* streamTurn(request);
    } catch (error) {
      request.signal?.throwIfAborted();
      if (error instanceof SdkTimeoutError) {
        const timeout = new Error(error.message, { cause: error });
        timeout.name = "TimeoutError";
        throw timeout;
      }
      throw error;
    }
  };
}
