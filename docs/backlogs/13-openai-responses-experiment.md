# 13. Evaluate a native OpenAI Responses adapter

Depends on [03. Coding task evals](03-coding-task-evals.md). This ticket is an experiment.

## Question

Does a native Responses adapter that carries opaque provider reasoning items across tool calls improve task success or cache reuse compared with My Pie's current Chat Completions adapter?

## Acceptance criteria

- Add an opt-in adapter experiment behind the existing provider interface. Preserve provider-specific continuation data through tool exchanges and session resume, and keep it scoped to the provider path that understands it.
- Test streaming, cancellation, tool result pairing, and history portability with offline fixtures. Verify context compaction and cache accounting through both paths.
- Compare task success, latency, cache reads, and token use on the same fixtures and comparable model settings. Document run count, any unmatched settings, and whether the results justify adopting the adapter.

References [Current OpenAI path](../../src/providers/registry.ts), [Provider interface](../../src/types.ts), [Codex model request construction](https://openai.com/index/unrolling-the-codex-agent-loop/).
