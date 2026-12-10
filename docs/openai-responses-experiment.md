# Native OpenAI Responses experiment

The opt-in `openai-responses` provider uses stateless requests and carries encrypted reasoning items across function exchanges. Put `openai-responses` in a custom model catalog, and select it with `PROVIDER=openai-responses`, `MODEL`, and the normal `OPENAI_API_KEY`. The bundled catalog and default provider selection are unchanged. [OpenAI conversation state guide](https://developers.openai.com/api/docs/guides/conversation-state)

Canonical messages remain the portable conversation history. The adapter saves the native output items in the checkpoint and reuses them only when the preceding wire prefix, tools, instructions, model, endpoint, and credential match. Compaction can invalidate later items when it changes earlier tool results. Those turns translate back from canonical history. The public assistant event omits the continuation metadata. [OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning?api-mode=responses)

## Comparison

`pnpm eval --compare` runs one trial per protocol on each of the three coding fixtures. On the offline run both protocols passed all three tasks. The fixtures exercise streaming, tool result pairing, token counts, and an absent-usage case. The cache fixture reports 40 input cache-read tokens in both paths. Completion times measure local CLI startup and scripted execution.

Run a live comparison with the Docker image described in the [evaluation guide](07-coding-task-evals.md). Use a relay reachable from the container that can send both endpoints to the same model. Keep upstream credentials in the relay.

```sh
OPENAI_BASE_URL=http://host.docker.internal:8080/v1 MODEL='your-shared-model-id' \
  pnpm eval --compare --live my-pie-eval
```

Use the same image, model, and fixture set across repetitions. The adapters set the same numeric output cap through each API's control. Provider defaults and the accounting of reasoning tokens can differ, so record relay and model settings alongside the JSONL report. The live comparison remains pending. Keep the adapter opt-in until repeated model runs show what the extra continuation state buys.
