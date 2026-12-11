# Coding task evaluations

Run `pnpm eval` for an offline smoke baseline. Each task starts in a fresh directory and uses the one-shot CLI with a deterministic provider response. The grader runs its own assertions from outside the fixture directory. For the verification task it also checks for a successful `node --test price.test.mjs` call in the session events.

The fixtures exercise a boundary-condition bug, a change across two modules, and a bug fix with a test command. A trial passes when the turn completes, the independent assertions pass, and any requested verification command succeeds. The smoke baseline exercises the harness and grader. Its scripted edits and token counts do not measure a model.

Each output line records the fixture ID, selected provider and model, outcome, pass status, elapsed CLI time, and usage. Usage totals cover observed model iterations. A field with no reports has `tokens: null`. Compare `reportedIterations` to `totalIterations` before comparing token totals. Compaction summary requests are outside these iteration totals.

A startup failure, CLI timeout, or invalid or missing terminal record produces a failed trial with `trialError`. Valid usage records from partial output still count. If the image's default model could not be observed, `model` is `null`. The runner prints one record for each trial and exits with status 1 if any failed.

## Live runs

Build a Docker image from the same checkout using Node 26 and `pnpm install --frozen-lockfile`. Include `src/`, `package.json`, `pnpm-lock.yaml`, `pnpm-workspace.yaml`, and `models.json`, set the checkout as the image working directory, and use an image with no custom entrypoint. Keep `.env` and other local secrets out of the build context.

```bash
OMLX_BASE_URL=http://host.docker.internal:8000/v1 MODEL=Qwen3.6-35B-A3B-4bit \
  pnpm eval --live my-pie-eval
```

Set `OMLX_BASE_URL` to a credential-free oMLX endpoint reachable inside the container. Omit `MODEL` to use the image's catalog default. The runner mounts only the disposable fixture workspace for the coding run. Grading runs in a second container with the workspace mounted read-only and networking disabled. Pin the image, model configuration, and endpoint to reproduce a comparison.

Use `pnpm eval --compare` for the offline Chat Completions and Responses comparison. The [Responses experiment](openai-responses-experiment.md) documents the matching live configuration.
