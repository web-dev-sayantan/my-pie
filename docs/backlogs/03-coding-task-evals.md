# 03. Build a coding task evaluation baseline

Depends on [02. One-shot JSONL CLI](02-one-shot-jsonl-cli.md).

## Problem

The offline verification suite tests harness contracts. We also need to measure whether a model using the harness completes coding tasks correctly and at what cost.

## Acceptance criteria

- Add a small fixture suite covering a bug fix, a change spanning several files, and a task that depends on running verification. Each trial starts in a fresh workspace and exercises the one-shot CLI.
- Grade the resulting files and test commands with checks outside the workspace under evaluation. Record task identity, provider and model, outcome, elapsed time, and available token and cache counts. Report usage gaps explicitly.
- Include a deterministic smoke run for the grader. Live runs are opt-in and use disposable, isolated execution environments. Document how to reproduce a baseline with the same fixtures and settings.

References [Offline verification](../../src/verify.ts), [Anthropic agent evaluations](https://www.anthropic.com/research/demystifying-evals-for-ai-agents).
