import { fixtures } from "./fixtures.js";

// Exercise both real adapters through the CLI without provider access.
const fixture = fixtures.find(({ id }) => id === process.env.MY_PIE_EVAL_FIXTURE);
if (!fixture) throw new Error("Missing evaluation fixture for mock provider.");

let call = 0;
globalThis.fetch = async (url, init) => {
  const body = JSON.parse(String(init?.body));
  const responses = new URL(String(url)).pathname.endsWith("/responses");
  const messages = responses ? body.input : body.messages;
  if (messages.some((message: { role?: string; content?: string; type?: string; output?: string }) =>
    (message.role === "tool" && typeof message.content === "string" && message.content.startsWith("Error")) ||
    (message.type === "function_call_output" && typeof message.output === "string" && message.output.startsWith("Error")),
  )) {
    throw new Error("Evaluation fixture tool call failed.");
  }
  const edits = Object.entries(fixture.expectedEdits);
  const toolCall = call === 0
    ? edits.map(([path, content]) => ({ name: "write_file", input: { path, content } }))
    : call === 1 && fixture.verificationCommand
      ? [{ name: "bash", input: { command: fixture.verificationCommand } }]
      : [];
  const reply = "Fixture completed.";
  const headers = { "content-type": "text/event-stream" };
  const cacheRead = body.model === "eval-fixture" && fixture.id === "case-insensitive-users"
    ? { cached_tokens: 20 }
    : undefined;
  if (responses) {
    if (call > 0 && !body.input.some((item: { encrypted_content?: string }) =>
      item.encrypted_content === "fixture-reasoning-0",
    )) {
      throw new Error("Expected the Responses adapter to replay the first reasoning item.");
    }
    const reasoning = { type: "reasoning", id: `rs_${call}`, summary: [], encrypted_content: `fixture-reasoning-${call}` };
    const output = toolCall.length ? toolCall.map(({ name, input }, index) => ({
      type: "function_call", call_id: `call_${call}_${index}`, name, arguments: JSON.stringify(input), status: "completed",
    })) : [{
      type: "message", id: `msg_${call}`, role: "assistant", status: "completed",
      content: [{ type: "output_text", text: reply, annotations: [] }],
    }];
    const usage = fixture.id === "clamp-boundaries" ? null : {
      input_tokens: 100, output_tokens: 10, input_tokens_details: cacheRead,
    };
    const frames = [
      ...(toolCall.length === 0 ? [{ type: "response.output_text.delta", delta: reply }] : []),
      { type: "response.output_item.done", output_index: 0, item: reasoning },
      { type: "response.completed", response: { status: "completed", output: [reasoning, ...output], usage } },
    ];
    call++;
    return new Response(frames.map((frame) => `event: ${frame.type}\ndata: ${JSON.stringify(frame)}\n\n`).join(""), { headers });
  }
  // Omit the usage packet in one fixture to exercise missing-data reporting.
  const usage = fixture.id === "clamp-boundaries"
    ? []
    : [{ choices: [], usage: { prompt_tokens: 100, completion_tokens: 10, prompt_tokens_details: cacheRead } }];
  const choices = [{
    index: 0,
    delta: toolCall.length > 0
      ? {
          tool_calls: toolCall.map(({ name, input }, index) => ({
            index,
            id: `call_${call}_${index}`,
            type: "function",
            function: { name, arguments: JSON.stringify(input) },
          })),
        }
      : { content: reply },
    finish_reason: toolCall.length > 0 ? "tool_calls" : "stop",
  }];
  call++;
  const chunks = [{ choices }, ...usage].map((chunk) => `data: ${JSON.stringify({
    id: "eval-fixture", object: "chat.completion.chunk", ...chunk,
  })}\n\n`);
  return new Response(chunks.join("") + "data: [DONE]\n\n", { headers });
};
