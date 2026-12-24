# ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`

*[Italiano](ADR-007-tool-calls.it.md) · English*

- Status: **accepted** (2026-12-18), implements APP.md §8.1 (tools/function-calling via template)
- References: MILESTONES M1 (chat template with tools), `crates/rustico-server/src/toolcalls.rs`

## Context

APP.md §8.1 promised OpenAI-compatible `tools`/function-calling. The chat template renders the tools
into the prompt (done in M1) and the model answers with its native call syntax — for Qwen4, an
<function=NAME> block, the arguments, then </function> — but the server returned that syntax as plain
`content`: OpenAI clients saw no `tool_calls` and an agent harness could not act on the calls (the
executive-assistant eval smoke test failed on exactly this).

## Decisions

1. **Parse at the server boundary; do not touch model or template.** The native syntax is what the
   model was trained to emit and what the Qwen4 template documents. Forcing a JSON-only output mode
   would depend on template/model cooperation and would lose the reasoning text around the calls.
   `toolcalls::Parser` turns the syntax into the OpenAI shape: calls leave `content`, the prose
   around them stays, and `finish_reason` becomes `tool_calls`.
2. **Incremental, mirroring `reasoning::Splitter`.** `push` per generated piece, `finish` at the end
   of the stream; a partial tag at a chunk boundary is held back (`reasoning::partial_suffix`, now
   `pub(crate)`), and bytes are never dropped: an unclosed call at the end of the stream is emitted
   as literal text. Streaming emits `delta.tool_calls` chunks; non-streaming assembles
   `message.tool_calls`.
3. **OpenAI shape.** Each `tool_calls[]` entry carries a sequential id (`call_0`, `call_1`, … — the
   native syntax carries none), `type: "function"`, and `function.arguments` as a JSON object string (native parameter
   blocks converted; empty becomes `{}`). Parsing is enabled by the request carrying `tools`, and
   only for `Kind::Chat`; `/v1/completions` never parses.
4. **v1 limits (documented).** `tool_choice` is not honoured — calls are parsed whenever the request
   carries `tools`; native <parameter=NAME>value</parameter> blocks are converted to a JSON object string (JSON the model already wrote passes through); the first </function> closes a call
   (a nested one inside the arguments stays in the argument text).

## Consequences

- OpenAI clients and the agent eval get structured calls; the parser is ~290 lines with 8 unit
  tests and no new dependencies.
- The state machine is shaped by the Qwen4 syntax; another model's native syntax needs its own
  parser, though the hold-back logic is reusable as is.
- Malformed arguments reach the client as the model wrote them: harnesses must tolerate invalid JSON
  (the eval does).
- `tool_choice: "required"` and forced-call flows are the caller's responsibility — the
  prompt/template must induce the call; the server never enforces one.
- The dashboard playground shows tool calls as content text until M16c ("tool call come schede")
  lands.

## Update 2026-12-23

`tool_choice` is honoured, ids are unique over a conversation (they were `call_0…` in every answer), and history arguments that are not a JSON object no longer fail the request. The v1 limits above that say otherwise are superseded; the current behaviour is in `docs/GUIDA.md`.
