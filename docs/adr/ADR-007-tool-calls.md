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
## Update 2026-12-21 (M17, P1.1–P1.3)

The limits listed above are lifted in part; the decisions stay.

- **Dialects.** `toolcalls::ToolDialect` = `Qwen4`, `HermesJson` (`<tool_call>{…}</tool_call>`),
  `DeepSeek` (`<｜tool▁calls▁begin｜>…`, both the V3/R1 fenced form and the V3.1 form) and
  `Mistral` (`[TOOL_CALLS][…]`). `--tool-parser auto` (default) picks one from the markers in the
  chat template, then from `general.architecture`. All but Qwen4 share one block parser; a block
  whose body is not a valid call stays in `content`. The Qwen4 `<tool_call>` wrapper the template
  asks for is now removed from `content`.
- **`tool_choice`** is honoured: `none` hides the tools and parses nothing; `required` and a named
  function constrain the answer with a GBNF built from the dialect's syntax and the tool's
  `parameters` schema (400 if the name is unknown, if `tools` is missing, or if it clashes with
  `response_format`/`grammar`). `parallel_tool_calls: false` allows one call. With the Qwen4
  dialect the forced arguments are one JSON object inside `<function=…>`, not
  `<parameter=…>` blocks (no escaping to constrain).
- **Ids** are unique per call (`call_` + 24 hex), no longer `call_0`, so several turns never repeat
  one.
- **Messages** from agentic clients are adapted to the template (`messages.rs`): `developer`,
  text-part arrays, tool results of any shape, `reasoning`/`reasoning_content`.
- **Still open:** `function.arguments` is sent whole when the call closes, not as it is written
  (D-055: the native format cannot be turned into JSON before the end, and the clients targeted
  rebuild the call from fragments either way); `strict` with `tool_choice: auto` needs a grammar
  that starts at the first marker, which the engine does not have.
