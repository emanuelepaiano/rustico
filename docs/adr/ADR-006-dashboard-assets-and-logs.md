# ADR-006 — Dashboard v2: embedded files, log capture, request registry

*[Italiano](ADR-006-dashboard-assets-and-logs.it.md) · English*

- Status: **accepted** (2026-12-16), implements M16a–M16d
- References: APP.md §8.3, AGENTS.md §10 (no mandatory Node build step), MILESTONES M16

## Decisions

1. **Assets.** The UI lives in `web/` as plain HTML, CSS and native ES modules (no bundler, no
   framework, no external requests). `crates/rustico-server/src/ui.rs` embeds each file with
   `include_str!` from one table; `serve --ui-dir web` serves from disk instead. `rust-embed`
   (APP.md §11) was **not** needed: a fixed list of ~10 files does not justify a new dependency;
   a unit test fails if a module imports a file that is not in the table, and another keeps the
   total under 300 KiB.
2. **Logs.** The engine, the backends and the C++ runtimes write to stderr (132 `eprintln!`,
   only 2 `tracing` calls and no subscriber), so a `tracing` layer would see almost nothing.
   `logs::install` points fd 2 at a pipe; a thread copies every chunk to the original stderr and
   splits lines into a ring buffer (`--log-lines`, default 5000, 2 MiB at most). Level is guessed
   from the text (error/warn/info). Lines carry no request id, so per-request log filtering is not
   done. Exposed as `GET /api/logs` and an SSE `GET /api/logs/stream` that sends the history, then
   new lines (polled every 250 ms), resumable with `since=<seq>`.
3. **Requests.** `inflight::Registry` tracks running requests (id, state, tokens, TTFT) and the
   cancel flag of the scheduler request; `POST /api/requests/{id}/cancel` sets it (a thinking-budget
   restart hands the new flag over). With `--capture-requests N` the last N finished requests keep
   their prompt text, sampler parameters and answer (256 KiB each at most), **in memory only**; it is
   off by default and the texts never go to the log.
4. **Auth.** All `/api/*` endpoints are behind `--api-key`; the files under `/ui/` are public. SSE is
   read with `fetch` (EventSource cannot send the Authorization header), so the key is never in a URL.

## Consequences

- The stderr redirect is process-wide and Unix-only (a stub exists elsewhere); a panic message still
  reaches the terminal because the thread tees to the original descriptor.
- The ring keeps a copy of everything printed: memory is bounded by `--log-lines` and 2 MiB.
- Slot state is published by the scheduler in `Telemetry::slots` (added in M16e) and served by `GET /slots`.
- Throttling comes from `/sys` and `nvidia-smi` (a sampler thread, 2 s): other GPU vendors show no GPU sensors.
