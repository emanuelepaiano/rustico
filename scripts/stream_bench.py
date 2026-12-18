#!/usr/bin/env python3
"""Decode speed as a client sees it, measured the way B-Line publishes its numbers
(docs/piano-b-line.md, F0): streamed chat completions of up to 512 tokens, thinking off, greedy;
per reply tok/s = (completion tokens - 1) / (time from the first to the last content chunk);
the median over the prompts and the repeats. With --concurrency N, N copies of each prompt run at
once and the total is (sum of completion tokens) / (wall time from the first request to the last
chunk).

Works against any OpenAI-compatible server (rustico serve, llama-server, B-Line):

    python3 scripts/stream_bench.py --url http://127.0.0.1:8181 --runs 3
    python3 scripts/stream_bench.py --concurrency 4 --json out.json
"""
import argparse, json, statistics, threading, time, urllib.request

# One code prompt and three prose prompts, as in B-Line issue #6 (their own texts are not public).
PROMPTS = {
    "code": "Write a Python module that implements an LRU cache class with get, put and resize "
            "methods, full type hints, docstrings and a set of unittest tests.",
    "essay1": "Write an essay about the history of the printing press and its effect on Europe.",
    "essay2": "Write an essay about how bridges are designed to survive earthquakes and wind.",
    "essay3": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
}


def stream(url, model, prompt, max_tokens, key):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "enable_thinking": False,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    t0 = time.time()
    first = last = None
    chunks, usage = 0, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    now = time.time()
                    first = first or now
                    last = now
                    chunks += 1
    n = usage["completion_tokens"] if usage else chunks
    tps = (n - 1) / (last - first) if first and last and last > first and n > 1 else float("nan")
    return {"tokens": n, "tok_s": tps, "ttft_s": (first or t0) - t0, "start": t0, "end": last or t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8181")
    ap.add_argument("--model", default="rustico")
    ap.add_argument("--key", help="Bearer key, if the server wants one")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--runs", type=int, default=3, help="repeats of every prompt")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--json", help="write every measurement here")
    a = ap.parse_args()

    stream(a.url, a.model, "Hi", 8, a.key)  # warm-up
    rows = []
    for run in range(a.runs):
        for name, p in PROMPTS.items():
            res = [None] * a.concurrency

            def one(i):
                res[i] = stream(a.url, a.model, p, a.max_tokens, a.key)

            th = [threading.Thread(target=one, args=(i,)) for i in range(a.concurrency)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            total = sum(r["tokens"] for r in res) / (max(r["end"] for r in res) - min(r["start"] for r in res))
            row = {"prompt": name, "run": run, "per_user_tok_s": statistics.median(r["tok_s"] for r in res),
                   "total_tok_s": total, "tokens": [r["tokens"] for r in res],
                   "ttft_s": statistics.median(r["ttft_s"] for r in res)}
            rows.append(row)
            print(f"{name:7} run {run}: {row['per_user_tok_s']:7.1f} tok/s per user, "
                  f"{total:7.1f} total, {row['tokens']} tokens, ttft {row['ttft_s']:.2f} s", flush=True)
    med = statistics.median(r["per_user_tok_s"] for r in rows)
    tot = statistics.median(r["total_tok_s"] for r in rows)
    print(f"\nmedian over {len(rows)} replies: {med:.1f} tok/s per user, {tot:.1f} tok/s total "
          f"(concurrency {a.concurrency})")
    for name in PROMPTS:
        v = [r["per_user_tok_s"] for r in rows if r["prompt"] == name]
        print(f"  {name:7} {statistics.median(v):7.1f} (min {min(v):.1f}, max {max(v):.1f})")
    if a.json:
        json.dump({"concurrency": a.concurrency, "median_tok_s": med, "median_total_tok_s": tot,
                   "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
