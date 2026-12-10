#!/usr/bin/env python3
"""Prefix cache check against `rustico serve` (M6).

    rustico serve --model … --port 8181 --ctx 16384 --prefix-cache-ram 2G &
    python3 scripts/prefix_cache_check.py --url http://127.0.0.1:8181 [--dump out.json]

Sends a long shared prefix with three different tails (greedy). Prints the time of each request
and the generated text; with --dump the texts are saved, so a run with the cache and one without
can be compared (`--compare a.json b.json`): they must be identical.
"""
import argparse, json, sys, time, urllib.request

def complete(url, prompt, n=24):
    body = json.dumps({"prompt": prompt, "max_tokens": n, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.load(r)
    u = dict(j.get("usage", {}))
    u["cache_n"] = j.get("timings", {}).get("cache_n")
    return time.time() - t, j["choices"][0]["text"], u

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8181")
    ap.add_argument("--dump")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--words", type=int, default=400)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(p)) for p in a.compare)
        sys.exit(0 if x == y else "FAIL: outputs differ")
    words = ("the quick brown fox jumps over the lazy dog near river bank number %d. " % i for i in range(a.words))
    prefix = "".join(words)
    tails = ["Question: what jumps?\nAnswer:", "Question: how many numbers were there?\nAnswer:", "Question: what jumps?\nAnswer:"]
    out = []
    for i, tail in enumerate(tails):
        dt, text, usage = complete(a.url, prefix + tail)
        print(f"request {i}: {dt:6.2f} s  prompt_tokens={usage.get('prompt_tokens')} cached={usage.get('cache_n')}  {text!r}")
        out.append(text)
    if a.dump:
        json.dump(out, open(a.dump, "w"))

main()
