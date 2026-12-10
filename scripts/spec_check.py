#!/usr/bin/env python3
"""Speculative decoding check against `rustico serve` (M7): greedy completions of repetitive
prompts (code, a list, a quote), tok/s and the texts, to compare a server with `--spec ngram`
against one without (`--compare a.json b.json` prints where the outputs first differ).

    python3 scripts/spec_check.py --url http://127.0.0.1:8181 --dump out.json
"""
import argparse, json, sys, time, urllib.request

CODE = '''def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def fact(n):
    if n < 2:
        return 1
    return n * fact(n - 1)

def power(a, n):
    if n == 0:
        return 1
    return a * power(a, n - 1)

def gcd(a, b):
    if b == 0:
        return a
    return gcd(b, a % b)

def'''
LIST = "Items:\n" + "".join(f"{i}. apple, banana, cherry, date\n" for i in range(1, 9)) + "9."
PROMPTS = {"code": CODE, "list": LIST,
           "prose": "Write a short paragraph about the history of the printing press."}

def complete(url, prompt, n):
    body = json.dumps({"prompt": prompt, "max_tokens": n, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.load(r)
    return time.time() - t, j["choices"][0]["text"], j["usage"]["completion_tokens"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8181")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--dump")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(p)) for p in a.compare)
        for k in x:
            i = next((i for i, (p, q) in enumerate(zip(x[k], y[k])) if p != q), None)
            same = x[k] == y[k]
            print(f"{k:6}: {'identical' if same else f'differs from char {i} of {len(x[k])}'}")
        sys.exit(0)
    out = {}
    for name, p in PROMPTS.items():
        complete(a.url, p, 4)  # warm the experts
        dt, text, n = complete(a.url, p, a.n)
        print(f"{name:6}: {n} tokens in {dt:6.2f} s = {n/dt:5.1f} tok/s")
        out[name] = text
    if a.dump:
        json.dump(out, open(a.dump, "w"))

main()
