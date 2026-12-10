#!/usr/bin/env python3
"""Needle-in-a-haystack against a running `rustico serve` (OpenAI chat API).

The haystack is WikiText (the perplexity corpus) cut to the requested size in tokens; a sentence
with a secret passphrase is inserted at a given depth and the model is asked for it (greedy,
thinking off). Also samples the peak VRAM use with nvidia-smi while each request runs.

    rustico serve --model … --ctx 66560 --port 8181 &
    scripts/needle.py --url http://127.0.0.1:8181 --sizes 16384,32768,65536 --depths 0.1,0.5,0.9

Only the standard library is used.
"""

import argparse
import json
import subprocess
import threading
import time
import urllib.request

NEEDLE = "The secret passphrase for the archive is violet-otter-4721."
SECRET = "violet-otter-4721"
QUESTION = ("What is the secret passphrase for the archive mentioned in the text above? "
            "Answer with the passphrase only.")


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class VramPeak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(out.split()[0]))
            except Exception:
                pass
            self.stop.wait(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8181")
    ap.add_argument("--corpus", default="~/.cache/rustico/data/wikitext-2-raw/wiki.test.raw")
    ap.add_argument("--sizes", default="16384,32768,65536")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--json", help="append one JSON line per run to this file")
    a = ap.parse_args()

    import os
    text = open(os.path.expanduser(a.corpus), encoding="utf-8").read()
    ids = post(a.url + "/tokenize", {"content": text})["tokens"]
    print(f"corpus: {len(ids)} tokens")
    sizes = [int(s) for s in a.sizes.split(",")]
    depths = [float(d) for d in a.depths.split(",")]
    # room for the template, the question and the answer
    overhead = 200
    for size in sizes:
        n = size - overhead
        if n > len(ids):
            raise SystemExit(f"corpus too short for {size}")
        hay = post(a.url + "/detokenize", {"tokens": ids[:n]})["content"]
        for depth in depths:
            cut = int(len(hay) * depth)
            nl = hay.rfind("\n", 0, cut)
            cut = nl + 1 if nl > 0 else cut
            doc = hay[:cut] + "\n" + NEEDLE + "\n" + hay[cut:]
            body = {
                "messages": [{"role": "user", "content": doc + "\n\n" + QUESTION}],
                "max_tokens": 24,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            mon = VramPeak()
            mon.start()
            t0 = time.time()
            r = post(a.url + "/v1/chat/completions", body)
            wall = time.time() - t0
            mon.stop.set()
            mon.join()
            answer = r["choices"][0]["message"]["content"].strip()
            t = r["timings"]
            row = {
                "size": size,
                "depth": depth,
                "prompt_tokens": r["usage"]["prompt_tokens"],
                "found": SECRET in answer,
                "answer": answer,
                "prefill_tok_s": round(t["prompt_per_second"], 1),
                "decode_tok_s": round(t["predicted_per_second"], 1),
                "wall_s": round(wall, 1),
                "vram_peak_mib": mon.peak,
            }
            print(json.dumps(row), flush=True)
            if a.json:
                with open(a.json, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
