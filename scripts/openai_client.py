#!/usr/bin/env python3
"""Compatibility test of `rustico serve` with the official OpenAI Python client (M5).

    rustico serve --model … --port 8181 [--api-key KEY] &
    uv run --no-project --with openai scripts/openai_client.py \
        --url http://127.0.0.1:8181/v1 [--api-key KEY]
    # (or `pip install openai` in a virtualenv, then run the script)

Checks: models.list, chat.completions (plain and streamed, with usage), completions (plain and
streamed), stop sequences, max_tokens with finish_reason "length", the priority extension through
extra_body, and that a wrong key is refused when the server has one. Exits non-zero on the first
failure.
"""

import argparse
import sys

try:
    import openai
except ImportError:
    sys.exit("needs the official client: pip install openai")


def check(cond, what):
    if not cond:
        raise SystemExit(f"FAIL: {what}")
    print(f"ok   {what}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8181/v1")
    ap.add_argument("--api-key", default="none")
    a = ap.parse_args()
    c = openai.OpenAI(base_url=a.url, api_key=a.api_key, max_retries=0, timeout=600)
    print(f"openai {openai.__version__}")

    models = c.models.list().data
    check(len(models) >= 1 and models[0].id, f"models.list: {[m.id for m in models]}")
    model = models[0].id

    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
    nothink = {"chat_template_kwargs": {"enable_thinking": False}}
    r = c.chat.completions.create(model=model, messages=msgs, max_tokens=16, temperature=0,
                                  extra_body=nothink)
    text = r.choices[0].message.content or ""
    check("paris" in text.lower(), f"chat.completions: {text!r}")
    check(r.choices[0].message.role == "assistant", "chat: role assistant")
    check(r.usage and r.usage.completion_tokens > 0 and r.usage.prompt_tokens > 0,
          f"chat: usage {r.usage}")

    parts, finish, usage = [], None, None
    stream = c.chat.completions.create(model=model, messages=msgs, max_tokens=16, temperature=0,
                                       stream=True, stream_options={"include_usage": True},
                                       extra_body=nothink)
    for ch in stream:
        if ch.usage:
            usage = ch.usage
        for choice in ch.choices:
            parts.append(choice.delta.content or "")
            finish = choice.finish_reason or finish
    streamed = "".join(parts)
    check(streamed == text, f"chat stream equals the plain answer (greedy): {streamed!r}")
    check(finish in ("stop", "length"), f"chat stream finish_reason {finish}")
    check(usage is not None and usage.completion_tokens > 0, f"chat stream usage {usage}")

    r = c.completions.create(model=model, prompt="1, 2, 3, 4,", max_tokens=8, temperature=0)
    check(r.choices[0].text.strip().startswith("5"), f"completions: {r.choices[0].text!r}")
    check(r.choices[0].finish_reason == "length", f"completions finish_reason length")

    r = c.completions.create(model=model, prompt="1, 2, 3, 4,", max_tokens=32, temperature=0,
                             stop=[" 7"])
    check(" 7" not in r.choices[0].text and r.choices[0].finish_reason == "stop",
          f"completions stop: {r.choices[0].text!r}")

    text = "".join(ch.choices[0].text for ch in c.completions.create(
        model=model, prompt="1, 2, 3, 4,", max_tokens=8, temperature=0, stream=True)
        if ch.choices)
    check(text.strip().startswith("5"), f"completions stream: {text!r}")

    r = c.chat.completions.create(model=model, messages=msgs, max_tokens=4, temperature=0,
                                  extra_body={**nothink, "priority": 5})
    check(r.choices[0].message.content is not None, "chat with priority (extra_body)")

    if a.api_key != "none":
        bad = openai.OpenAI(base_url=a.url, api_key="wrong", max_retries=0)
        try:
            bad.models.list()
            check(False, "a wrong key is refused")
        except openai.AuthenticationError:
            check(True, "a wrong key is refused (401)")
    print("all checks passed")


if __name__ == "__main__":
    main()
