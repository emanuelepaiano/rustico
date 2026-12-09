#!/usr/bin/env python3
"""Deterministic tokenizer test corpus: hand-picked cases, repository text and random strings.
Usage: gen_corpus.py <out corpus.bin>   (records: u32 little-endian length + utf-8 bytes)"""
import os
import random
import struct
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

cases = [
    "", " ", "  ", "\n", "\r\n", "\t", "a", "Hello world", "Hello, world!", " leading space",
    "trailing space ", "trailing spaces   ", "x  y", "x   y", "a\n\nb", "a \n b", "a\r\n\r\nb",
    "I'm you're we've they'll he'd it's can't", "I'M YOU'RE WE'VE THEY'LL HE'D IT'S", "'s 's' ''",
    "rock'n'roll", "l'amico dell'uomo, quest'anno", "2024-12-09 12:34:56.789", "3.14159265358979",
    "1234567890 000 0x1F 1e-6 −5 ½ ² ٣ 四", "$100.00, €50 e ¥3000", "a+b=c; (x*y)/z <= 10 && !flag",
    "Perché però così è già più bello? Città, università, caffè.",
    "Ünïcödé façade naïve coöperate résumé", "café été ñ",
    "Привет, мир! Как дела?", "Γειά σου Κόσμε", "שלום עולם", "مرحبا بالعالم، كيف حالك؟",
    "नमस्ते दुनिया, आप कैसे हैं?", "สวัสดีชาวโลก", "안녕하세요 세계", "你好，世界！今天天气很好。",
    "こんにちは世界、カタカナとひらがな。", "混合 mixed 文字 text 123",
    "😀😃😄 emoji 👍🏽 👨‍👩‍👧‍👦 🇮🇹 ❤️", "zero​width‌join‍ner", "nbsp here　ideo em",
    "tabs\tand\tnewlines\nmixed \t \n end", "\u0085next line line sep para",
    "<|im_start|>user\nCiao!<|im_end|>\n<|im_start|>assistant\n", "<|endoftext|>", "<|im_start|><|im_end|>",
    "<think>\nreasoning\n</think>\n\nanswer", "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
    "<|im_start|>system\nYou are helpful.<|im_end|>", "text<|im_end|>text<|im_end|>",
    "fn main() {\n    println!(\"Hello, {}!\", name);\n}\n",
    "def f(x):\n\tif x > 0:\n\t\treturn x ** 2\n\treturn None\n",
    "    indented four\n        eight\n", "{\"key\": [1, 2, 3], \"nested\": {\"a\": null}}",
    "<html><body class=\"x\">&amp; &lt;tag&gt;</body></html>", "https://example.com/path?q=1&r=two#frag",
    "SELECT * FROM t WHERE a = 'x' AND b IS NOT NULL;", "!!!???...,,,;;;:::", "-- --- ----- ========",
    "a" * 300, "ab " * 100, " " * 50, "\n" * 20, "!" * 64, "1" * 40, "é" * 50, "😀" * 30,
    "\x00\x01\x02 control chars \x7f", "� replacement ￿ noncharacter", "\U0001F600\U00010000\U0010FFFD",
]

# Repository text: Italian documentation and Rust code, in chunks.
for rel, step in [("APP.md", 1500), ("crates/rustico-quant/src/lib.rs", 1200)]:
    try:
        t = open(os.path.join(ROOT, rel), encoding="utf-8").read()[:12000]
    except OSError:
        continue
    cases += [t[i:i + step] for i in range(0, len(t), step)]

# Random strings from mixed pools (fixed seed): exercises every branch of the pre-tokenizer.
pools = [
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " ", "  \t", "\n\r",
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", "'sStTmMdDrReEvVlL", "àèéìòùÀÉçñßøåæœ",
    "̧̀́̂̈िे्ัิ", "你好世界中文字符测试", "ひらがなカタカナ",
    "😀👍🏽❤️🇮🇹✨", "  　​‍\u0085", "ابتثجحخ", "नमस्ते", "αβγδΩ", "٣٤½²",
    "<|im_start|>", "<|im_end|>", "<think>", "</think>",
]
rng = random.Random(20261209)
for _ in range(1500):
    n = rng.randint(1, 40)
    cases.append("".join(rng.choice(rng.choice(pools)) for _ in range(n)))

with open(sys.argv[1], "wb") as f:
    for c in cases:
        b = c.encode("utf-8")
        f.write(struct.pack("<I", len(b)) + b)
print(f"{len(cases)} records", file=sys.stderr)
