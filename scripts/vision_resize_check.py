#!/usr/bin/env python3
"""The bicubic resize of rustico-vision against Pillow (llama.cpp's mtmd derives from it): must be byte-identical.

    cargo build --release -p rustico-vision --example resize
    uv run --no-project --with pillow python scripts/vision_resize_check.py
"""
import random, subprocess, tempfile, os
from PIL import Image

random.seed(1)
im = Image.new("RGB", (301, 223))
px = im.load()
for y in range(223):
    for x in range(301):
        px[x, y] = ((x * 7 + y * 3) % 256, (x * y) % 256, random.randint(0, 255))
d = tempfile.mkdtemp()
src, out = os.path.join(d, "t.png"), os.path.join(d, "o.rgb")
im.save(src)
bad = 0
for w, h in [(512, 384), (160, 96), (301, 128), (96, 223), (640, 480)]:
    subprocess.check_call(["./target/release/examples/resize", src, str(w), str(h), out])
    ref = im.resize((w, h), Image.BICUBIC).tobytes()
    got = open(out, "rb").read()
    diff = sum(1 for a, b in zip(ref, got) if a != b) + abs(len(ref) - len(got))
    print(f"{w}x{h}: {'identical' if diff == 0 else str(diff) + ' bytes differ'}")
    bad += diff != 0
raise SystemExit(1 if bad else 0)
