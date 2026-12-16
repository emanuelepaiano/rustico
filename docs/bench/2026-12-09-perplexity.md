# 2026-12-09 — Perplexity on wikitext-2: CPU reference against llama.cpp

*[Italiano](2026-12-09-perplexity.it.md) · English*

Model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. Text: `wikitext-2-raw/wiki.test.raw` (from
`huggingface.co/datasets/ggml-org/ci`, `wikitext-2-raw-v1.zip`; file sha256
`173c87a5…e7dd08`), kept in `~/.cache/rustico/data/`. Tokenization of the whole file
(297 193 tokens) identical to `llama-tokenize`.

`llama-perplexity` method: blocks of `c` tokens from an empty context, scoring on the second half
(`c/2 − 1` tokens per block), PPL = exp(mean NLL), "±" = standard error × PPL.

```bash
llama-perplexity -m $M -f wiki.test.raw -c 512 --chunks 4 -b 512 -ngl 0 -ctk f32 -ctv f32 -fa off -t 16   # CPU
llama-perplexity -m $M -f wiki.test.raw -c 512 --chunks 4 -b 512 -ngl 999 -ot exps=CPU -t 16             # CUDA
rustico perplexity --model $M -f wiki.test.raw -c 512 --chunks 4                                          # reference
```

| configuration | tokens evaluated | llama.cpp CPU | llama.cpp CUDA | rustico (CPU reference) |
|---|---:|---:|---:|---:|
| `-c 512 --chunks 4` | 1020 | 5.6537 ± 0.450 | 5.6742 (+0.36%) | **5.6346 (−0.34%)** |
| `-c 128 --chunks 4` | 252 | 5.4914 ± 0.793 | 5.4229 (−1.25%) | **5.4520 (−0.72%)** |

Per-block trend at 512: llama.cpp CPU `[1]3.6834,[2]4.8986,[3]5.4632,[4]5.6537`;
rustico `[1]3.6775,[2]4.9236,[3]5.4667,[4]5.6346`.

The APP.md §10 criterion (±1% from llama.cpp) is met in both configurations. Reference run times:
2247 s at 512×4 (4 blocks in parallel, 4 threads each); 558 s at 128×4 (golden
`golden_perplexity`). llama.cpp CPU: 33 s at 512×4.
