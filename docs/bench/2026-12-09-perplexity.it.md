# 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp

*Italiano · [English](2026-12-09-perplexity.md)*

Modello Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. Testo: `wikitext-2-raw/wiki.test.raw` (da
`huggingface.co/datasets/ggml-org/ci`, `wikitext-2-raw-v1.zip`; sha256 del file
`173c87a5…e7dd08`), tenuto in `~/.cache/rustico/data/`. Tokenizzazione dell'intero file
(297 193 token) identica a `llama-tokenize`.

Metodo di `llama-perplexity`: blocchi di `c` token da contesto vuoto, punteggio sulla seconda metà
(`c/2 − 1` token per blocco), PPL = exp(NLL media), "±" = errore standard × PPL.

```bash
llama-perplexity -m $M -f wiki.test.raw -c 512 --chunks 4 -b 512 -ngl 0 -ctk f32 -ctv f32 -fa off -t 16   # CPU
llama-perplexity -m $M -f wiki.test.raw -c 512 --chunks 4 -b 512 -ngl 999 -ot exps=CPU -t 16             # CUDA
rustico perplexity --model $M -f wiki.test.raw -c 512 --chunks 4                                          # riferimento
```

| configurazione | token valutati | llama.cpp CPU | llama.cpp CUDA | rustico (riferimento CPU) |
|---|---:|---:|---:|---:|
| `-c 512 --chunks 4` | 1020 | 5.6537 ± 0.450 | 5.6742 (+0.36%) | **5.6346 (−0.34%)** |
| `-c 128 --chunks 4` | 252 | 5.4914 ± 0.793 | 5.4229 (−1.25%) | **5.4520 (−0.72%)** |

Andamento per blocco a 512: llama.cpp CPU `[1]3.6834,[2]4.8986,[3]5.4632,[4]5.6537`;
rustico `[1]3.6775,[2]4.9236,[3]5.4667,[4]5.6346`.

Criterio APP.md §10 (±1% da llama.cpp) rispettato in entrambe le configurazioni. Tempi del
riferimento: 2247 s a 512×4 (4 blocchi in parallelo, 4 thread ciascuno); 558 s a 128×4 (golden
`golden_perplexity`). llama.cpp CPU: 33 s a 512×4.
