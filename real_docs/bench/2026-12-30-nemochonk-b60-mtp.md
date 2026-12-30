# Benchmark NemoChonk-95B-A7B MTP (`layer 40`) + Reduced Draft Head 32K su Intel Arc Pro B60

- **Data**: 2026-12-30
- **Hardware**: Intel Arc Pro B60 (24 GB VRAM, `--sycl 0`), 25.9 GiB expert host in DDR4 RAM
- **Modello**: `NemoChonk-Nano-95B-A7B-balanced.gguf` + `NemoChonk-Nano-95B-A7B-mtp-balanced.gguf` (1.78 GB estratti con `rustico convert-nemochonk --mtp-only` in 10.3 s) + `draft-vocab-32k.json` (32.768 token)
- **Comando**: `rustico run --model ... --sycl 0 --ctx 2048 --chat --temp 0 -n 64 --adaptive-topk --spec mtp --drafter ... --draft-vocab ... --draft-max 2 --spec-force`

## Risultati misurati

- **Acceptance rate MTP**: **67.3%** (35/52 token accettati su 27 verification pass, **2.30 token/pass**, `70%` pos 1 / `59%` pos 2, 16/27 pass con 2/2 accettati) — perfettamente allineato al 67.1% di `Mistral5-Nano-Lean-NVFP4-DGX-Spark` grazie al fix `drafter-shortcut`.
- **Tempi per pass**:
  - Drafting (`k=2`, layer 40 + Reduced Draft Head 32K): **48.5 ms/pass** (incluso cold mmap da disco di 1.7 GB).
  - Verifica (`k+1=3` token sul target 95B): **94.8 ms/pass** (`31.6 ms/tok`).
  - Rollback: **0.03 s** totali (~1 ms/rollback).
- **Throughput decode**: **15.97 tok/s** (contro **33.87–34.80 tok/s** di `--adaptive-topk` plain sulla stessa B60).

## Diagnosi (perché su 1× B60 24 GB il plain `--adaptive-topk` resta più veloce)
- Con 512 expert totali di cui ~35% eseguiti su CPU in DDR4 RAM, verificare 3 token insieme attiva ~2.7–3× expert distinti in RAM → `verify(3 tok) = 94.8 ms ≈ 3.3×` un singolo step plain (`28.7 ms`), superando il guadagno `τ = 2.30` token/pass.
- Il supporto MTP resta pronto, corretto (`67.3%` acceptance) e redditizio su configurazioni dove tutti gli expert stanno in VRAM (es. GPU ≥ 48 GB o multi-GPU), mentre su **1× B60 24 GB** la configurazione ottimale resta `--adaptive-topk` senza `--spec-force` (**33.9–34.8 tok/s**).
