# ADR-004 — Secondo backend: Vulkan prima, ROCm dopo

*Italiano · [English](ADR-004-second-backend.md)*

- Stato: **accettata** (2026-12-11, confermata dall'utente)
- Riferimenti: APP.md O3 e §4.2, MILESTONES M11, ADR-002

## Contesto

M11 chiede un audit del trait `Backend`, due spike (ROCm/HIP e Vulkan) e una decisione sul secondo
backend. Strumenti disponibili in questa macchina: nvcc 13.2 e una GPU NVIDIA; **nessun** `hipcc`,
`hipify`, ROCm né GPU AMD; Vulkan sì (loader + driver Mesa) ma `glslc` no. Quindi: il Vulkan è stato
eseguito, il ROCm è solo analisi del codice.

## Audit del trait `Backend`

- Le firme pubbliche **non contengono tipi CUDA**: buffer, pesi preparati e stati sono tipi
  associati. `rustico-backend` e `rustico-model` non dipendono da `rustico-cuda`; solo
  `rustico-cli` (dietro la feature `cuda`) e `rustico-moe/plan.rs` (nei commenti e nelle formule di
  stima della memoria) nominano il backend CUDA.
- Il trait è **a grana grossa** (op per blocco: `delta_net`, `sparse_attention`, `moe_ffn`, `engram`,
  …, ≈ 40 metodi): un nuovo backend deve implementarle tutte, non solo matvec. Il lavoro vero è lì,
  non nella traduzione dei kernel base.
- Assunzioni nascoste nei kernel `.cu`, non nel trait: `RUSTICO_WARP = 32` e `__shfl_*_sync(0xffffffff…)`
  (24 punti: su AMD CDNA la wave è 64); `mma.sync.m16n8k16` in PTX inline in `mmq.cu` (s8) e
  `blocks.cu` (f16) — da riscrivere con MFMA/rocWMMA, o con `VK_KHR_cooperative_matrix`/dot-product;
  `cvt.f32.f16` in asm (in HIP basta `__half`); cuBLAS per le matmul dense.
- Il **planner di memoria** (`rustico-moe/plan.rs`) modella l'allocatore CUDA (pool, arena, riserva di
  contesto): per un altro backend va parametrizzato, non riscritto.
- Stream, eventi e memoria pinned non sono nel trait (ADR-002): il backend CUDA li gestisce da sé. Va
  bene finché il secondo backend può fare lo stesso; l'overlap copia/calcolo degli esperti resta
  specifico del backend.

## Spike

- **CPU-only**: `cargo build/test --workspace --no-default-features` verdi (nessun nvcc); aggiunto
  `.github/workflows/ci.yml` che lo esegue (non ancora provato su GitHub).
- **Vulkan** (`tools/vulkan-spike`, wgpu + shader WGSL): matvec `y = W x` con W nel layout GGUF Q8_0
  (blocchi da 34 byte, senza repacking), 4096×2048, riduzione in memoria condivisa (niente subgroup).
  Eseguito su Intel UHD (Vulkan): errore relativo max 1.7e-5 contro il riferimento f32. Prestazioni:
  1.7 GB/s di pesi — **non rappresentative** (letture a byte, 32 thread per riga, iGPU): il kernel
  dimostra la correttezza e la fattibilità, non la velocità.
- **ROCm/HIP**: non eseguito (niente toolchain né GPU AMD). Dall'audit: la traduzione meccanica
  (hipify) copre quasi tutto tranne i due punti `mma.sync` e l'assunzione warp = 32.

## Decisione

1. **Secondo backend: Vulkan**, perché gira su AMD, Intel e NVIDIA con un solo codice, ed è
   l'unico che ho potuto provare qui. Implementazione: shader scritti a mano (WGSL/GLSL→SPIR-V); `wgpu`
   va bene per prototipare, `ash` se servono controllo di memoria, code asincrone e pinned come in CUDA.
2. **ROCm/HIP** resta un'opzione per GPU AMD di fascia datacenter, quando ci sarà hardware su cui
   misurarlo; richiede di parametrizzare la dimensione della warp e riscrivere i due kernel `mma`.
3. Prima del secondo backend: parametrizzare `plan.rs` per backend e portare `RUSTICO_WARP` a
   costante di compilazione per backend.

## Conseguenze

- Un backend Vulkan completo è un progetto grande (≈ 40 op per blocco, kernel quantizzati per ~15
  tipi GGUF, cache esperti, KV paginata); la stima onesta è di una milestone intera, non di una voce.
- Il CPU-only in CI protegge il trait dalle derive CUDA-only nel resto del codice.
