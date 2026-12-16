# ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core

*Italiano · [English](ADR-001-stack.md)*

- Stato: accettata (2026-12-09)
- Riferimenti: PROGRESS.md D-001, APP.md §4, §11

## Contesto

`rustico` deve eseguire un MoE da 35B parametri (+20B Engram) su 6 GB di VRAM, con esperti in RAM
calcolati dalla CPU e una cache di esperti caldi in VRAM. Il guadagno rispetto a llama.cpp viene da
un controllo fine di: layout dei blocchi quantizzati GGUF (letti via mmap senza conversioni), stream
e eventi CUDA (sovrapposizione CPU/GPU per layer), allocazione VRAM pianificata, CUDA graphs.

## Decisione

1. **Rust stable**, workspace a crate separati (APP.md §4.1).
2. **`cudarc`** (caricamento dinamico del driver) per contesto, memoria, stream, eventi e cuBLAS.
   Tutti i tipi `cudarc` restano in `rustico-cuda`; il resto usa il trait `Backend`.
3. **Kernel CUDA propri** in `kernels/*.cu`, compilati da `build.rs` con `nvcc` per `CUDA_ARCHS`
   (fallback NVRTC opzionale). Porting da ggml consentito con attribuzione (MIT).
4. **Kernel CPU propri** con dispatch runtime (AVX-512/AVX2/scalare) sui blocchi GGUF originali.
5. **Parser GGUF proprio** (`rustico-gguf`) su `memmap2`: zero-copy, validazione completa dei
   bound, nessuna dipendenza da ggml.

## Alternative scartate

- **candle / burn / tch** come dipendenza core: formati quantizzati e layout non allineati a GGUF
  (richiederebbero repacking), controllo limitato su stream/memoria, dipendenze pesanti. Restano
  ammessi come riferimento nei test, previa nota in PROGRESS.md.
- **Binding a ggml/llama.cpp**: vanificherebbe lo scopo (scheduler MoE e placement propri) e
  legherebbe il progetto all'API C di ggml che cambia spesso.
- **`cust` / `rustacuda`**: meno mantenuti di `cudarc`.

## Conseguenze

- Più codice da scrivere e testare (ogni kernel con riferimento CPU e tolleranza documentata).
- Serve `nvcc` per la build completa; la build `--no-default-features` resta CPU-only.
- `THIRD_PARTY.md` deve tracciare ogni porting da ggml/llama.cpp.
