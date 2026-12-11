# Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

Stessa macchina e metodo di `2026-12-11-vulkan-b60-matvec-q8_0.md`. Matrice 16384×8192, 30 dispatch consecutivi, timestamp GPU; subgroup fissato a 32.
Shader in `crates/rustico-vulkan/shaders/matvec_*.comp` (layout GGUF originale, una workgroup da 32 lane per riga, letture a byte).

| tipo | pesi | tempo | banda | Gpesi/s |
|---|---|---|---|---|
| q8_0 | 142.6 MB | 400 µs | 356 GB/s | 335 |
| q4_k | 75.5 MB | 270 µs | 279 GB/s | 497 |
| q5_k | 92.3 MB | 365 µs | 253 GB/s | 367 |
| q6_k | 110.1 MB | 456 µs | 241 GB/s | 294 |
| iq4_xs | 71.3 MB | 432 µs | 165 GB/s | 311 |
| bf16 | 268.4 MB | 831 µs | 323 GB/s | 162 |
| f32 | 536.9 MB | 1250 µs | **430 GB/s** | 107 |

Il f32 (letture allineate a 32 bit) dà il tetto misurabile della scheda con questo schema di accesso: **430 GB/s**. I tipi quantizzati stanno al 37–83% del tetto:
sono limitati dalle istruzioni (estrazione di campi da byte, `u8`/`u16` composti), non dalla banda. Prima ottimizzazione da provare: letture `uint` a 32 bit e
più valori per lane (IQ4_XS e Q6_K i più indietro). Nessun confronto ancora con llama.cpp sulla stessa scheda.

## Correttezza

`cargo test --release -p rustico-vulkan -- --ignored --nocapture`: ogni matvec contro `rustico_quant::dequantize` (somma f64) su 5 forme ciascuno, errore relativo massimo 2.8e-7.
Kernel base contro riferimenti f64: rms_norm (con/senza peso condiviso tra gruppi di righe) ≤ 1.3e-7, softmax ≤ 2e-9, swiglu ≤ 1.4e-7, add_assign esatto,
RoPE (NeoX, M-RoPE interleaved e contiguo) ≤ 1.6e-5 — sin/cos della GPU non sono correttamente arrotondati; tolleranza documentata nel test: 2e-4.
Non coperti: IQ3_S, IQ3_XXS, IQ2_*, IQ1_M, Q4_0 (servono le tabelle delle griglie), gather degli embedding.
