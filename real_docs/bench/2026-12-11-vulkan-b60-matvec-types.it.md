# Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

*Italiano · [English](2026-12-11-vulkan-b60-matvec-types.md)*

Stessa macchina e metodo di `2026-12-11-vulkan-b60-matvec-q8_0.it.md`. Matrice 16384×8192, 30 dispatch consecutivi, timestamp GPU; subgroup fissato a 32.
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

## Ottimizzazione: letture a 32 bit (stessa sessione)

Riscritti Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS con pesi letti come `uint` e x come `vec4` (`shaders/mv32_head.glsl`), blocchi sviluppati 4 alla volta. Stessi test, errore ≤ 3.8e-7.

| tipo | prima | dopo |
|---|---|---|
| q8_0 | 356 GB/s (400 µs) | **412 GB/s** (346 µs) |
| q4_k | 279 (270 µs)¹ | 225 GB/s (336 µs)¹ |
| q5_k | 253 (365 µs) | 221 GB/s (417 µs) |
| q6_k | 241 (456 µs) | 268 GB/s (411 µs) |
| iq4_xs | 165 (432 µs) | 174 GB/s (410 µs) |

¹ Q4_K/Q5_K sono **più lenti** di prima (la versione a byte aveva più parallelismo per riga): il guadagno vale solo per Q8_0 (+16%, ormai al 96% del tetto di 430 GB/s), Q6_K (+11%) e IQ4_XS (+6%). Da non considerare chiusa l'ottimizzazione: per Q4_K/Q5_K conviene tornare alla versione a byte o fare una variante con più lane per blocco.
Provato e scartato: prodotto intero (`dotPacked4x8EXT`, via WGSL/naga perché glslang di shaderc non ha l'estensione) su Q8_0: 419 contro 412 GB/s, non vale la dipendenza.

**Esito finale:** Q4_K e Q5_K ripristinati alla versione a byte (274 e 253 GB/s, test verdi); le letture a 32 bit restano per Q8_0, Q6_K e IQ4_XS. `mv32_head.glsl` serve solo a questi tre.
