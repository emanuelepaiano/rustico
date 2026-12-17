# Encoder visivo su GPU (M15 voce 3) — 2026-12-11

*Italiano · [English](2026-12-11-vision-encoder-gpu.md)*

Macchina di riferimento: RTX 3060 Laptop 6 GB, modello UD-Q4_K_M, `mmproj-BF16.gguf` (27 blocchi, hidden 1152).
Torre in f32 su GPU: SGEMM cuBLAS (matematica f32 piena, niente TF32) + kernel di `vision.cu`; i pesi (BF16 nel file) sono
caricati per tensore, convertiti in f32 sul device e rilasciati a fine blocco (pool dedicato, tetto 1 GiB).

## Correttezza (GPU contro encoder CPU di riferimento)

`RUSTICO_MMPROJ=… cargo test --release -p rustico-cli gpu_matches_cpu -- --ignored --nocapture`

| immagine sintetica | token | max abs diff GPU − CPU |
|---|---|---|
| gray 128 | 16 | 1.1e-6 |
| rainbow 320 | 100 | 1.2e-5 |
| cb 480 | 225 | 1.3e-6 |

## Tempi

| prova | CPU | GPU |
|---|---|---|
| 225 token, solo torre (include il primo caricamento dei pesi dal file) | ~14 s (192 token) | 0.9 s |
| richiesta chat con immagine (192 token, 230 di prompt), server vero | 20.0 s totali | 8.4 s alla prima, 6.9 s alla seconda (di cui prefill 3.4–4.0 s e ~86 token di decode) |

Il collo di bottiglia è passato dalla torre al prefill del LLM. Limiti: fino a 10 000 patch (attenzione con i punteggi in shared
memory); oltre, o se la VRAM non basta, ripiego sulla CPU per quell'immagine (con avviso).
Non misurato: foto grandi (≥1000 token), VRAM di picco, effetto sul decode di una richiesta concorrente.
