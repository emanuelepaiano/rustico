# NemoChonk su B60: prestazioni (F5), 2026-12-22

Arc Pro B60, 8 thread CPU, `--vram-budget 22G`, contesto 8192, GGUF `balanced`.

## Esperti residenti scelti in base all'uso

40% dei 14.336 esperti in VRAM. Statistiche raccolte su 4000 token di testi vari; verifica su
altri 4018: la quota di usi serviti dalla scheda passa dal 39,5% (primi N per strato) al 78,2%.

Decode (un token per volta, 96 token di testi non usati per le statistiche, cache dei file calda,
un solo processo, secondo e terzo passaggio):

| Residenti | ms/token | token/s | esperti su CPU/token | ms esperti CPU |
|---|---|---|---|---|
| primi N | 74–87 | 11,5–13,5 | 167 | 53–62 |
| più usati | 53–56 | 18–19 | 62 | 30–32 |

Sul server (tre richieste di chat, 128 token, secondo e terzo passaggio) la media passa da circa
8,1 a 9,8 token/s, con molto rumore (6,6–12,2): macchina non scarica.

## Avvio a freddo

Allo scaricamento il server libera la cache dei file del modello: al riavvio le prime richieste
rileggono gli esperti dal disco (1,5–6 token/s), poi risalgono.

## Costo di una chiamata con più token

1 token 83–93 ms, 4 token 306–312 ms, 8 token 583–593 ms (cache tiepida, primi N).

## Esperti sulla CPU (kernel MXFP4 a quattro righe, AVX-512)

`cargo test --release -p rustico-cpu --test mxfp4_latent_bench -- --ignored --nocapture`
(esperti 768×4096, i7-11800H, pesi fuori cache), risultati identici bit per bit a prima.

| Thread | prima | dopo |
|---|---|---|
| 1 | 4,3 GB/s | 7,2 GB/s |
| 4 | 11–12 GB/s | 14–15 GB/s |
| 8 | 13–14 GB/s | 15,3 GB/s |

La lettura sequenziale della RAM su questa macchina si ferma a circa 22 GB/s. Sul modello vero
(primi N residenti, 164 esperti su CPU per token, 548 MB) la decodifica **non cambia**: 35–36 ms di
CPU a token prima e dopo, 14,9–15,4 token/s: è limitata dalla banda della memoria. La lettura di un
prompt di 256 token passa da 22,5 a 23–27 token/s (rumore compreso). Tenere svegli i thread
(`RUSTICO_CPU_SPIN_US=300`) non cambia nulla.
