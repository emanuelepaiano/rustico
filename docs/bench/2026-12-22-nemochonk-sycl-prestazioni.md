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

## Lettura del prompt: CPU e scheda insieme

In `routed()` l'input degli esperti su CPU veniva letto dalla scheda **dopo** aver accodato gli
esperti residenti: con la coda in ordine le due metà andavano in serie. Letto prima, si
sovrappongono. Nello stesso passo il lavoro su CPU è raggruppato per esperto (ogni tile di righe
serve tutti i token che usano quell'esperto, i pesi escono dalla RAM una volta).

Profilo a blocchi da 64 token (512 token, più usati residenti): 30,7 → 23,4 ms/token, ora
limitati dagli esperti sulla scheda. Blocchi fino a 512 non cambiano nulla.

| | prima | solo raggruppamento | con sovrapposizione |
|---|---|---|---|
| Server, prompt 1000 token, cache calda | 29 tok/s | 31,5 tok/s | 42,7 tok/s |
| Test modello vero, prompt 256 token | 23–27 tok/s | – | 42 tok/s |
| Test modello vero, decode (primi N) | 15,1 tok/s | – | 17,8 tok/s |

Top-1 uguale a llama.cpp su 13/13 posizioni.

## Contesto lungo (oltre i 2048 token dell'indexer)

Riferimento llama.cpp CPU su un prompt di 3010 token (`tools/logit-dump`, ultime 24 posizioni,
`use_extra_bufts=false`: con il repack gli esperti non stanno in RAM). Top-1 uguale 24/24.
KL massima 6,2e-2 con i matvec interi sulla scheda, 2,3e-2 in f32 (a contesto corto 8,8e-3).

## MTP: decisione (F5f)

(Rimisurato con il kernel nuovo in `2026-12-22-nemochonk-revisione.md`: stessa decisione.)

Costo di un passo di decode a regime (B60, esperti dei token già in page cache, 8 thread, blocchi
dello stesso testo, seconda passata):

| token nel passo | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| ms | 56 | 90 | 152–155 | 267 |

Con una bozza di 3 token (verifica di 4) il guadagno massimo, con accettazione del 100% e bozza a
costo zero, è 1,47×. Con probabilità di accettazione `p` i token attesi per passo sono
`1 + p + p² + p³`: a `p = 0,7` sono 2,5 in 152 ms (16,6 tok/s contro 17,9: si perde), a `p = 0,8`
sono 3,0 (1,08×, prima di pagare lo strato MTP). **L'MTP non si implementa**: il costo dei passi a più
token è quello degli esperti letti dalla RAM. Si rivaluta se gli esperti stanno tutti sulla scheda.
