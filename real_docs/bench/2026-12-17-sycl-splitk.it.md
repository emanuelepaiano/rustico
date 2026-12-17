# 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s

*Italiano · [English](2026-12-17-sycl-splitk.md)*

Stessa macchina e stesso modello di `2026-12-17-sycl-decode-profile.it.md` (Arc Pro B60 in un box
Thunderbolt 3, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, modello intero sul dispositivo). `rustico bench --pp 512 --tg 128`,
profondità 0. Branch `feature/sycl-decode-latency`.

## Risultato

| build | dispositivo | pp512 tok/s | tg128 tok/s |
|---|---|--:|--:|
| upload asincroni (`d46c626`) | 0 (OpenCL) | 464 | 39.6 |
| upload asincroni (`d46c626`) | 2 (Level Zero) | 472 | 38.5 |
| **split-K** | 0 (OpenCL) | 460.8 / 461.8 / 463.4 / 462.6 / 462.5 | **46.78 / 47.13 / 47.18 / 47.17 / 47.31** |
| **split-K** | 2 (Level Zero) | 474.5 / 465.0 / 467.7 / 473.0 | **45.59 / 45.16 / 45.36 / 45.46** |

Decode **+19%** su OpenCL, +18% su Level Zero; prefill invariato (i batch da ≥ 16 token usano il GEMM a
tile). Il primo run Level Zero dopo ogni ricompilazione ha dato 24.3 e 18.4 tok/s (2 casi su 2, non
ripetuti nei run successivi): con ogni probabilità la compilazione JIT dei kernel al primo uso, non
verificato.

## Cosa è cambiato

Il matvec a un token dava un sub-group da 32 lane a ogni riga. Sulle matrici con poche righe gran parte
del dispositivo restava ferma e ogni sub-group percorreva da solo una riga lunga (Q8_0 260×8192 a 42 GB/s).
Ora ogni riga riceve `split` sub-group (potenza di due fino a 16, almeno 4 blocchi ciascuno), ognuno su un
tratto contiguo di blocchi; le somme parziali si sommano nell'ordine dei sub-group in memoria locale,
quindi il risultato è deterministico. `split` è scelto perché `righe × split` arrivi a **1024** sub-group
(`RSYCL_SPLITK_TARGET`; env `RUSTICO_SYCL_SPLITK=<n>`, 0 lo spegne): 260 righe → 4, 512 → 2, 1–64 → 16,
da 2048 righe in su → 1.

Prova della soglia (tg128 tok/s, OpenCL, run alternati):

| soglia | 0 (spento) | 512 | 1024 | 1536 | 2048 | 4096 | 8192 | 16384 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| tok/s | 39.63 / 39.65 / 39.44 | 44.04 / 43.92 | **47.61 / 47.14 / 47.47 / 47.43** | 46.96 / 46.53 | 46.77 / 46.69 / 45.82 | 44.69 / 43.69 | 43.98 | 41.08 |

Dividere le matrici da 2048 righe (soglia ≥ 4096) le rallenta (Q8_0 2048×512 da 9.0 a 12.7 µs, Q5_K
2048×4096 da 33.8 a 43.5 µs).

Tempo di dispositivo per chiamata (profilo con timestamp del dispositivo, OpenCL):

| matvec | prima | dopo |
|---|--:|--:|
| Q8_0 260×8192 (hc down_inject) | 53.7 µs (42 GB/s) | **16.4 µs** (138 GB/s) |
| Q8_0 512×2048 (shexp gate/up) | 14.8 µs | 9.2 µs |
| F32 1×2048 (gate dello shexp) | 13.9 µs | 2.6 µs |
| BF16 64×2048 | 10.4 µs | 3.6 µs |
| F32 256×2048 (router) | 13.6 µs | 7.2 µs |
| Q8_0 8192×256 (hc up, non diviso) | 16.4 µs | 19.8 µs |

Tempo occupato del dispositivo: da 24.3 a **20.2 ms per token** (tempo reale da 25.2 a 21.2 ms).

## Speculative decoding: stesso output, bit per bit

Il matvec multi-token (2–15 token: la passata di verifica) usa ora gli stessi tratti di blocchi e lo
stesso ordine delle somme parziali, e i kernel a un token chiamano lo stesso decodificatore
(`lane_sum_nt<1>` invece di `lane_sum`). Così si è corretta anche una differenza più vecchia: **già prima
dello split-K** il matvec a un token e quello multi-token differivano nell'ultimo bit su Q8_0 (il
compilatore fondeva le moltiplicazioni-somme in modo diverso nelle due funzioni), quindi l'identità greedy
con la speculazione reggeva solo per fortuna. Il nuovo test `split_k_several_tokens_match_one_token_bit_for_bit`
(14 tipi, 2–15 token, tratti pari e dispari) passa con lo split-K acceso e spento; sul codice vecchio fallisce.

Tramite il server (`serve --sycl 0 --ctx 4096`, `/v1/completions`, temperatura 0, 160 token, un prompt di
codice e uno di prosa italiana, ognuno inviato due volte perché il secondo passi dalla cache prefisso):
**senza speculazione, `--spec ngram`, `--spec ngram --spec-force`, `--spec ngram,mtp --spec-force` danno lo
stesso testo** (md5 uguale per tutte e 4 le richieste di ogni configurazione). Prima del decodificatore
unico il prompt di codice dava due testi diversi (443 o 446 caratteri) a seconda della configurazione e del
passaggio dalla cache, anche con lo split-K spento.

Il costo: la Q8_0 8192×256 non divisa passa da 16.4 a 19.8 µs con il decodificatore condiviso,
compensata dai tratti divisi più veloci (tempo di dispositivo totale invariato a 20.2 ms per token,
decode 47.2 tok/s con o senza).

## Correttezza

`cargo test -p rustico-sycl --release` (3 test, compreso il nuovo), golden SYCL (4) verdi, clippy
`-D warnings` e fmt puliti; `rustico run --sycl 0 --temp 0 -n 24` dà lo stesso testo di prima (md5).

## Dove va il tempo ora (20.2 ms per token)

`output` Q6_K 2.4 ms (175 GB/s), Q8_0 8192×256 1.6 ms, Q8_0 260×8192 1.3 ms, Q5_K 12288×2048 1.2 ms,
IQ4_XS 12288×2048 1.1 ms, esperti IQ3_S 2.0 ms, esperti IQ2_XXS 0.7 ms (31 GB/s). Prossimi: `output` Q6_K,
righe da 256 colonne (più righe per sub-group), tabelle IQ in memoria locale.
