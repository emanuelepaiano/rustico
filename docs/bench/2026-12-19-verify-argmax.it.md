# 2026-12-19 — Verifica greedy senza scaricare i logit (X2): +28% con speculazione n-gram

*Italiano · [English](2026-12-19-verify-argmax.md)*

Arc Pro B60, OpenCL (`--sycl 2`), `Qwen4-35B-A3B-B60-Q4_K`, branch `feature/sycl-verify-rows`.

## Matvec densa a più righe: nessun guadagno da tenere
Sweep di lane × sub-group per riga (override durante la prova, poi tolto) a k=1 / k=8 righe, µs a chiamata. Q5_K 12288×2048:
default (8×1) 61,4 / 163,2, 16×1 55,8 / 146,5 (−9%), 32×1 59,6 / 151,3, 32×2 70,1 / 166,9, 32×4 86,3 / 191,3. Quel kernel è l'1,3%
di un passo a 8 righe (118 GB/s: non è la banda, è il lavoro per token dei prodotti interi), quindi −9% vale ~0,1% del passo. Le
altre matrici dense (2048×4096, 260×8192) non si muovono con la forma. Un guadagno vero richiede un kernel su matrix engine
(DPAS/XMX) per 4–16 righe: resta aperto nel piano.

## Modifica
`Logits::Argmax` (modello) e `Forward::verify_argmax` (motore): la matmul della testa è quella di `Logits::All`, ma il dispositivo
sceglie il logit massimo di ogni riga (`Backend::top_k_rows`, k = 1, pari merito all'id più basso) e tornano solo `n` id invece di
`n × 248.320` float (8 MB a 8 righe, 2,8 ms su Thunderbolt). Lo scheduler lo usa per una richiesta con campionamento greedy puro
(`Sampler::is_plain_greedy`: temperatura 0, niente bias, penalità o grammatica; niente `top_logprobs`); altrimenti, o se il modello
non lo supporta, il percorso con i logit di prima. `RUSTICO_VERIFY_LOGITS=1` forza quello con i logit (A/B).

## Risultati (`run --temp 0 -n 400 --spec ngram`, prompt: ripeti una frase 40 volte; tok/s di generazione, 2 prove)
| | logit | argmax |
|--|--:|--:|
| tok/s | 129,55, 129,60 | 164,62, 167,79 |
| token per passo di verifica | 7,00 | 7,16 |

L'output è identico (md5 `9a5f09ee…`) nelle quattro prove; sul prompt misto delle prove precedenti (poche bozze accettate) md5
`cdbb77b3…` come prima. Test: `plain_greedy_is_the_arg_max` (pari merito al primo massimo, e quando non si applica), i test dello
scheduler con un modello finto che implementa `verify_argmax`; `clippy -D warnings` sul workspace.

## Bozze MTP (`mtp_draft`, `min_p = 0`)
Ogni passo di bozza scaricava i logit interi (1 MB) e li scorreva sull'host; ora sceglie il token il dispositivo
(`RUSTICO_MTP_LOGITS=1` ripristina il vecchio percorso). `serve --spec mtp --spec-force`, `scripts/stream_bench.py --runs 2`
(mediana di 8 risposte, per utente): **57,4 → 66,6 tok/s (+16%)** fra percorso con i logit (`RUSTICO_MTP_LOGITS=1 RUSTICO_VERIFY_LOGITS=1`)
e percorso argmax; una risposta chat greedy di 160 token ha lo stesso md5 (`899f0b17…`) con MTP e senza speculazione.
Il decode semplice nello stesso client è 64 tok/s, quindi MTP su questo modello/GGUF è ancora solo ~4% sopra.

## Decode greedy semplice (un token per passo)
Il passo di decode di una richiesta greedy singola (`Sampler::is_plain_greedy`, senza `top_logprobs`) prende l'argmax del dispositivo
(`Forward::forward_argmax`, `Logits::Argmax` con una riga) invece di scaricare 1 MB di logit e far girare il campionatore sull'host (una
selezione su 248.320 candidati) fra un token e l'altro. `RUSTICO_VERIFY_LOGITS=1` ripristina il percorso con i logit.
`serve`, `scripts/stream_bench.py --runs 2` (mediana di 8 risposte, per utente), GGUF Q4_K B60, senza speculazione, alternato:
**64,8, 66,7 → 75,6, 75,4 tok/s (+14–16%)**; una risposta chat greedy di 200 token ha lo stesso md5 (`4b545f2d…`) nei due casi.
