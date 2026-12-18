# 2026-12-18 — C2: la CPU calcola gli esperti non in cache usati da pochi token del prompt (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-c2-prefill-cpu-share.md)*

Voce C2 di `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `rustico bench --pp N --tg 0 --depth 0 --batch N
--ctx 4096`, A/B con `--no-prefill-cpu-share`, due ripetizioni alternate. GPU a 63 °C a fine prova, governor CPU
`powersave` (D-029): contano i rapporti.

## Modifica

In un lotto di prefill, ogni esperto di un layer non in cache veniva caricato (~1,13 MiB a ~7 GB/s, 170 µs) anche
se lo usavano uno o due token (la CPU fa una coppia in ~60 µs). Ora `CudaBackend::moe_ffn` ordina gli esperti non
in cache per numero di utenti e ne dà i primi `k` alla CPU, mentre la GPU riceve in upload gli altri
(`prefill_cpu_split`: `k` minimizza il lato più lento, con la calibrazione all'avvio — secondi di CPU per coppia,
secondi di upload per byte). Le uscite della CPU si uniscono a quelle della GPU in `eo`, come nel decode. Solo per
lotti ≤ 768 token (`PREFILL_CPU_SHARE_MAX_TOKENS`). `--no-prefill-cpu-share` la spegne.

## Risultati (pp tok/s, due ripetizioni)

| batch = pp | con | senza | |
|--:|--:|--:|--:|
| 128 | 128,9 / 116,3 | 85,7 / 86,3 | +43% |
| 256 | 186,9 / 187,4 | 144,3 / 146,3 | +29% |
| 512 | 257,0 / 262,4 | 242,4 / 244,0 | +7% |
| 768 | 327,8 / 316,1 | 320,8 / 313,2 | +1% |
| 1024 | 358,1 / 349,2 | 381,1 / 361,0 | −3% |
| 2048 | 440,1 / 432,6 | 546,8 / 558,9 | −21% |

Sopra ~1000 token gli esperti hanno molti utenti, la quota della CPU è piccola e la copia del lotto sull'host
(download di `x` e quantizzazione, per layer) costa più di quanto fa guadagnare: da qui il tetto a 768. Con i pezzi
di prefill grandi a riposo di C1 (4096) la quota è spenta; conta per prompt sotto i 768 token in un solo pezzo e per
i pezzi da `--batch` 512 mentre altri sono in decode.

## Controlli

- Test `split_tests::the_cpu_takes_the_experts_few_tokens_use`; `cargo test --release -p rustico-cuda` verde;
  clippy `-D warnings` pulito.
- Golden CUDA, prompt interi in un lotto (`RUSTICO_GOLDEN_BATCH=1`, nuovo `RUSTICO_PREFILL_CPU_SHARE=1` in
  `golden_full.rs`): top-1 contro llama.cpp CPU **459/491 (93,5%)** con la quota contro 460/491 (93,7%) senza; KL
  medio 1,96e-2 contro 2,11e-2; il test dura 11,3 s contro 15,1 s.
- CPU e GPU arrotondano diversamente: cambiano gli ultimi bit degli esperti condivisi (come nel decode). Una
  richiesta greedy via server su un prompt da 459 token diverge dal primo token tra le due impostazioni
  (distribuzione piatta, prompt di riassunto aperto); a prova di correttezza valgono i numeri golden.

## Non fatto

- La divisione usa la calibrazione all'avvio, non i tempi online per layer (il `auto` di Strata misura i due lati).
- Ripetere con governor `performance` e GPU fredda.
