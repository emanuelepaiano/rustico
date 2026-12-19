# 2026-12-18 — Kernel densi lenti del decode: decode +17–24%, stessi bit (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-dense-kernels.md)*

Dal profilo di C8 (`2026-12-18-c8-cuda-graphs.it.md`): diversi prodotti piccoli del decode giravano molto sotto i
~300 GB/s della scheda. Due cause, entrambe corrette senza cambiare un solo bit di nessun risultato.

## Cause e modifiche

1. **Matvec F32/BF16/F16** (router 2048→256 F32; `ssm_beta_alpha`, `indexer.*`, `attn_k/v` BF16): ogni lane leggeva
   i suoi 32 valori uno alla volta, BF16/F16 addirittura byte per byte (`ld16`). Ora `dq32` li legge con letture da
   16 byte (`__ldg` di `float4`/`uint4`) quando il pezzo è allineato a 16 byte (le matrici intere lo sono sempre),
   altrimenti come prima. I valori, e quindi i prodotti, sono gli stessi.
2. **Matvec a prodotto intero (mmvq) su righe corte**: una riga per blocco di 4 warp, con la divisione di K di ggml.
   Una riga che richiede ≤ 32 thread (`cols / qk · qi / vdr`: Q8_0 a 256 colonne, il prodotto down degli esperti a 512
   colonne) lasciava 3 warp fermi; ≤ 64 thread (gate/up degli esperti a 2048 colonne, Q8_0 a 512) ne lasciava 2.
   Nuovi kernel `mmvq_*_1w`, `_1w2` e `mmvq_grouped_*_w`, `_w2` (`mmvq_warp_rows`): un blocco prende 4 o 2 righe, ogni
   thread i blocchi e le parole dello stesso thread di `mmvq_impl`, e la somma della riga si forma nello stesso ordine
   (warp 0, + warp 1, + gli zeri dei warp fermi, `warp_sum`). Solo per un token; i kernel a più token non cambiano.

## Micro-benchmark (`bench_quant_products`, 1 token, µs)

| prodotto | prima | dopo |
|--|--:|--:|
| Q8_0 256→8192 (`hc_*_up`, 80 per token) | 26,5 | 12,5 |
| F32 2048→256 (router, 40 per token) | 29,0 | 11,8 |
| BF16 2048→64 (`ssm_beta_alpha`, 30 per token) | 16,6 | 5,9 |
| BF16 2048→128 (`indexer.k_proj`) | 16,7 | 6,1 |
| BF16 2048→512 (`attn_k/v`, `indexer.q_proj`) | 42,0 | 9,2 |
| Q8_0 512→2048 (`ffn_down_shexp`) | 10,3 | 8,8 |
| IQ3_S/IQ2_S 2048→512, un esperto | 7,8–7,9 | 7,3–7,4 |

Nel profilo del decode (nsys, `bench --tg 64`): GPU occupata 16,7 → 12,6 ms per token; il prodotto down raggruppato
degli esperti 57 → 25 µs per lancio.

## A/B del decode (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`)

Vecchio = commit precedente di questo branch, nuovo = questo, alternati; GPU ~74 °C, calibrazione 79–116 µs per coppia.

| coppia | tg @0 vecchio → nuovo | tg @4096 vecchio → nuovo |
|--|--|--|
| 1 | 32,28 → 40,94 | 40,83 → 51,87 |
| 2 | 32,17 → 38,08 | 41,67 → 51,63 |
| 3 | 34,04 → 38,22 | 41,23 → 49,95 |

**+17% a profondità 0, +24% a 4096**, 3 coppie su 3. Prefill invariato (pp512 378–412 contro 374–432, rumore).
Server (`spec_check.py`, una coppia): 35,3 / 38,1 / 30,7 → 36,3 / 44,3 / 32,1 tok/s.

## Stessi bit

- `mmvq_one_token_matches_batch_bit_for_bit` (nuovo): i kernel a un token danno le righe dei kernel a più token, bit
  per bit, per Q8_0, K e IQ su righe corte e lunghe.
- `f32_matvec_matches_its_arithmetic_bit_for_bit` (nuovo): matvec F32/BF16/F16 contro un'emulazione su host del suo
  ordine esatto delle somme.
- `serve` con percorsi fissati e cache esperti **accesa**: binario vecchio e nuovo danno testo **identico** sui tre
  prompt di `spec_check.py` (quindi anche i kernel raggruppati degli esperti). Con `--expert-cache 0`, `--spec mtp
  --spec-force` è identico al decode semplice.
- Golden CUDA: golden_full 459/491 top-1, KL medio 2,66e-2 (come prima), golden_gpu 6/6, multi_seq 2/2.

## Secondo giro: cosa resta, e tre tentativi che non hanno reso

Dove va adesso un token di decode (nsys, seconda metà di `bench --tg 64`, ~24,6 ms): kernel GPU 12,5 ms, attesa degli
esperti CPU 7,7 ms, viaggio del router (logit all'host, routing, lanci successivi) 1,8 ms (45 µs per layer), altri
vuoti ~1 ms. Lo shared expert e gli esperti in cache girano **mentre** la CPU calcola i mancanti, quindi renderli più
veloci non accorcia il token; conta solo il lavoro prima del routing.

| tentativo | risultato |
|--|--|
| ciclo di `rms_norm_f32` srotolato (8 letture in volo, stesso ordine delle somme) | 5,1 → 5,1 µs: limitato dalla latenza (4 righe su 4 SM). Annullato. |
| matvec f32 con meno warp per blocco quando le righe sono poche (router: 32 blocchi su 30 SM) | più lento (router 11,8 → 15,8 µs, BF16 64 righe 5,9 → 19,2): con meno thread un blocco copia `x` in shared memory più lentamente. Annullato. |
| lettura del router: token e logit copiati in memoria pinned, una sola attesa dello stream invece di due copie bloccanti | tg @0 40,2 / 39,0 / 36,3 contro 39,8 / 36,7 / 36,7, @4096 52,0 / 48,1 / 49,8 contro 51,7 / 49,9 / 50,8: nessun guadagno. Annullato. |

Una trappola trovata per strada: dopo `DeviceBuf::download_pinned`, `PinnedBuf::as_slice` restituiva dati **vecchi**
quando la copia era in coda dietro un kernel (logit e token di layer precedenti; il decode «girava» a 47–54 tok/s con
un routing sbagliato, scoperto perché il testo greedy cambiava dai primi token). La documentazione di entrambi diceva
che la lettura aspetta; ora dice di sincronizzare lo stream, e il test `device` lo fa. Nessun percorso di produzione
ci si appoggiava.

Ciò che resta della parte densa è poco (la testa di output Q6_K, 1,3 ms, è già alla banda); il resto sono gli esperti
su CPU (31% del token in attesa) e il viaggio del router.
