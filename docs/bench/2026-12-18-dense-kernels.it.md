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

## Resta

`rms_norm_f32` (81 per token, 5 µs su 4 blocchi), il router (ancora 178 GB/s), `quantize_q8_1` (120 per token) e la
testa di output Q6_K (1,3 ms, già alla banda) sono ciò che resta della parte densa; gli esperti su CPU sono ancora
~metà del token.
