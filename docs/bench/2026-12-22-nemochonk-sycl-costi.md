# NemoChonk su Arc Pro B60: scambi scheda–CPU ed esperti MXFP4 (2026-12-22)

B60 in box Thunderbolt 3, i7-11800H. Comando:
`cargo test --release -p rustico-sycl --test mxfp4_experts -- --ignored --nocapture` (tre corse).

## Scambio a metà livello

Per 28 volte: `matvec` Q6_K 3072→768 sulla scheda, lettura di 3 KB, scrittura di 3 KB, `matvec` Q6_K
768→3072. Il costo è la differenza con la stessa sequenza senza lettura e scrittura.

| lavoro della CPU fra lettura e scrittura | µs per scambio (3 corse) |
|---|---|
| nessuno | 12, 20, 21 |
| 1 ms (attesa attiva) | 28, 18, 22 |
| 2,5 ms (attesa attiva) | 19, 18, 21 |

Circa 0,6 ms a token su 28 scambi. Non misurato: CPU ed esperti sulla scheda in parallelo.

## Esperti MXFP4 sulla scheda (`cpp/mxfp4.cpp`, dp4a)

10 esperti (latente 768, nascosto 4096) scelti a rotazione fra 64 residenti, un token:
**0,90 ms a livello, 37,3 GB/s** di pesi (tre corse uguali), con una `wait` per livello. Coincide con il
kernel CPU entro 2e-7. Non è stata provata una versione XMX/DPAS.
