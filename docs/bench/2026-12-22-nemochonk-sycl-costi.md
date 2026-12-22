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

## Livello GDP sulla scheda (`cpp/gdp.cpp`)

Dimensioni del modello (24 gruppi, stato 128, valore 64, 3 passi, convoluzione 4), ingressi casuali,
dalla convoluzione alla RMSNorm, senza le matvec di ingresso e uscita.
`cargo test --release -p rustico-sycl --test gdp -- --ignored --nocapture`, tre corse, una `wait` a chiamata.

| token per chiamata | ms a livello | µs a token |
|---|---|---|
| 1 | 0,071 / 0,062 / 0,047 | 71 / 62 / 47 |
| 64 | 1,52 / 1,50 / 1,50 | 24 |
| 512 | 12,4 / 12,3 / 12,4 | 24 |

Sui 32 livelli GDP: 1,5–2,3 ms a token in decode, circa 0,77 ms a token nel prefill. Coincide con il
riferimento CPU entro 5e-7 (uscita, stato ricorrente), con i token divisi in chiamate di ogni lunghezza.
