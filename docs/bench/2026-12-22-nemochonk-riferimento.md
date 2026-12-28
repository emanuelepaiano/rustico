# NemoChonk: riferimento f32 di rustico contro llama.cpp (2026-12-22)

Modello `NemoChonk-Nano-95B-A7B-balanced.gguf` (nostra conversione), solo CPU (16 thread), llama.cpp
71cc0a444 senza repacking. Prompt di 13 token: "The capital of France is Paris. The capital of Italy is".
Comando: `tools/nemochonk-toy/real.sh <modello.gguf>`. È una verifica di correttezza, non un benchmark
di prestazioni.

Lo scarto è il massimo di `|rustico − llama.cpp|` di un token, diviso per il valore massimo di quel token.

| Modo | Risultato |
|------|-----------|
| Livello per livello (ingresso = stato di llama.cpp) | `attn_norm` ≤ 2,3e-7; `l_out` ≤ 3,3e-3 (la maggior parte ≈ 1e-7); `kqv_out` degli 8 livelli di attenzione ≤ 3,3e-4; `result_norm` 1,3e-7 |
| Libero (40 livelli di fila) | top-1 uguale in 13/13 posizioni; KL massima 8,5e-3; `result_norm` 1,6e-1 |

Lo scarto a corsa libera è compatibile con gli arrotondamenti delle attivazioni (ggml le riduce a 8 bit
davanti ai pesi quantizzati) che cadono diversamente per differenze di ~1e-7 e si sommano nei livelli.
È un'inferenza: non è stato verificato arrotondamento per arrotondamento.

Tempi osservati per orientarsi: llama.cpp ~50 s per i 13 token compreso il caricamento; il riferimento
di rustico 2,4–3,7 s a token.
