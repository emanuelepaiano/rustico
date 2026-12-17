# ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA)

*Italiano · [English](ADR-003-deltanet-chunked.md)*

Data: 2026-12-10. Stato: accettata.

## Contesto

La ricorrenza del Gated DeltaNet (`dn_delta`, D-022) processa un token alla volta: per ogni
token, ogni riga dello stato 128 × 128 fa due riduzioni di warp. Con MMQ in prefill era il
secondo kernel GPU più costoso (5.1 ms per 512 token per strato, 20% del tempo kernel).

## Decisione

Per batch di almeno 16 token e head_dim 128, kernel `dn_delta_chunked_C_COLS` nella forma WY a
blocchi di C token. Con S lo stato k × v all'inizio del blocco, G_t il logaritmo cumulato del
decadimento dentro il blocco (G_t = Σ_{s ≤ t} g_s, incluso t) e γ_t = e^{G_t}, la ricorrenza

    S_t = e^{g_t} S_{t−1} + k_t u_tᵀ,   u_t = β_t (v_t − (e^{g_t} S_{t−1})ᵀ k_t),   o_t = S_tᵀ q_t

si srotola in

    S_t = γ_t S + Σ_{s ≤ t} e^{G_t − G_s} k_s u_sᵀ
    (I + A) U = diag(β) (V − diag(γ) K S),   A[t][s] = β_t e^{G_t − G_s} (k_t · k_s)  per s < t
    o_t = γ_t Sᵀ q_t + Σ_{s ≤ t} e^{G_t − G_s} (q_t · k_s) u_s
    S' = γ_C S + Σ_t e^{G_C − G_t} k_t u_tᵀ

Tutti gli esponenti sono ≤ 0 (g < 0), niente overflow. Il sistema triangolare si risolve per
sostituzione in avanti, una colonna di U per thread.

Organizzazione: blocco (testa V, gruppo di 64 colonne dello stato), 2 thread per colonna con 64
valori dello stato in registri per tutto il batch; K e Q del blocco in shared memory (righe di 132
float, letture float4 senza conflitti di banco), A e M (C × C) in shared memory.

## Alternative

- Tensor core (TF32/F16) per K·S e K·Kᵀ: più veloce ma meno preciso; il kernel f32 è già 5.4× la
  ricorrenza e il DeltaNet non è più tra i primi costi.
- Porting del percorso chunked di ggml: dipende dalla sua infrastruttura di tensori; la forma qui
  è la stessa matematica in un solo kernel.

## Conseguenze

- `dn_delta_chunked_16_64`: ~0.95 ms per 512 token per strato (prima 5.1 ms), errore ≤ 6e-7
  rispetto al riferimento CPU (`delta_net_chunked_matches`).
- Sotto i 16 token (decode) resta la ricorrenza.
- head_dim diverso da 128: ricorrenza (servirebbe un'altra istanza del template).
