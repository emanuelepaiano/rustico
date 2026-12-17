# ADR-003 — Chunked Gated DeltaNet for prefill (CUDA)

*[Italiano](ADR-003-deltanet-chunked.it.md) · English*

Date: 2026-12-10. Status: accepted.

## Context

The Gated DeltaNet recurrence (`dn_delta`, D-022) processes one token at a time: for each
token, each row of the 128 × 128 state does two warp reductions. With MMQ in prefill it was the
second most expensive GPU kernel (5.1 ms per 512 tokens per layer, 20% of kernel time).

## Decision

For batches of at least 16 tokens and head_dim 128, a `dn_delta_chunked_C_COLS` kernel in WY form on
blocks of C tokens. With S the k × v state at the start of the block, G_t the cumulative logarithm of the
decay inside the block (G_t = Σ_{s ≤ t} g_s, t included) and γ_t = e^{G_t}, the recurrence

    S_t = e^{g_t} S_{t−1} + k_t u_tᵀ,   u_t = β_t (v_t − (e^{g_t} S_{t−1})ᵀ k_t),   o_t = S_tᵀ q_t

unrolls into

    S_t = γ_t S + Σ_{s ≤ t} e^{G_t − G_s} k_s u_sᵀ
    (I + A) U = diag(β) (V − diag(γ) K S),   A[t][s] = β_t e^{G_t − G_s} (k_t · k_s)  for s < t
    o_t = γ_t Sᵀ q_t + Σ_{s ≤ t} e^{G_t − G_s} (q_t · k_s) u_s
    S' = γ_C S + Σ_t e^{G_C − G_t} k_t u_tᵀ

All exponents are ≤ 0 (g < 0), so there is no overflow. The triangular system is solved by
forward substitution, one column of U per thread.

Organization: block (V head, group of 64 state columns), 2 threads per column with 64
state values in registers for the whole batch; the block's K and Q in shared memory (rows of 132
floats, float4 reads without bank conflicts), A and M (C × C) in shared memory.

## Alternatives

- Tensor cores (TF32/F16) for K·S and K·Kᵀ: faster but less precise; the f32 kernel is already 5.4× the
  recurrence and DeltaNet is no longer among the top costs.
- Porting ggml's chunked path: depends on its tensor infrastructure; the form here
  is the same math in a single kernel.

## Consequences

- `dn_delta_chunked_16_64`: ~0.95 ms per 512 tokens per layer (previously 5.1 ms), error ≤ 6e-7
  against the CPU reference (`delta_net_chunked_matches`).
- Below 16 tokens (decode) the recurrence remains.
- head_dim other than 128: recurrence (another instance of the template would be needed).
