# Kernel CPU degli esperti per UD-Q4_K_M (M14b)

*Italiano · [English](2026-12-11-cpu-experts-q4km.md)*

Macchina di riferimento (RTX 3060 Laptop 6 GB, 38 GB RAM, banda RAM misurata da `rustico hw`: ~25.5 GB/s da 3 thread in su).
Modello: `Qwen4-35B-A3B-UD-Q4_K_M` (esperti IQ4_XS gate/up, Q5_K e Q6_K down), `--ctx 4096`.

| Misura | Risultato |
|---|---|
| `rustico bench --pp 256 --tg 128`, cache di pagine calda | 27.2 e 29.4 tok/s decode, 112–155 tok/s prefill |
| stessa prova a freddo (primo avvio, file da 35 GB non in cache) | 5.0 tok/s: non è un dato del motore |
| `bench-experts` 6 thread, mmap (IQ4_XS, Q4_K, Q5_K) | 18.3 GB/s ≈ 72% della banda RAM |
| `bench-experts` 1 thread, dati caldi | 6.0 GB/s (calcolo); a freddo 2.7–4.9 GB/s (rumore alto) |

Note
- I kernel sono AVX2 (nessuna versione AVX-512: come Q4_K il decode è limitato dalla banda). Bit-identici allo scalare
  (test `avx2_is_bit_identical_to_scalar`), e lo scalare coincide con la dequantizzazione di riferimento entro 1e-5.
- Provato un prefetch software di 1 KiB in avanti: nessun guadagno distinguibile dal rumore, scartato.
- Non verificato: confronto top-1/KL con llama.cpp su questo quant (golden), né il Q6_K in `bench-experts` (il layer
  campione usa solo IQ4_XS/Q4_K/Q5_K). Stima di APP.md 35–42 tok/s non raggiunta: 27–29 misurati.
