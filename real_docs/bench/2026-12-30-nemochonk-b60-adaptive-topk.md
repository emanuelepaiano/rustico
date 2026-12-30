# Benchmark NemoChonk-95B-A7B su Intel Arc Pro B60 — ReLU² Zero-Block Skip + Adaptive Top-K

- **Data**: 2026-12-30
- **Hardware**: Intel Arc Pro B60 (24 GB VRAM, `--sycl 0`), RAM host 25.4 GiB expert residenti
- **Modello**: `NemoChonk-Nano-95B-A7B-balanced.gguf` (19.2 GiB expert in VRAM, 25.4 GiB in RAM, KV `Q8_0/Q8_0`)
- **Comando**: `rustico run --model ... --sycl 0 --ctx 2048 --chat --temp 0 -n 64`

## Risultati A/B

| Configurazione | Prefill (40 tok) | Decode (`tg64`) | Speedup decode | Expert su GPU | Output (64 tok, `temp=0`) |
|---|---:|---:|---:|---:|---|
| Standard (10 expert + `ReLU²` zero-block skip) | 20.67 tok/s (1.9 s) | **21.56 tok/s** | 1.00× | 64.8% | Baseline |
| `--adaptive-topk` (`min=5, mass=0.87`, excl. `0,1,27`) | **66.65 tok/s** (0.6 s) | **33.87 tok/s** | **1.57× (+57.1%)** | 66.3% | **Identico su tutti i 64 token** |
| `--adaptive-topk --adaptive-topk-min 6 --adaptive-topk-mass 0.90` | **61.92 tok/s** (0.6 s) | **34.80 tok/s** | **1.61× (+61.4%)** | 66.6% | **Identico su tutti i 64 token** |

## Note
- `ReLU²` zero-block skip (`y.d == 0.0` / `db == 0.0f`) è sempre attivo su CPU (`mxfp4.rs`: `dot_scalar`, `dot_avx2`, `dot4_avx512`, `dot8_avx512`, `dot4_multi_const`) e GPU SYCL (`mxfp4.cpp`: `matvec`, `matvec_grouped`) ed è 100% bit-identico.
- `--adaptive-topk` è opt-in (default spento) ed è disponibile sia su `rustico run` che su `rustico serve`.
