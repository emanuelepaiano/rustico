# Benchmark — Pixtral Vision Encoder (`NemoChonk-95B-A7B-mmproj.gguf`) su GPU SYCL (Intel Arc Pro B60)

- **Data**: 2026-12-31
- **Hardware**: Intel Arc Pro B60 (24 GiB VRAM, SYCL `--sycl 0`), Intel Core i7-11800H (16 thread)
- **Modello vision**: `NemoChonk-Nano-95B-A7B-mmproj.gguf` (3.34 GB BF16, 1.67B parametri, 30 layer, `n_embd=2048`, `n_ff=6144`, `n_head=16`, `proj_dim=3072`, `clip.projector_type = "pixtral"`)
- **Architettura**: streaming layer-by-layer (`VitSycl::encode_pixtral`) con picco VRAM < 250 MiB (0 byte trattenuti tra immagini).

## Risultati misurati (`sycl_matches_cpu`)

| Immagine | Token visivi | CPU f32 (`VisionEncoder`) | SYCL GPU (`VitSycl::encode_pixtral`) | Speedup | Errore max `\|sycl - cpu\|` (relativo) |
|---|---:|---:|---:|---:|---:|
| `rainbow` 336×336 | 144 | 87.46 s | **2.14 s** | **40.9×** | `0.002865` su `1.542` (**0.186%**) |
