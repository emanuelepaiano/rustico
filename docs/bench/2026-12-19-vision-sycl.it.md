# Torre di vision sulla Arc Pro B60 (SYCL, piano V1), 2026-12-19

*Italiano · [English](2026-12-19-vision-sycl.md)*

`mmproj-BF16.gguf` di Qwen4 (27 blocchi, larghezza 1152, 903 MB), dispositivo OpenCL `--sycl 2`, kernel f32 (`cpp/vision.cpp`),
test `sycl_matches_cpu` (`rustico-cli`, `RUSTICO_MMPROJ=… RUSTICO_SYCL_DEVICE=2`). Seconda chiamata di ogni immagine (a caldo).

| immagine | token | patch | SYCL | max |sycl − cpu| |
|---|--:|--:|--:|--:|
| gray 128 | 16 | 64 | 49 ms | 2,6e-6 |
| rainbow 320 | 100 | 400 | 250 ms | 2,2e-5 |
| cb 480 | 225 | 900 | 948 ms | 2,1e-6 |

Riferimento CPU: ~1,2 s ogni 100 patch (circa 12 s per una foto). Cosa è servito (225 token): GEMM a tile 16×16 1,79 s →
tile 64×64 con 4×4 per thread 1,33 s → pesi residenti sul dispositivo nel formato del file (BF16, 0,9 GB; caricarli a ogni
immagine costava ~0,4 s e, poiché liberare un buffer svuota la coda, si serializzava con il calcolo) 0,95 s.
Obiettivo del piano (< 0,3 s per 225 token) non ancora raggiunto: resta il calcolo, cioè il kernel di attenzione (un work-group
per query e testa, scalare) e il GEMM f32 (≈0,9 TFLOP/s); prossimi passi: attenzione a tile, GEMM f16 con il matrix engine.
