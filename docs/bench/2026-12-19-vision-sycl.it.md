# Torre di vision sulla Arc Pro B60 (SYCL, piano V1), 2026-12-19

*Italiano · [English](2026-12-19-vision-sycl.md)*

`mmproj-BF16.gguf` di Qwen4 (27 blocchi, larghezza 1152, 903 MB), dispositivo OpenCL `--sycl 2`, kernel f32 (`cpp/vision.cpp`),
test `sycl_matches_cpu` (`rustico-cli`, `RUSTICO_MMPROJ=… RUSTICO_SYCL_DEVICE=2`). Seconda chiamata di ogni immagine (a caldo).

| immagine | token | patch | SYCL | max |sycl − cpu| |
|---|--:|--:|--:|--:|
| gray 128 | 16 | 64 | 52 ms | 2,6e-6 |
| rainbow 320 | 100 | 400 | 197 ms | 2,2e-5 |
| cb 480 | 225 | 900 | 481 ms | 2,1e-6 |

Riferimento CPU: ~1,2 s ogni 100 patch (circa 12 s per una foto). Cosa è servito (225 token): GEMM a tile 16×16 1,79 s →
tile 64×64 con 4×4 per thread 1,33 s → pesi residenti sul dispositivo nel formato del file (BF16, 0,9 GB; caricarli a ogni
immagine costava ~0,4 s e, poiché liberare un buffer svuota la coda, si serializzava con il calcolo) 0,95 s →
attenzione in forma flash (softmax online, 32 query per tile: da 625 a 168 ms) 0,50 s → passo di k a 32 nel GEMM 0,48 s.
Ora: lineare 291 ms (≈2,5 TFLOP/s in f32), attenzione 168 ms (`RUSTICO_VIT_TIMING=1`).
Obiettivo del piano (< 0,3 s per 225 token) non raggiunto: resta il GEMM f32; il passo successivo è un GEMM f16 con il matrix engine
(joint_matrix), da validare sulla precisione (oggi 2e-5 contro la CPU). Meglio della versione CUDA (0,9 s per 225 token).

## f16 sul matrix engine (`RUSTICO_VIT_XMX=1`): non più veloce, spento di default
`joint_matrix` fp16 → fp32 (16×16×16, la B60 lo offre) per i GEMM dei blocchi e del proiettore, con attivazioni e pesi convertiti in
f16 sul dispositivo. Funziona, ma: la precisione è un errore relativo da 4e-4 a 7e-3 sul valore massimo contro la CPU (f32: 2e-5) e il
tempo non migliora (225 token: parte lineare 280–314 ms contro 291 ms in f32, con una tile 16×16 per sub-group e con 32×32 per
sub-group). Il costo non è l'MMA ma alimentarla: la tile dei pesi si impacchetta dalla memoria globale con un load a 32 bit per lane
a passo `k`, in più la copia f32→f16 delle attivazioni e BF16→f16 di ogni peso a ogni uso. Perché convenga: pesi residenti in f16 già
nel layout impacchettato (VNNI), attivazioni convertite una volta per blocco, tile A e B in memoria locale con load coalesciati.
Da riaprire con quel disegno.
