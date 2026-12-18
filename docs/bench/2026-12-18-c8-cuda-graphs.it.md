# 2026-12-18 — C8: cosa potrebbero guadagnare i CUDA graph nel decode — misurato, non costruito (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-c8-cuda-graphs.md)*

Voce C8 di `docs/piano-cuda.md` (D-035). `nsys profile --trace cuda rustico bench --pp 0 --tg 64 --depth 0 --ctx 4096
--cpu-threads 6` (19,4 tok/s sotto il profiler); linea temporale dei kernel dall'export SQLite, seconda metà stabile
della traccia (~34 token).

| | per token | quota dello span |
|--|--:|--:|
| span (parete) | ~33 ms | 100% |
| kernel GPU in esecuzione | ~15,7 ms | 47% |
| vuoti > 0,2 ms (la GPU aspetta gli esperti CPU e il viaggio del routing) | ~12,9 ms (866 vuoti nella metà) | 39% |
| vuoti piccoli ≤ 0,2 ms (costo dei lanci, mediana 0,7 µs, 53 331 vuoti) | ~4,7 ms | 14% |

Circa 1.600 kernel per token. La regola del piano era costruire i grafi solo se il tempo tra i kernel supera ~1 ms per
token: lo supera (4,7 ms, 14%), ma è il tetto, e tre cose tengono la parte raggiungibile ben sotto:

1. **Indirizzi.** Un grafo riprodotto riusa i puntatori catturati. Ogni buffer di scratch del decode viene dal pool e si
   sposta da un token all'altro; indirizzi stabili vogliono workspace preallocati, che D-041 ha misurato non valere la
   pena e che toccherebbero ogni operazione di `CudaBackend`.
2. **Forme.** La parte esperti di un layer (matvec raggruppato sugli esperti in VRAM, con tabella di puntatori) ha un
   numero di coppie diverso a ogni token; solo le parti dense (attenzione, DeltaNet, router, esperto condiviso,
   combine) hanno forme fisse e potrebbero essere grafi, uno per tratto tra due viaggi all'host (2 per layer, 80 per
   token).
3. **L'attesa della CPU resta.** Il 39% di attesa degli esperti CPU è il collo (come in `docs/budget-decode.md`); un
   grafo non lo accorcia. Strata lo nasconde con un kernel «campanello» e un host che non esce mai dal ciclo: un modello
   di esecuzione diverso.

Stima di ciò che si raggiunge: al più metà dei 4,7 ms, cioè ~2 ms su 33 (6%), per una modifica che tocca tutte le
operazioni. **Non costruito.** D-035 resta aperta come «misurato: ≤ 6%, servono workspace stabili».
