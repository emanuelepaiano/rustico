# 2026-12-18 — C8: what CUDA graphs could win in decode — measured, not built (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-c8-cuda-graphs.it.md) · English*

Item C8 of `docs/piano-cuda.md` (D-035). `nsys profile --trace cuda rustico bench --pp 0 --tg 64 --depth 0 --ctx 4096
--cpu-threads 6` (19.4 tok/s under the profiler); kernel timeline from the SQLite export, steady second half of the
trace (~34 tokens).

| | per token | share of the span |
|--|--:|--:|
| span (wall) | ~33 ms | 100% |
| GPU kernels running | ~15.7 ms | 47% |
| gaps > 0.2 ms (GPU waits for the CPU experts and the routing round trip) | ~12.9 ms (866 gaps in the half) | 39% |
| small gaps ≤ 0.2 ms (launch overhead, median 0.7 µs, 53 331 gaps) | ~4.7 ms | 14% |

About 1,600 kernels per token. The plan's rule was to build graphs only if the time between kernels exceeds ~1 ms
per token: it does (4.7 ms, 14%), but that is the ceiling, and three things keep the reachable part well below it:

1. **Addresses.** A replayed graph reuses the pointers it captured. Every scratch buffer of the decode comes from the
   pool and moves from token to token; stable addresses mean pre-allocated workspaces, which D-041 measured as not
   worth it and which would touch every op of `CudaBackend`.
2. **Shapes.** The expert part of a layer (grouped matvec over the GPU-resident experts, with a pointer table) has a
   different number of pairs every token; only the dense parts (attention, DeltaNet, router, shared expert, combine)
   have fixed shapes and could be graphs, one per segment between two host round trips (2 per layer, 80 per token).
3. **The CPU wait stays.** The 39% waiting for the CPU experts is the bottleneck (as in `docs/budget-decode.md`);
   a graph does not shorten it. Strata hides it with a doorbell kernel and a host that never leaves the loop — a
   different execution model.

Estimate of what is reachable: at most half of the 4.7 ms, i.e. ~2 ms of 33 (6%), for a change that touches all
ops. **Not built.** D-035 stays open as "measured: ≤ 6%, needs stable workspaces".
