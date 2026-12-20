# Baseline SYCL Speculazione v3 (`V0`) — Profilo `verify k=1..4` su Intel Arc Pro B60 (2026-12-20)

- **Branch**: `feature/sycl-spec-150` (base `develop` @ `737fecb`)
- **Hardware**: Intel Arc Pro B60 24 GB VRAM (Battlemage / Xe2), Level Zero (`--sycl 0`), AOT `RUSTICO_SYCL_AOT=bmg`
- **Modello**: `Qwen4-35B-A3B-AutoRound-Q4_0`, `--verify-text PROGRESS.md` (overlap realistico degli esperti)

## 1. Wall time (`rustico bench --verify 1,2,3,4 --verify-reps 16`, `Logits::All` + full D2H)

| Passo | Wall (ms/pass) | Rapporto vs `k=1` | ms/token | Stima con `lm_head` 2-stage (~0,84–0,96 ms, ~3 KB D2H) |
|---|---:|---:|---:|---:|
| `verify k=1` | 10,90 | 1,00× | 10,90 | ~10,4 ms |
| `verify k=2` | 12,76 | 1,17× | 6,38 | ~11,4 ms |
| `verify k=3` | 16,76 | 1,54× | 5,59 | ~12,5 ms |
| `verify k=4` | 19,64 | 1,80× | 4,91 | ~13,5 ms |

*(Nota: in `rustico bench`, `Logits::All` esegue `matvec_q6_k` completo + download D2H da `k × 1 MB` = 2,40 ms a `k=3` e 2,93 ms a `k=4`; nel server reale `verify_argmax`/`verify_top_k` usa `lm_head` a 2 stadi con D2H ≤ 3 KB/riga.)*

## 2. Breakdown GPU puro (`RUSTICO_PROFILE_TG=1 RUSTICO_SYCL_PROFILE=1`, `device ms / 8` per pass)

| Modulo | `k = 1` (ms) | `k = 2` (ms) | `k = 3` (ms) | `k = 4` (ms) | Delta `k=1 → k=4` |
|---|---:|---:|---:|---:|---:|
| `dpas_i8` denso (`12288`, `2048`, `8192`, `64`, `1152`) | 3,43 | 3,51 | 3,57 | **3,64** | +0,21 ms |
| `HC` (`down` + `up_mix` + `combine_norm`) | 1,78 | 1,81 | 1,84 | **1,86** | +0,08 ms |
| `MoE` totale | **2,95** | **3,75** | **4,33** | **4,97** | **+2,02 ms** |
| — `moe_dpas_gu` | 1,24 | 1,68 | 2,00 | 2,37 | +1,13 ms |
| — `moe_dpas_dn` | 0,72 | 0,96 | 1,11 | 1,31 | +0,59 ms |
| — `moe_route_pack` (64T, 20 barriere WG!) | **0,59** | **0,65** | **0,71** | **0,76** | +0,17 ms |
| — `matvec_f32 256×2048` (router gate!) | **0,32** | **0,41** | **0,42** | **0,41** | +0,09 ms |
| — `moe_combine` | 0,09 | 0,10 | 0,11 | 0,11 | +0,02 ms |
| `DeltaNet` (`dn_delta_norm_gate` + `dn_conv_l2`) | 0,44 | 0,54 | 0,64 | **0,75** | +0,31 ms |
| `QSA` (`attend_dense` + `prep` + `rope` + `pool`) | 0,31 | 0,48 | 0,62 | **0,65** | +0,34 ms |
| `lm_head` (2-stage nel server reale) | 0,84 | ~0,88 | ~0,92 | **0,96** | +0,12 ms |
| **Totale GPU stimato (server reale)** | **~9,85 ms** | **~11,0 ms** | **~11,9 ms** | **~12,8 ms** | **+2,95 ms** |

## 3. Baseline server live (`develop` @ `737fecb`, `--sycl 0 --ctx 8192`)

- **Greedy (`temperature = 0`)**: `plain` warm **95,2–95,5 tok/s**; `--spec mtp` auto **98,5 mediana (`code` 133,0 picco)**; `--spec mtp --spec-force` **105,2 mediana**.
- **Playground default (`temperature = 0.7, top_p = 0.95, top_k = 40`)**: `--spec mtp --spec-force` **104,9–108,4 tok/s** (`41,7–42,9%` acceptance).
