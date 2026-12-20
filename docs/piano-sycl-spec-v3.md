# Piano SYCL Speculazione & Throughput v3 (`V0`–`V5`)

Obiettivo: superare il tetto dei ~105 tok/s su Intel Arc Pro B60 (24 GB, Level Zero `--sycl 0`, `Qwen4-35B-A3B-AutoRound-Q4_0`) portando il decode single-user verso **130–150+ tok/s** sia in greedy sia ai default del Playground (`temperature = 0.7, top_p = 0.95, top_k = 40`), senza perdita di qualità (greedy bit-identico; `temperature > 0` matematicamente esatto via Leviathan et al. 2023).

Branch di lavoro: `feature/sycl-spec-150` (staccato da `develop` @ `737fecb`).

## Diagnosi da misura reale (`V0`, `docs/bench/2026-12-20-sycl-spec-v3-baseline.md`)

- **Plain decode (`M = 1`)** è già al muro fisico della banda VRAM della B60: `rustico` **95,5 tok/s** (10,47 ms/tok) vs Xenithium **94,6–96,2 tok/s** (10,5 ms/tok).
- La GPU in `verify` con `lm_head` a 2 stadi impiega **~9,85 ms (`k=1`)**, **~11,0 ms (`k=2`)**, **~11,9 ms (`k=3`)**, **~12,8 ms (`k=4`)**.
- Il divario rispetto a Xenithium MTP (`130–157 tok/s`, passo 13,8–14,5 ms, 2,28 tok/passo) sta in **4 punti esatti**:
  1. **MTP draft head troppo costoso**: ogni step MTP esegue il `lm_head` completo su 248.320 righe (`0,85 ms × 3 = 2,55 ms` + 3× `mtp_block` ~1,05 ms + 3 sync host ≈ **~4,1 ms** per 3 draft, contro ~1,5 ms di Xenithium).
  2. **Router MoE (`matvec_f32 256×2048`) + `rsycl_moe_route_pack` (20 barriere WG)**: insieme valgono **0,91 ms** (`k=1`) e **1,17 ms** (`k=4`) per passo, di cui ~0,65–0,85 ms sono eliminabili su *ogni* passo (plain + verify).
  3. **Scheduler `spec_k` e Prompt-Lookup**: con `--spec-force`, `a.spec_k` crolla a `1` ad ogni `m == 0`; `ngram` cerca solo lunghezza fissa `n` e non usa prompt-lookup a suffisso variabile (2..6) combinato con MTP.
  4. **Accettazione a `temperature = 0.7` (`42%`)**: la catena lineare MTP diverge al primo bivio probabile; un piccolo albero (mini-tree 4–6 nodi verificati in un singolo pass XMX) aumenta l'accettazione mantenendo la distribuzione esatta.

---

## Fasi del piano

### V0 — Baseline e profilo microsecondo di `verify k=1..4` su B60 *(completato)*
- Profilo GPU (`RUSTICO_PROFILE_TG=1 RUSTICO_SYCL_PROFILE=1`) + wall time (`--verify 1,2,3,4 --verify-text PROGRESS.md`) salvati in `docs/bench/2026-12-20-sycl-spec-v3-baseline.md`.

### V1 — Fast MTP Draft Head (`W4G128` 1-stage / sub-vocab, 0 MB VRAM extra)
- **V1.1**: Aggiungere `Backend::matmul_draft_argmax` e `Backend::matmul_draft_top_k` (default fallback a `matmul_argmax`/`matmul_top_k`), implementati su `SyclBackend` riusando la matrice `LmHead2Stage` W4G128 già residente in VRAM:
  - Kernel 1-stage `W4G128` senza Stage 3 `Q6_K` + supporto sub-vocab (`0..draft_vocab` + finestra EOS/speciali `s0..s0+128`, configurabile/A-B testabile con `RUSTICO_MTP_DRAFT_VOCAB`, default `65536` o `0` full W4G128 in base al benchmark reale su B60).
  - Nota di correttezza: il drafter non altera MAI la distribuzione target (`verify` usa sempre `Q6_K` esatto → greedy bit-identico, `temp > 0` esatto Leviathan).
- **V1.2**: Usare `matmul_draft_argmax` / `matmul_draft_top_k` in `Model::mtp_draft` / `Model::mtp_draft_sampled` e ottimizzare `mtp_advance` (evitare lavoro ridondante sul token `last` se già calcolato / ridurre sync).
- **Target**: `draft_ms` da ~1,3–1,5 ms/tok → **< 0,55 ms/tok** (`k=3` in ~1,6 ms), +12–20 tok/s immediati.

### V2 — Riduzione latenza `verify` e `plain` (Router ESIMD + `moe_route_pack` 1-SG + `qsa_attend_dense`)
- **V2.1 (`rsycl_moe_route_pack` 1-SG)**: riscrivere il kernel di routing con **1 sub-group (16 lane) per token** (`16` esperti/lane per `n_expert = 256`, chiavi ordinate o f32 esatto su 16 lane, **0 barriere WG nel loop top-8**, 1 sola barriera per pack degli esperti unici).
  - Target: `14,7–19,1 µs` → **~4–5 µs/layer** (`−0,45 / −0,60 ms` per passo su plain e verify).
- **V2.2 (Router MoE `256×2048` ESIMD)**: accelerare `gate_inp` (`F32` → `BF16` repacked o kernel ESIMD `xmx::dpas<8, M>` / `float4` coalesced) per portarlo da `8,0–10,3 µs` → **~3,5 µs/layer** (`−0,20 / −0,28 ms` per passo). Verificare tolleranza e identità greedy/PPL.
- **V2.3 (`qsa_attend_dense` multi-riga & `moe_dpas` verify tuning)**: ottimizzare `qsa_attend_dense` su `n = 2..4` (`54,5 µs` → `< 35 µs`) e verificare caching/KS di `moe_dpas_gu/dn` su `n = 2..4`.
- **Target**: plain decode **95,5 → ~100–102 tok/s**; `verify k=4` **−0,8 / −1,2 ms**.

### V3 — Scheduler ibrido Prompt-Lookup (suffissi 2..6) + MTP + `k*` adattivo fluido
- **V3.1 (Prompt-Lookup variabile)**: in `rustico-spec` / `scheduler.rs`, aggiungere ricerca del suffisso più lungo (`L = 6, 5, 4, 3, 2`) nella finestra recente (`<= 4096` token) del contesto attivo (`O(L)` con scansione veloce o indice leggero, costo < 10 µs CPU, 0 GPU).
  - Se il lookup trova un match (`>= 2` token, o `>= 1` ad alta confidenza), propone la bozza gratis; se il match è corto (`< k*`) e MTP è attivo, può estenderla con MTP oppure cedere a MTP.
- **V3.2 (`k*` adattivo senza oscillazione)**: sostituire il collasso `a.spec_k /= 2` ad ogni `m == 0` con la profondità ottima calcolata da `SpecCosts::best_draft_for` (basata su EMA di `α`, `decode_ms`, `draft_ms`, `verify_extra_ms`; con `--spec-force` impone `k >= 1` invece di forzare `a.spec_k` che oscilla a `1`).
- **Target**: +10–25 tok/s su codice/edit/JSON/chat; eliminazione dell'oscillazione `k=1` a `temp=0.7`.

### V4 — Mini-Tree MTP per `temperature > 0` *(valutazione e implementazione mirata)*
- Al passo 1 di `mtp_draft_sampled`, se la massa di probabilità del top-1 è `< 0,75`, espandere i top-2 rami (albero 4 nodi: root → `{a, b}` + continuazioni `{a→a1, b→b1}`) con maschera causale ad albero (`parent[]`) in `verify` e tree speculative sampling esatto.
- Verificare con test statistico (TVD < 0,015 su 40k campioni) e benchmark live a `temp = 0.7`.

### V5 — Validazione finale, benchmark comparativo e chiusura
- `stream_bench.py --runs 2` (greedy) + suite Playground (`temperature=0.7, top_p=0.95, top_k=40`) + `rustico bench --verify 1,2,3,4`.
- Salvataggio risultati in `docs/bench/2026-12-20-sycl-spec-v3.md`, aggiornamento `PROGRESS.md` e `MILESTONES.md`.
- Tutti i test workspace + `rustico-sycl` AOT su B60 + `clippy -D warnings` + `fmt --check` verdi.
- Merge in `develop` (senza push) e avvio del server locale sulla B60.
