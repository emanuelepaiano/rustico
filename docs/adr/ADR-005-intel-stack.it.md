# ADR-005 — Stack Intel (piano futuro)

*Italiano · [English](ADR-005-intel-stack.md)*

- Stato: **proposta**, rivista il 2026-12-11 dopo che l'utente ha detto di avere una Arc Pro B60 e di voler usare anche SYCL; nessun codice Intel-specifico scritto
- Riferimenti: ADR-004 (Vulkan come secondo backend), MILESTONES M11/M12

## Contesto

Sul computer di sviluppo c'è una iGPU Intel UHD (TGL GT1) con driver Mesa ANV e loader Vulkan; non ci
sono oneAPI, `icpx`, Level Zero né una GPU Arc. Lo spike di M11 ha già eseguito un matvec Q8_0 su
quella iGPU via Vulkan. Quello che segue è un piano, non una misura: le prestazioni su Arc non sono
state provate da nessuna parte.

## Aggiornamento: hardware disponibile

L'utente possiede una **Intel Arc Pro B60** (Battlemage / Xe2, XMX, 24 GB; non è montata nel computer
di sviluppo attuale, dove `lspci` mostra solo l'iGPU Intel e la RTX 3060). Ho letto "BattleImage/XE
SYCL" come *Battlemage / Xe con SYCL*: se intendeva altro, correggere questa riga. Conseguenze:
l'hardware per misurare c'è, quindi la soglia della decisione 4 non è più un cancello ma un
confronto da fare; SYCL entra nel piano come secondo percorso Intel, accanto a Vulkan. L'ordine
voluto dall'utente: backend Intel **prima** di ROCm.

## Aggiornamento 2026-12-11: B60 collegata, prime misure

La B60 è ora nella macchina di sviluppo (driver `xe`, Mesa 26.1.6 ANV, Vulkan 1.3): 24 GB, subgroup 16..32, fp16/int8/dot product, 6 forme di cooperative matrix
(fp16 e sint8). Un matvec Q8_0 scritto a mano in GLSL, nel layout GGUF originale e senza ottimizzazioni, raggiunge 335–371 GB/s di pesi
(`docs/bench/2026-12-11-vulkan-b60-matvec-q8_0.it.md`): Vulkan è un percorso credibile sulla B60, quindi si procede con M12. SYCL (M13) resta da decidere col confronto
della decisione 3. Strumenti non presenti: oneAPI, Level Zero, `glslc`; GLSL si compila con `shaderc` (crate Rust).

## Fasce hardware

| Fascia | Memoria | Matrici | Note per rustico |
|--------|---------|---------|------------------|
| iGPU (UHD, Iris Xe) | condivisa con la RAM di sistema | niente XMX; `dp4a` sì | gli esperti MoE sono già in RAM: zero-copy, ma la banda è quella della CPU |
| Arc discrete (Alchemist, Battlemage) | 8–16 GB dedicati | XMX | il caso interessante: più VRAM della 3060 da 6 GB |
| Data Center GPU / Gaudi | — | — | fuori ambito |

## Opzioni di stack

| Opzione | Pro | Contro |
|---------|-----|--------|
| **Vulkan** (già scelto in ADR-004) | un solo backend per AMD/Intel/NVIDIA; funziona oggi sull'iGPU di sviluppo; `VK_KHR_shader_integer_dot_product` (dp4a) e `VK_KHR_cooperative_matrix` (XMX) dove il driver li espone | prestazioni dipendenti dal driver; ottimizzare per XMX richiede il codice per matrici cooperative |
| **SYCL / oneAPI (DPC++, oneMKL)** | stack ufficiale Intel, llama.cpp ha un backend SYCL come riferimento di confronto | toolchain pesante (oneAPI) come dipendenza di build; il Rust ci parla solo via libreria C++ + FFI; un terzo insieme di kernel |
| **Level Zero diretto** | controllo di memoria e code come CUDA driver API | niente compilatore di kernel incluso (SPIR-V da produrre altrove); ancora un backend a sé |
| **OpenVINO** | ottimo per modelli interi | lavora sul grafo del modello, non su kernel scritti a mano su GGUF/MoE con offloading: non si adatta |
| **OpenCL** | portabile | in declino sui driver Intel recenti; niente vantaggi sul Vulkan |

## Decisione proposta

1. **Due percorsi su Intel, in quest'ordine**, entrambi dietro il trait `Backend`:
   1. **Vulkan** (ADR-004): backend portabile, il primo da portare a "correttezza = riferimento CPU".
   2. **SYCL/oneAPI** (DPC++, `joint_matrix` per XMX, oneMKL per le matmul dense): backend solo-Intel,
      pensato per sfruttare Xe2 al massimo; riferimento di confronto è il backend SYCL di llama.cpp.
2. **Integrazione di SYCL con Rust**: i kernel si compilano con `icpx` in una libreria condivisa C++
   con un'interfaccia C piatta (alloc, upload, un entry point per op/blocco), chiamata da un crate
   `rustico-sycl` via FFI; `build.rs` la costruisce se trova oneAPI (feature `sycl`, spenta di
   default, come `cuda`). Nessun tipo SYCL fuori da quel crate (regola 5 di AGENTS.md, estesa).
3. **Condivisione del lavoro**: la parametrizzazione di `plan.rs`, i golden test dei blocchi e il
   riferimento CPU sono comuni; i kernel no. Prima di scrivere il secondo percorso si fa un
   confronto per decidere quanto investire: stesso modello, stessa B60, Vulkan contro SYCL, in
   `docs/bench/`. Se uno dei due è chiaramente dietro (proposta: < 70% dell'altro in decode e
   prefill) si ferma lì e si tiene il più veloce come percorso Intel di riferimento.
4. Ottimizzazioni Intel dentro Vulkan: `dp4a`, matrici cooperative, subgroup richiesto, scelti a
   runtime dalle capacità del dispositivo. Dentro SYCL: `joint_matrix` e `reqd_sub_group_size`.
5. **Memoria**: la B60 ha 24 GB, molto più della 3060 da 6 GB: il planner deve poter tenere in VRAM
   molti più esperti (e forse quasi tutto un modello quantizzato piccolo), quindi la strategia di
   offload cambia per backend, non solo i numeri. L'iGPU resta il caso a memoria unificata.
6. **ROCm viene dopo** Intel, come da richiesta; vale ADR-004 per i suoi prerequisiti.

## Rischi

- L'iGPU condivide la banda con la CPU che già serve gli esperti freddi: potrebbe non battere la CPU.
  Il primo test è questo, prima di ottimizzare qualunque kernel.
- Le matrici cooperative su ANV dipendono dalla versione di Mesa e dalla generazione della GPU.
- Più backend = più superficie da mantenere: il vincolo è di tenere i kernel Intel in due soli posti
  (`rustico-vulkan`, `rustico-sycl`) e di avere golden test identici per entrambi.
- Il decode di questo modello è limitato dalla banda, non dal calcolo (vedi D-040): XMX conta
  soprattutto per il prefill.
