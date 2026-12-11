# ADR-005 — Stack Intel (piano futuro)

- Stato: **proposta** (2026-12-11), pianificazione: nessun codice Intel-specifico scritto
- Riferimenti: ADR-004 (Vulkan come secondo backend), MILESTONES M11/M12

## Contesto

Sul computer di sviluppo c'è una iGPU Intel UHD (TGL GT1) con driver Mesa ANV e loader Vulkan; non ci
sono oneAPI, `icpx`, Level Zero né una GPU Arc. Lo spike di M11 ha già eseguito un matvec Q8_0 su
quella iGPU via Vulkan. Quello che segue è un piano, non una misura: le prestazioni su Arc non sono
state provate da nessuna parte.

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

1. **Intel passa da Vulkan.** Nessun backend Intel separato finché non c'è un dato che lo giustifichi.
2. Le ottimizzazioni Intel-specifiche vivono dentro il backend Vulkan, scelte a runtime dalle capacità
   del dispositivo (non dal nome del vendor): `dp4a` dove c'è l'estensione, matrici cooperative dove
   il driver le annuncia, dimensione di subgroup richiesta (16/32) quando è controllabile.
3. **Memoria unificata**: il planner (`rustico-moe/plan.rs`, da parametrizzare per backend come in
   ADR-004) deve conoscere la iGPU: pesi in memoria host visibile dal dispositivo, nessuna cache VRAM
   degli esperti, nessuna copia PCIe.
4. **SYCL solo con un dato in mano**: su una Arc fisica si misura il backend Vulkan contro il
   backend SYCL di llama.cpp sullo stesso modello; si valuta SYCL/Level Zero solo se Vulkan resta sotto
   una soglia concordata (proposta: < 70% di llama.cpp SYCL in decode e in prefill).
5. Prerequisito: l'hardware. Senza una Arc (o accesso a una) i passi 2–4 si fermano alla verifica di
   correttezza sull'iGPU.

## Rischi

- L'iGPU condivide la banda con la CPU che già serve gli esperti freddi: potrebbe non battere la CPU.
  Il primo test è questo, prima di ottimizzare qualunque kernel.
- Le matrici cooperative su ANV dipendono dalla versione di Mesa e dalla generazione della GPU.
- Il decode di questo modello è limitato dalla banda, non dal calcolo (vedi D-040): XMX conta
  soprattutto per il prefill.
