# Righe Engram in anticipo su Vulkan, e cosa cambia su CUDA da 12 GB in su (2026-12-23)

- **Branch**: `feature/sycl-qwen4-b60-perf`
- **Hardware**: Intel Arc Pro B60 24 GB (`--vulkan 2`); RTX 3060 Laptop 6 GB (CUDA); Engram (20 GB) su NVMe

## 1. Vulkan

`VkBackend` leggeva la tabella una pagina alla volta, come SYCL prima del 22/12. Ora usa la stessa cache di righe
(`EngramRows`), chiede le righe in anticipo e rispetta `--engram-cache`. Il calcolo delle righe da chiedere è in
`rustico_backend::host::hash_rows_ahead`, comune a CUDA, SYCL e Vulkan.

`Qwen4-35B-A3B-B60-Q4_K`, `serve --ctx 32768`, greedy, tabella tolta dalla page cache prima di ogni avvio (una prova
per riga):

| Prova | Prima | Dopo | |
|---|--:|--:|--:|
| prefill, 1.704 token | 138 tok/s (12,39 s) | 160 tok/s (10,62 s) | +16% |
| prefill, 3.178 token | 140 tok/s (22,69 s) | 151 tok/s (21,08 s) | +8% |
| decode `code` / `essay`, prima richiesta | 23,7 / 23,6 | 24,1 / 23,5 | invariato |

Testo identico (stesso MD5) in tutte le prove. Il guadagno è di 1,6–1,8 s a prompt: il resto del tempo è negli shader,
quindi su Vulkan il disco non è più il limite. Sulla B60 conviene SYCL.

## 2. CUDA: avvio a freddo (RTX 3060 6 GB)

CUDA chiedeva già le righe in anticipo. A freddo il costo è un altro: gli esperti letti dal file a page fault sparsi.
`GSQ-RCO-IQ3_XXS`, `--ctx 16384`, modello tolto dalla page cache, prompt da 8.798 token:

| | Avvio | 1ª richiesta | 2ª richiesta |
|---|--:|--:|--:|
| default | 11 s | 202 tok/s (43,6 s) | 831 tok/s (10,6 s) |
| `--pre-fault` | 20 s | **808 tok/s (10,9 s)** | 881 tok/s (10,0 s) |

## 3. CUDA: piani di memoria oltre i 6 GB

Uscita di `rustico inspect --vram-budget … --ctx 32768` (KV q8_0). **Sono piani, non misure**: qui c'è solo la 6 GB.

| Budget VRAM | Esperti in VRAM, IQ3_XXS | Esperti in VRAM, Q4_0 |
|---|--:|--:|
| 5,6G (scheda da 6 GB) | 21% | 15% |
| 11,4G (12 GB) | 73% | 49% |
| 15,4G (16 GB) | 100% | 73% |
| 23,4G (24 GB) | 100% | 100% |

RAM richiesta: circa 12,8 GB con IQ3_XXS, 18,5 GB con Q4_0.

Dal codice:

- La CLI sceglie sempre `ExpertPlacement::Hybrid` (`crates/rustico-cli/src/gpu.rs`), anche quando il piano dice 100%.
  `ExpertPlacement::Vram` esiste nel backend ma la CLI non lo usa mai.
- Con `Hybrid` e tutto in VRAM restano costi inutili: la cache parte vuota senza `--expert-stats` e in decode si
  riempie di un esperto per layer a passo; le attivazioni tornano all'host a ogni layer; il modello resta anche in RAM.

Da fare, in ordine:

1. **16 GB e oltre**: usare `Vram` quando il piano arriva al 100%. Correttezza verificabile qui su un modello troncato;
   la velocità solo su una scheda adatta.
2. **12 GB**: riempire la cache all'avvio anche senza `--expert-stats`, e provare `max_uploads_per_layer` > 1
   (`RUSTICO_MAX_UPLOADS`), poi rimisurare MTP: con più esperti in VRAM la verifica costa meno.
