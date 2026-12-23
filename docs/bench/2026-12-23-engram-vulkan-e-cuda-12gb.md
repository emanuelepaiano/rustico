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

Dal codice, prima di oggi: la CLI sceglieva sempre `ExpertPlacement::Hybrid`, anche con il piano al 100%.
Vedi §4.

## 4. CUDA: tutti gli esperti in VRAM

`run`, `serve` e `bench` usano `ExpertPlacement::Vram` quando il piano ci sta (`PlanOptions::experts_vram`),
altrimenti la cache ibrida come prima. Con `--expert-cache` o `--kv-offload ram` si resta sull'ibrida.
Senza cache non ci sono slot da prestare ai prompt grandi: il piano riserva la memoria di una passata, e `serve`
prende il batch a riposo più grande che entra (8192, 4096, 2048, 1024 o 512).

Piani, KV q8_0 (**non misure**):

| Budget VRAM | Modello | Contesto | Esito | VRAM | RAM |
|---|---|---|---|--:|--:|
| 15,4G | IQ3_XXS | 32k | solo GPU, batch 4096 | 15.709 MiB | 1.226 MiB |
| 15,4G | IQ3_XXS + MTP | 32k | solo GPU, batch 2048 | 15.661 MiB | 1.226 MiB |
| 15,4G | IQ3_XXS + MTP | 64k | ibrida | — | 13.206 MiB |
| 23,4G | IQ3_XXS + MTP | 64k | solo GPU, batch 8192 | 17.589 MiB | 1.226 MiB |
| 23,4G | Q4_0 + MTP | 64k | solo GPU, batch 8192 | 23.289 MiB | 1.226 MiB |
| 5,6G e 11,4G | entrambi | 32k e 64k | ibrida | | |

Misure sulla 6 GB, **primi 8 layer** del modello IQ3_XXS (`crates/rustico-cuda/tests/resident.rs`), budget uguale al
piano, 4096 token di prefill e 48 passi, media di 3 esecuzioni:

| | Solo GPU | Ibrida, cache piena |
|---|--:|--:|
| prefill a freddo, batch 512 | 3.622 tok/s | 2.847 tok/s |
| prefill a freddo, batch 2048 | 4.749 tok/s | 3.345 tok/s |
| prefill a regime, batch 512 / 2048 | 4.058 / 5.039 | 4.035 / 4.898 |
| decode a regime | 5,01–5,14 ms a passo | 5,04–5,18 ms a passo |
| picco VRAM / budget, batch 2048 | 3.104 / 3.392 MiB | |

- **A regime le due modalità vanno uguali.** Il vantaggio è alla prima richiesta (+27% e +42%), nella RAM, e nel non
  avere mai esperti calcolati su CPU.
- Logit identici bit per bit nei batch da 8 e nei passi singoli. Nei prefill grandi le due modalità differiscono
  quanto due esecuzioni della stessa (somme in ordine non fisso).
- Modello intero, e avvio dalla CLI in questa modalità, non provati: serve una scheda da 16 GB o più.

6 GB, modello intero, `--ctx 64000 --cache-type-k q4_0 --pre-fault --spec mtp --spec-force`: resta ibrida, 49–52 tok/s
su risposte da 300 token, prompt da 8.796 token a 801–867 tok/s.

## 5. Da fare per i 12 GB

Riempire la cache all'avvio anche senza `--expert-stats`, provare più caricamenti per layer (`RUSTICO_MAX_UPLOADS`)
e rimisurare MTP. Gli effetti vanno misurati su una scheda da 12 GB.
