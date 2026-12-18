# 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni

*Italiano · [English](2026-12-17-sycl-decode-profile.md)*

Intel Arc Pro B60 24 GB in un **box Thunderbolt 3** (bridge JHL6340, PCIe 3.0 x4 tunnelato), i7-11800H,
oneAPI 2026.2, compute-runtime 1.18. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, modello intero sul dispositivo, page
cache calda. `rustico bench --pp 512 --tg 128` (profondità 0). Branch `feature/sycl-decode-latency`, base
`7ff3765`.

**Numerazione dei dispositivi.** `rustico hw` elenca la B60 due volte: `--sycl 0` è la B60 **via OpenCL**,
`--sycl 2` la stessa scheda **via Level Zero** (1 e 3 sono la UHD integrata). Tutte le cifre SYCL dei
documenti precedenti (`--sycl 0`) sono state misurate su OpenCL.

## Risultato

| build | dispositivo | pp512 tok/s | tg128 tok/s |
|---|---|--:|--:|
| `7ff3765` | 0 (OpenCL) | 254.1 / 464.3 | 36.66 / 38.92 / 39.03 |
| `7ff3765` | 2 (Level Zero) | 70.5 | 17.45 |
| questo lavoro | 0 (OpenCL) | 423.9 / 464.4 | **39.63 / 39.63** |
| questo lavoro | 2 (Level Zero) | **471.9** | **38.49** |

(La prima cifra pp di ogni riga viene da una prima esecuzione a freddo; le esecuzioni tg variano di ~2%.)
L'output greedy di `rustico run --sycl 0 --temp 0 -n 24` è identico byte per byte prima e dopo (md5 del
testo); i golden SYCL (4) passano.

## Profilo del decode con i timestamp del dispositivo

`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 0 --tg 128`: la coda è creata con
`enable_profiling`, ogni comando tiene il suo evento e la chiamata Rust che l'ha accodato, niente viene
svuotato (il vecchio profilo serializzato resta come `RUSTICO_SYCL_PROFILE=drain`).

- **Il dispositivo è occupato 24.3 ms per token** (3113 ms su 128 token), contro **25.2 ms per token di
  tempo reale** in un run normale (39.6 tok/s): la GPU è occupata ~95% del tempo. Invio dall'host,
  latenza di lancio e upload bloccanti insieme costano al massimo ~1 ms per token. Il tempo di inattività
  riportato dal run di profilo non è rappresentativo: con `enable_profiling` il run rallenta a 13.7 tok/s.
- Il collo è quindi **la durata dei kernel**, soprattutto i matvec su matrici con **poche righe**: il
  matvec dà un sub-group da 32 lane a ogni riga, quindi una matrice da 260 righe usa 260 sub-group di un
  dispositivo che ne ospita più di mille, e ciascuno percorre da solo 8192 colonne.

Per token (ms di dispositivo; banda = byte dei pesi / tempo per chiamata):

| kernel, righe × colonne | chiamate/token | ms/token | µs/chiamata | GB/s |
|---|--:|--:|--:|--:|
| matvec Q8_0 260×8192 (hc down_inject) | 80 | **4.30** | 53.7 | 42 |
| matvec Q6_K 248320×2048 (`output`) | 1 | 2.38 | 2384 | 175 |
| matvec Q8_0 8192×256 (hc up) | 80 | 1.31 | 16.4 | 136 |
| matvec Q5_K 12288×2048 (qkv_gate) | 14 | 1.26 | 89.9 | 192 |
| matvec Q8_0 512×2048 (shexp gate/up) | 80 | 1.19 | 14.8 | 75 |
| matvec IQ4_XS 12288×2048 | 10 | 1.11 | 111 | 120 |
| esperti IQ3_S 512×2048 (8 slot) | 36 | 1.02 | 28.4 | 127 |
| esperti IQ3_S 2048×512 (8 slot) | 30 | 1.02 | 33.9 | 106 |
| esperti IQ2_XXS 512×2048 (8 slot) | 10 | 0.69 | 68.6 | **31** |
| matvec F32 1×2048 (gate dello shexp) | 40 | 0.56 | 13.9 | – (una riga) |
| esperti IQ3_XXS 512×2048 (8 slot) | 6 | 0.40 | 67.1 | 46 |
| matvec Q8_0 2048×512 (shexp down) | 40 | 0.36 | 9.0 | 124 |

Gli ~850 piccoli kernel elementari per token (`hc`, `copy`, `swiglu`, `rope`, `dn_*`) durano 0.7–4 µs
ciascuno sul dispositivo: non sono il problema. Le 14.5 upload per token (posizioni RoPE dei 10 layer di
attenzione, posizioni dei blocchi compressi ogni 4 token, righe Engram, riga di embedding) costano poco
su OpenCL ma **dimezzavano il decode su Level Zero**: ogni `memcpy` bloccante sincronizza il motore di
calcolo con il copy engine (con `UR_L0_USE_COPY_ENGINE=0` la build vecchia arrivava già a 38.4 tok/s sul
dispositivo 2).

## Cosa è cambiato

1. **Profilo con timestamp del dispositivo** (`crates/rustico-sycl/src/lib.rs` `prof`, `cpp/ctx.h`
   `rsycl_rec`, `rsycl_prof_tag` / `rsycl_prof_collect`): per chiamata e per forma della matrice, tempo
   occupato del dispositivo, pause fra i comandi, numero di trasferimenti bloccanti/asincroni.
   `rustico bench` con `RUSTICO_PROFILE_TG=1` profila solo la generazione.
2. **Upload asincroni** (`rsycl_upload_async`): i byte vengono copiati in un anello pinned da 8 MiB e la
   copia sul dispositivo viene accodata senza attesa; quando l'anello ricomincia la coda viene svuotata
   una volta (1 giro su 128 token). Li usano tutti i `write_f32` del backend e i buffer delle posizioni RoPE.

## Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3)

Un programma SYCL a parte (non nel repository): 1500 kernel minuscoli su una coda in ordine.

| | OpenCL | Level Zero |
|---|--:|--:|
| lancio diretto, limitato dall'host (µs/kernel) | 3.8–7.8 | 4.0–4.5 |
| riesecuzione di un grafo SYCL (µs/kernel) | – (non supportato) | **1.1** |
| kernel minuscolo + wait (µs) | – | 11 |
| memcpy da 16 B + wait (µs) | 24–25 | 14–17 |

Con il dispositivo già occupato ~95%, un grafo SYCL del decode risparmierebbe al massimo il ~1 ms di
pause residue: non è il prossimo passo.

## Prossimi passi (stime, da misurare)

- **Matvec split-K** per le matrici con poche righe (più sub-group per riga, riduzione in memoria
  locale): Q8_0 260×8192, 512×2048, F32 1×2048, BF16 64/128×2048. Stima −4/−5 ms per token.
- `output` Q6_K da 175 GB/s a ≥ 350: circa −1.2 ms.
- Matvec degli esperti IQ2_XXS / IQ3_XXS a 31–46 GB/s: le tabelle grid e dei segni vengono lette dalla
  memoria globale per ogni valore; portarle in memoria locale.
- llama.cpp sulla stessa scheda per confronto: la build Vulkan richiede `spirv-headers` (non installato).
