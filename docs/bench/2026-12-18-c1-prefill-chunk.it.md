# 2026-12-18 — C1: pezzi di prefill più grandi su CUDA (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-c1-prefill-chunk.md)*

Voce C1 di `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, piano: 58 slot di esperti per layer, KV in
VRAM. Stato termico non pulito (GPU 74–85 °C, governor `powersave`, D-029): contano i rapporti, non gli assoluti.

## `rustico bench --pp N --tg 0 --depth 0 --batch B --ctx 8192|16384`

| pp | batch | pp tok/s | VRAM usata |
|--:|--:|--:|--:|
| 4096 | 512 | 250,1 | 2,64 GB |
| 4096 | 1024 | 402,5 | 2,84 GB |
| 4096 | 2048 | 531,9 | 3,21 GB |
| 4096 | 4096 | **645,1** | 3,91 GB |
| 8192 | 512 | 256,8 | 2,71 GB |
| 8192 | 4096 | 556,1 | 3,99 GB |
| 8192 | 8192 | 588,8 | 5,36 GB |

Ogni esperto mancante dalla cache viene caricato una volta per pezzo qualunque sia il pezzo, quindi il costo di
upload per token scende con il pezzo. 4096 dà quasi tutto il guadagno (2,2–2,6×) per 1,3 GB di VRAM in più; 8192
aggiunge poco e riempie quasi la scheda.

## Modifica

- `SchedulerConfig::idle_chunk`: token di prompt per passata di prefill **quando nessuna sequenza sta
  generando**; con altre sequenze in decode il pezzo resta `prefill_chunk` (`--batch`, 512) per non bloccarle (un
  pezzo da 4096 dura ~7 s).
- `rustico serve --idle-batch N` (default 4096 su CUDA, `--batch` altrove; se i buffer non entrano ripiega su
  `--batch`). Dimensiona anche il workspace. Con la prefix cache attiva i pezzi finiscono comunque sui confini dei
  suoi blocchi (`--prefix-block`, 1024).
- Il piano di memoria continua a contare i buffer per `--batch` 512; il surplus (~1,3 GB) viene dalla VRAM libera
  che il piano lascia (misurata sopra). `rustico inspect --batch 4096` mostra il costo di contarlo nel piano:
  cache esperti dal 23,4% al 15,4% dei byte. Non fatto (rallenterebbe il decode); da fare con l'idea «la cache
  presta VRAM al prompt» di C1(b).

## Server, prompt da 7120 token (`/v1/completions`, 1 token in uscita)

Prima coppia: 31,8 s (`--idle-batch 0`, cache dei file fredda) → 23,4 s (4096). Poi, con throttling (85 °C):
4096: 22–38 s, 0: 30–75 s. Direzione chiara, entità rumorosa; la tabella del bench è la misura affidabile.

## Controlli

- `cargo test --release -p rustico-engine -p rustico-server -p rustico-cli` verde (nuovo test
  `idle_chunk_is_used_only_while_nothing_generates`), clippy `-D warnings` pulito.
- Testo greedy: un pezzo di altra misura arrotonda diversamente (D-049) e un quasi-pareggio può cambiare un
  token: già a `--idle-batch 0` la prima richiesta (prefill) e la seconda (checkpoint del prompt) differivano.
  Golden CUDA non rieseguiti in questo passo (non passano da `serve`).

## Non fatto

- C1(b): il planner che sceglie il pezzo e la cache che presta slot al prompt; C1(c) anello di upload in byte.
- Golden CUDA (`--features golden`) e una ripetizione a freddo.
