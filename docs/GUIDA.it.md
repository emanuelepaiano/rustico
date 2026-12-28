# Guida pratica a rustico

*Italiano · [English](GUIDA.md)*

Installazione, setup, avvio del server, esempi d'uso e tuning su hardware diverso.
Documentazione tecnica (architettura, flussi, API): [tecnica.html](tecnica.html).

> **Cosa è misurato e cosa no.** Le prestazioni citate sono quelle della macchina di riferimento
> (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB DDR4-2933), salvate in [bench/](bench/). Le indicazioni per
> altro hardware nella §7 sono **regole di dimensionamento ragionate, non misure**: verificale con
> `rustico hw` e `rustico bench` prima di fidarti.

## 1. Requisiti

| Cosa | Minimo | Note |
|------|--------|------|
| OS | Linux x86-64 | provato su Pop!_OS 24.04 |
| GPU | NVIDIA con ≥ 6 GB, driver con CUDA 12.x | provato RTX 3060 Laptop (sm_86); altre architetture con `CUDA_ARCHS` |
| RAM | 32 GB consigliati | gli esperti del modello (~11.8 GiB) stanno in RAM; la tabella Engram (20.3 GiB) resta su disco |
| Disco | ~35 GB per il modello, SSD NVMe | Engram viene letta a richiesta: un disco lento rallenta i primi token |
| Toolchain | Rust stabile (edition 2024), `nvcc` (CUDA Toolkit) | senza `nvcc` i kernel si compilano a runtime con NVRTC |
| Modello | `Qwen4-35B-A3B` in GGUF, quant `GSQ-RCO-IQ3_XXS` (2 file) | il motore legge gli iperparametri dai metadata. Quant supportati: esperti IQ1_M, IQ2_*, IQ3_*, IQ4_XS, Q4_K, Q5_K, Q6_K (kernel CPU); `UD-Q4_K_M` gira a ~27–29 tok/s su questa macchina |

Il percorso solo CPU (`--cpu`) non richiede GPU né CUDA.

## 2. Installazione

Il modo più semplice, con i controlli dei prerequisiti e il rilevamento della GPU:

```bash
git clone <url-del-repository> rustico && cd rustico
make check        # cargo, compilatore C, nvcc, GPU, RAM: dice cosa manca senza compilare
make build        # compila in release; scrive target/release/rustico
make install      # (opzionale) copia il binario in ~/.local/bin
make help         # tutti i comandi: cpu, nvrtc, test, test-cpu, lint, fmt, docker, run-docker
```

`make build` chiama [scripts/build.sh](../scripts/build.sh), che sceglie da solo:

| Situazione trovata | Cosa fa |
|--------------------|---------|
| GPU NVIDIA e `nvcc` | build CUDA, con l'architettura letta da `nvidia-smi` (es. `sm_86`) |
| GPU ma niente `nvcc` | build con NVRTC: i kernel si compilano all'avvio (più lento a partire) |
| nessuna GPU | build solo CPU, da usare con `--cpu` |

Opzioni dello script (senza Make: `scripts/build.sh --help`): `--cpu`, `--nvrtc`, `--archs 86,89`, `--check`, `--install`.
Prerequisiti: Rust stabile (<https://rustup.rs>), un compilatore C (`sudo apt install build-essential`) e, per i kernel
ottimizzati, il CUDA Toolkit. Il primo build impiega alcuni minuti (compila anche i kernel); i successivi sono incrementali.

A mano, se preferisci cargo:

```bash
cargo build --release                        # kernel per sm_86 (default)
CUDA_ARCHS=86,89 cargo build --release       # 30xx + 40xx (l'ultima architettura include anche PTX per GPU più nuove)
NVCC=/percorso/nvcc cargo build --release    # nvcc in un percorso non standard
RUSTICO_NVRTC=1 cargo build --release        # nessun nvcc: kernel compilati all'avvio con NVRTC
cargo build --release --no-default-features  # solo CPU, nessun CUDA
```

Verifica:

```bash
./target/release/rustico --version
./target/release/rustico hw          # banda RAM, PCIe, VRAM della tua macchina
```

## 2a. Installare da una release (senza compilare)

Ogni release (pagina *Releases* del repository, attuale: **0.3.0**) ha pacchetti per Linux x86_64 in tre
varianti, più `SHA256SUMS`:

| Variante | Pacchetto | Per |
|---|---|---|
| `cpu` | `rustico_0.3.0_amd64.deb`, `rustico-0.3.0-linux-x86_64-cpu.tar.gz` / `.zip` | qualunque macchina, lento (riferimento) |
| `cuda` | `rustico-cuda_0.3.0_amd64.deb`, `…-cuda.tar.gz` / `.zip` | GPU NVIDIA (kernel per sm_75, 80, 86, 89 e PTX per le successive) |
| `sycl` | `rustico-sycl_0.3.0_amd64.deb`, `…-sycl.tar.gz` / `.zip` | Intel Arc / Xe2 (librerie oneAPI incluse) |

```bash
sha256sum -c SHA256SUMS --ignore-missing
sudo apt install ./rustico-cuda_0.3.0_amd64.deb     # installa /usr/bin/rustico; i tre .deb sono in conflitto: uno solo
rustico --version                                    # rustico 0.3.0
# oppure senza installare:
tar xzf rustico-0.3.0-linux-x86_64-cuda.tar.gz && ./rustico-0.3.0-linux-x86_64-cuda/bin/rustico hw
```

I pacchetti non contengono il driver NVIDIA né il runtime di calcolo Intel (Level Zero / OpenCL): si installano
dalla distribuzione (per Intel vedi [sycl-setup.it.md](sycl-setup.it.md)). I pacchetti `cpu` e `cuda` sono costruiti su
Ubuntu 22.04 (`libc6 >= 2.35`); quello `sycl` su Ubuntu 24.04 (`libc6 >= 2.39`).

**Fare i pacchetti da soli** (da un branch o tag di release, in un worktree pulito):

```bash
scripts/package-release.sh release/0.3.0 --variant cpu,cuda,sycl --format deb,tar,zip --out dist
```

`cuda` richiede `nvcc` (`CUDA_ARCHS` cambia le architetture, default `75,80,86,89`), `sycl` richiede oneAPI
(`SYCL_SETVARS`), `deb` richiede `dpkg-deb` e `fakeroot`. Su GitHub il workflow `.github/workflows/release.yml`
fa lo stesso quando si spinge un tag `release-X.Y.Z` e prepara una release in bozza da controllare e pubblicare.

## 2b. Installare e provare su un'altra macchina

### Script del repository

| Script / comando | A cosa serve |
|------------------|--------------|
| `make help` | elenco dei comandi del [Makefile](../Makefile) |
| `make check` · `scripts/build.sh --check` | controlla cargo, compilatore C, `nvcc`, GPU, architettura, RAM; non compila |
| `make build` · `scripts/build.sh` | compila scegliendo CUDA / NVRTC / solo CPU in base alla macchina |
| `make test` · `make test-cpu` | test del workspace con e senza CUDA (non servono modelli: usano modelli finti) |
| `make lint` · `scripts/check.sh [--cpu]` | formattazione, clippy e test come la CI locale |
| `make docker` · `make run-docker …` | immagine e container ([§6](#6-docker)) |
| `rustico hw` | misura banda RAM, PCIe e VRAM della macchina |
| `scripts/openai_client.py` | prova di compatibilità con il client Python ufficiale OpenAI contro un server acceso |
| `scripts/prefix_cache_check.py` | controlla che la prefix cache dia gli stessi testi e un TTFT più basso |
| `scripts/needle.py` | ago nel pagliaio a 16k/32k/64k (richiede il corpus WikiText) |
| `scripts/spec_check.py` | confronto del decoding speculativo (greedy) con e senza |
| `scripts/bench-llamacpp.sh`, `scripts/quant-quality.sh` | riferimenti con llama.cpp (servono la sua build e i modelli) |
| `scripts/gen-*.py` | rigenerano tabelle del codice da llama.cpp: solo per chi sviluppa |

### Sequenza per una macchina nuova

```bash
# 1. Prerequisiti (Ubuntu/Debian; per CUDA serve il driver NVIDIA e il CUDA Toolkit di NVIDIA)
sudo apt install build-essential git curl
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh        # poi riapri la shell

# 2. Codice (git clone, oppure rsync -a --exclude target/ da un'altra macchina)
git clone <url-del-repository> rustico && cd rustico

# 3. Controlla, compila, prova (senza modello)
make check
make build
make test              # senza GPU: make test-cpu
./target/release/rustico hw
```

`make check` dice esplicitamente cosa manca (per esempio «GPU trovata ma nvcc no: uso NVRTC»). Se passa senza errori e
`make test` è verde, la macchina è pronta: resta solo il modello.

### Prova con il modello (smoke test)

```bash
R=/cartella/dei/gguf                       # vedi §3 se il secondo file ha un nome non standard
M=$R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
./target/release/rustico inspect --model $M --vram-budget 5.8G --ctx 8192      # il piano di memoria entra?
./target/release/rustico bench --model $M --pp 512 --tg 64 --ctx 8192          # velocità base
./target/release/rustico serve --model $M --profile coding --port 8181 &       # server
pip install openai && python3 scripts/openai_client.py --url http://127.0.0.1:8181/v1
python3 scripts/prefix_cache_check.py --url http://127.0.0.1:8181
./target/release/rustico tune --model $M --profile coding --quick              # dopo aver fermato il server
```

Il test del client OpenAI e della prefix cache devono finire senza errori; `tune` ti dice se il profilo va bene o se un
candidato è migliore **su quella macchina**. Salva l'output di `rustico hw` e di `bench` per confrontare macchine diverse
([bench/hw.it.md](bench/hw.it.md) è il formato di riferimento).

### Copiare solo il binario

Il binario `target/release/rustico` dipende solo da `libc`: CUDA e il driver si caricano a runtime e i kernel sono
incorporati. Puoi quindi copiarlo su un'altra macchina Linux x86-64 con una **glibc uguale o più recente** della tua,
purché ci sia il driver NVIDIA e l'architettura della GPU sia tra quelle compilate (`CUDA_ARCHS`; l'ultima include anche PTX
per GPU più nuove). Se non sei sicuro, compila lì: `make check` richiede un minuto.

## 3. Il modello

Il modello è composto da **due file**: indica sempre il primo, il secondo viene trovato dal nome
(`…-00001-of-00002.gguf` → `…-00002-of-00002.gguf`). Se i nomi non seguono la convenzione, aggiungi
`--split <file>`.

```bash
export RUSTICO_MODELS=$HOME/Modelli/Qwen4-35b-a3b        # cartella con i .gguf (mai dentro il repo)
M=$RUSTICO_MODELS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

./target/release/rustico inspect --model $M              # metadata e budget di memoria
./target/release/rustico inspect --model $M --config     # carica tutti gli split e controlla le forme
```

### Secondo file con un nome non standard

Il secondo file si trova dal nome solo se segue `…-00002-of-00002.gguf` nella stessa cartella. Se il tuo è altrove o si
chiama diversamente (esempio reale: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`), hai tre modi equivalenti:

```bash
R=/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b        # cartella reale dei file

# 1. flag
./target/release/rustico serve --model $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --split $R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --profile coding

# 2. variabile d'ambiente (più file separati da virgole)
RUSTICO_SPLIT=$R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  ./target/release/rustico serve --model $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --profile coding

# 3. una cartella di link simbolici con i nomi attesi (è la soluzione di ~/Modelli sulla macchina di sviluppo)
mkdir -p ~/Modelli/Qwen4-35b-a3b && cd ~/Modelli/Qwen4-35b-a3b
ln -s $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf .
ln -s $R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
./target/release/rustico serve --model ~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --profile coding
```

I link funzionano sull'host ma **non in Docker** (vedi §6). Non lanciare il server con `sudo`: non serve, e le cache dei
profili finirebbero in `/root/.cache/rustico` invece che in `~/.cache/rustico`.

Prima di avviare, guarda dove finirà la memoria con il tuo budget di VRAM:

```bash
./target/release/rustico inspect --model $M --vram-budget 5.8G --ctx 8192
```

Stampa il piano: pesi residenti, KV, workspace e quanta VRAM resta per la **cache degli esperti**.

## 4. Primo avvio

### 4.1 Una generazione da riga di comando

```bash
./target/release/rustico run --model $M --chat \
    -p "Spiega in tre frasi cos'è un modello MoE." -n 200 --temp 0.7 --ctx 4096
```

`--chat` applica il chat template del modello. Senza `--chat` il prompt è testo grezzo.
Il primo avvio è lento (lettura del modello, calibrazione dei thread); i successivi sfruttano la
page cache del sistema.

### 4.2 Il server (consigliato per lo sviluppo)

```bash
./target/release/rustico serve --model $M \
    --host 127.0.0.1 --port 8080 \
    --ctx 16384 --vram-budget 5.8G \
    --prefix-cache-ram 2G --kv-disk-cache ~/.cache/rustico \
    --expert-stats ~/.cache/rustico/experts.bin
```

Cosa fa ogni opzione qui:

| Opzione | Effetto |
|---------|---------|
| `--ctx 16384` | contesto totale per cui il piano riserva la KV (con `--parallel N` si divide tra le sequenze) |
| `--vram-budget 5.8G` | VRAM che il piano può usare; il resto va al driver e al desktop |
| `--prefix-cache-ram 2G` | riusa i prefissi di prompt già calcolati (system prompt, documenti ripetuti) |
| `--kv-disk-cache DIR` | stessi blocchi su disco: sopravvivono ai riavvii |
| `--expert-stats FILE` | salva a fine run quali esperti sono "caldi" e li precarica al prossimo avvio |

Quando compare `listening on http://127.0.0.1:8080` apri **<http://127.0.0.1:8080/>**: dashboard
(grafici, mappa degli esperti in cache, memoria, richieste; un tasto scarica e carica il modello, §7.7) e playground (chat con probabilità dei token; mostra solo le conversazioni avviate da quella pagina, mai le richieste di altri client).

Le pagine (barra laterale; da tastiera `g` e poi `d`, `p`, `s`, `l`, `r`, `c`):

- **Playground**: conversazioni conservate nel browser, Invio per inviare, Stop, blocchi di pensiero, preset. Il limite
  di output parte da 8192 token (Settings). Una risposta in corso non si perde cambiando pagina: continua in streaming
  e al ritorno la ritrovi, con il testo ricevuto fino a quel momento.
- **Logs**: il log del server in diretta, con filtri. Una barra sopra dice cosa sta facendo ogni slot: mentre si valuta
  il prompt `prefill 37% · 7.589 / 20.480 token · 410 tok/s`, poi `decode · 312 token · 62 tok/s · context 18%`
  (`idle` se non gira nulla, più il numero di richieste in coda).
- **Slots**, **Requests** (quelle in corso con il tasto annulla), **Config**.

Per usarlo da altre macchine: `--host 0.0.0.0` **e** `--api-key <chiave>` (o `RUSTICO_API_KEY`).
Non esporre il server senza chiave.

### 4.3 Chiamare l'API

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Dimmi tre colori."}],
  "max_tokens": 64, "temperature": 0
}'
```

Streaming (SSE) e probabilità dei token:

```bash
curl -N localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Ciao!"}],
  "max_tokens": 32, "stream": true, "logprobs": true, "top_logprobs": 3
}'
```

Con il client Python OpenAI:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="qualsiasi")  # la chiave conta solo con --api-key
r = c.chat.completions.create(
    model="qualsiasi",
    messages=[{"role": "user", "content": "Scrivi un haiku sul Rust."}],
    max_tokens=80, stream=True,
)
for ch in r:
    print(ch.choices[0].delta.content or "", end="", flush=True)
```

Altri endpoint utili: `/v1/completions`, `/v1/models`, `/health`, `/props`, `/tokenize`, `/detokenize`,
`/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats`, `/api/stats/stream`.

### 4.4 Prove rapide di sviluppo

```bash
./target/release/rustico bench --model $M --pp 512 --tg 128 --ctx 8192              # velocità base
./target/release/rustico bench --model $M --depth 0,4096,16384 --pp 512 --tg 64 --ctx 20000
curl -s localhost:8080/api/stats | python3 -m json.tool | head -40                   # stato del server
curl -s localhost:8080/metrics | grep -E 'tokens_total|seconds_total'
```

Riferimento sulla macchina di sviluppo: decode ~34–38 tok/s a contesti da 4k a 64k, prefill
~150–180 tok/s ([bench/2026-12-10-long-context.it.md](bench/2026-12-10-long-context.it.md)). Con CPU calda i
numeri oscillano molto: confronta sempre A/B alternati, non run lontani nel tempo.

### 4.5 Immagini (vision, sperimentale)

Serve il file del proiettore multimodale, `mmproj-*.gguf` (0,9 GB, a parte dal modello). L'encoder visivo gira sulla **GPU** (pesi
caricati a ogni immagine, fino a 1 GiB di VRAM, ~1 s per una foto da ~200 token); con `--cpu`, senza CUDA o se la VRAM non basta
ripiega sulla CPU (~12 s e 2 GB di RAM per immagine).

```bash
# Una sola immagine da riga di comando
./target/release/rustico describe --model $M --mmproj /percorso/mmproj-BF16.gguf \
    --image foto.png -p "Che cosa c'è nella foto?"

# Server: accetta parti image_url nelle chat (solo URL data: in base64; il server non scarica nulla)
./target/release/rustico serve --model $M --mmproj /percorso/mmproj-BF16.gguf --profile coding
B64=$(base64 -w0 foto.png)
cat > req.json <<JSON
{"messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,$B64"}},
  {"type":"text","text":"Descrivi l'immagine."}]}],"max_tokens":300}
JSON
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d @req.json
```

Formati: PNG e JPEG; i lati vengono portati a multipli di 32 (da 8 a 2116 token per immagine). Lo slot viene svuotato alla fine di una richiesta con immagini.

- **Dove gira la torre** (`--vision-device auto|gpu|cpu`): sulla GPU del modello (CUDA, oppure Intel con `--sycl N`: 225 token d'immagine in circa
  0,5 s su una B60, contro ~12 s sulla CPU). Su SYCL i pesi (0,9 GB) restano sul dispositivo solo finché ne restano 4 GiB liberi.
- **La stessa foto di nuovo** (`--vision-cache-ram`, default 256M): gli embedding sono in cache per contenuto del file, quindi il turno successivo non
  ricodifica; con `--prefix-cache-ram` si mettono in cache anche i blocchi del prompt che contengono l'immagine (chiave: il contenuto dell'immagine),
  e una conversazione su una foto elabora solo il testo nuovo.
- **URL**: `data:` sempre. Gli URL `http://` solo con `--allow-remote-media`: il server scarica solo da indirizzi **pubblici** (loopback, privati,
  link-local, CGNAT e i servizi di metadati dei cloud sono rifiutati), senza redirect, fino a 20 MB e 10 s. `https://` non è supportato (la build non ha un client TLS).
- **Video** (come fotogrammi): `{"type":"video","frames":[url,…],"fps":2}` (fino a 32 frame) diventa una sequenza di immagini, ciascuna preceduta
  dal suo istante (`<0.5 seconds>`); il contenitore non viene decodificato, i fotogrammi si estraggono prima (per esempio con `ffmpeg`).

### 4.6 Template di chat e reasoning

Come llama.cpp: il template del modello si può sostituire, gli si passano variabili e si controlla quanto il modello "pensa". Le opzioni valgono per `serve` (default del server), `run --chat` e `tokenize --chat` (che stampa il prompt reso: il modo più rapido per vedere l'effetto).

| Flag | Effetto |
|---|---|
| `--chat-template TESTO` / `--chat-template-file FILE` | usa questo template Jinja al posto di quello del GGUF (`chatml` è incluso) |
| `--chat-template-kwargs '{"enable_thinking":false}'` | variabili aggiuntive del template (JSON); quelle della richiesta le sovrascrivono |
| `--reasoning on\|off\|auto` | imposta `enable_thinking` (auto: decide il template) |
| `--reasoning-effort low\|high\|xhigh\|off` | sforzo per i template che lo prevedono (anche `none`, `minimal`, `medium` di OpenAI, mappati su `off`, `low`, `high`) |
| `--reasoning-format auto\|deepseek\|none` | `none` lascia il pensiero nel `content`; gli altri lo spostano in `reasoning_content` (default) |
| `--reasoning-budget N` | massimo di token di pensiero: `-1` senza limite (default), `0` niente pensiero, `N` il server chiude il blocco `</think>` quando li ha usati e il modello prosegue con la risposta (solo `serve`) |
| `--reasoning-budget-message TESTO` | frase scritta prima di `</think>` quando il budget finisce |

Dall'harness (client) gli stessi controlli stanno nel corpo di `/v1/chat/completions`, e hanno la precedenza sui default del server:

```json
{"messages": [...],
 "reasoning_effort": "low",              // anche "off", "high", "xhigh"
 "reasoning_budget": 256,                 // alias: thinking_budget_tokens; -1 illimitato, 0 spento
 "reasoning_format": "deepseek",          // oppure "none"
 "enable_thinking": false,                // scorciatoia di chat_template_kwargs.enable_thinking
 "chat_template_kwargs": {"preserve_thinking": false}}
```

La risposta porta `message.reasoning_content` (e, in streaming, `delta.reasoning_content`) separato da `content`. Rimandando la cronologia, il campo `reasoning_content` dei messaggi del modello è letto dal template. Il budget conta i token di pensiero generati; il pensiero forzato a chiudere conta come completamento nell'`usage`.

### 4.7 Output strutturato (JSON schema e grammatiche)

L'output si può obbligare a seguire una grammatica: a ogni token i token che non possono continuarla vengono tolti prima del campionamento, quindi il testo è valido per costruzione (e la richiesta finisce da sola quando la grammatica è completa). Tre modi di chiederlo, su `/v1/chat/completions` e `/v1/completions`:

| Campo | Significato |
|-------|-------------|
| `response_format: {"type":"json_schema","json_schema":{"schema":{…}}}` | forma OpenAI: output che segue lo schema |
| `response_format: {"type":"json_object"}` | un qualunque oggetto JSON |
| `json_schema: {…}` | estensione llama.cpp: lo schema stesso |
| `grammar: "root ::= …"` | estensione llama.cpp: testo GBNF, regola iniziale `root` |

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Descrivi Roma."}], "temperature":0,
  "response_format":{"type":"json_schema","json_schema":{"name":"city","schema":{
    "type":"object","properties":{"city":{"type":"string"},"landmarks":{"type":"array","items":{"type":"string"},"maxItems":4}},
    "required":["city","landmarks"]}}}}'
```

- **Schemi:** `type` (anche una lista), `properties` e `required` (scritte nell'ordine in cui lo schema le elenca; niente proprietà in più), `items` con `minItems` / `maxItems`, `enum` / `const`, `anyOf` / `oneOf`, `allOf` con un solo membro, `$ref` verso `#/$defs` / `#/definitions` (anche ricorsivi), `minLength` / `maxLength` per le stringhe. `pattern`, `format` e i limiti numerici non vengono imposti; una parola chiave non supportata che cambia la validità (un `type` sconosciuto, `allOf` con più membri, un `$ref` esterno) dà un 400 con il motivo, come una grammatica sbagliata.
- **GBNF:** la sintassi di llama.cpp (regole, letterali, classi `[a-z]`, gruppi, `* + ? {m,n}`, `.`, commenti), che lavora sui byte: le classi contengono caratteri ASCII, una classe negata accetta qualunque byte non ASCII, un letterale non ASCII sono i suoi byte UTF-8.
- **Thinking:** un output vincolato parte dal primo token, quindi se non dici come pensare (`enable_thinking`, `reasoning_effort`) il server spegne il thinking per queste richieste; altrimenti la grammatica varrebbe per i pensieri.
- **Costo:** la prima volta che una grammatica passa per uno stato, i token ammessi si calcolano su tutto il vocabolario (circa 10 s per il generico `json_object` su 300 token, 2 s per uno schema piccolo sulla B60); stati e maschere restano in memoria, quindi i token successivi e le richieste con la stessa grammatica vanno a velocità normale (64 tok/s sulla B60 con Q4_K).

### 4.8 Embeddings e reranking

`POST /v1/embeddings` (forma OpenAI: `input` come stringa, lista di stringhe, id di token o lista di queste; `encoding_format` `float` / `base64`; `dimensions` accorcia il vettore; `normalize`, di default vero) e `POST /v1/rerank` (anche `/rerank`; forma Cohere / Jina: `query`, `documents`, `top_n`, `return_documents`, `instruction` opzionale). Usano entrambi il modello di chat stesso, quindi non c'è nulla da scaricare.

- **Embeddings:** il testo più un token di fine testo passa dal modello e il vettore è lo stato nascosto finale dell'ultimo token (il `--pooling last` di llama.cpp), 2048 numeri. **Misurato sulla RTX 3060 con Q4_K: i vettori distinguono a malapena i testi** (coseno 0,763 tra "il gatto sul tappeto" e "un gattino su una stuoia", 0,762 tra il gatto e "il fatturato trimestrale"), perché un modello generativo non è addestrato per questo. L'endpoint c'è per compatibilità; per la ricerca usa un modello di embedding dedicato dietro il router (`/v1/embeddings` viene inoltrato se c'è un router).
- **Rerank:** ogni documento viene giudicato in un turno di chat senza thinking ("il documento risponde alla query? sì / no") e il punteggio è P(sì) / (P(sì) + P(no)) del primo token. Sullo stesso modello ha messo per primo il documento giusto (0,57 contro 0,02 e 0,001). Una richiesta per documento, fino a 128; la parte comune la serve la prefix cache.

### 4.9 Tool calling

Manda `tools` in una richiesta `/v1/chat/completions`: il template le renderizza nel prompt, il modello risponde con la sua sintassi nativa (Qwen4: un blocco <function=name>, gli argomenti, </function>) e il server la convierte in forma OpenAI. Le chiamate escono da `content` — la prosa intorno resta — `finish_reason` diventa `tool_calls` e lo streaming invia chunk `delta.tool_calls` (`index`, un `id` tipo `call_0`, `function.name`, `function.arguments` come li ha scritti il modello).

```json
{"messages": [{"role": "user", "content": "Weather in Rome?"}],
 "tools": [{"type": "function",
            "function": {"name": "get_weather",
                         "parameters": {"type": "object",
                                        "properties": {"city": {"type": "string"}},
                                        "required": ["city"]}}}],
 "max_tokens": 200}
```

La risposta torna così:

```json
{"role": "assistant", "content": "Sure!",
 "tool_calls": [{"index": 0, "id": "x3k9q0a7c", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]}
```

Continua la conversazione con un messaggio `role: "tool"` che porta il risultato, come vuole la convenzione OpenAI.

`tool_choice` accetta `auto`, `none` (gli strumenti restano fuori dal prompt), `required` o una funzione precisa: negli ultimi due casi il server scrive da sé l'inizio della chiamata e spegne il ragionamento (non insieme a una grammatica). I valori prendono i tipi dichiarati nello schema; un nome di strumento scritto quasi giusto viene corretto se ne combacia uno solo. Un esempio della sintassi in un blocco di codice o tra backtick resta testo. Una risposta tagliata da `max_tokens` finisce con `length` anche se contiene chiamate; una chiamata non chiusa resta testo letterale in `content`. I token di controllo citati in un messaggio (`<|im_end|>`, `<tool_call>`, …) sono letti come testo. `/v1/completions` non interpreta mai gli strumenti. (ADR-007)

## 4b. Profili d'uso (`--profile`)

Un profilo imposta i flag che dipendono da **come** usi il server. I flag che scrivi tu vincono sempre.

```bash
./target/release/rustico profiles          # tabella dei profili
./target/release/rustico serve --model $M --profile coding
./target/release/rustico serve --model $M --profile coding --ctx 20000   # il tuo --ctx vince
```

| Profilo | `--ctx` | `--parallel` | prefix cache RAM | tier disco | Per |
|---------|--------:|-------------:|-----------------:|:----------:|-----|
| `chat` | 16384 | 1 | 1G | no | prompt corti, storico che cresce |
| `coding` | 32768 | 1 | 4G | sì | file del repository, prefissi ripetuti |
| `agent` | 32768 | 2 | 4G | sì | system prompt e tool fissi, molte chiamate, alcune parallele |
| `batch` | 16384 | 4 | 1G | no | molte richieste indipendenti |

Ogni profilo imposta anche `--max-queue` e `--expert-stats` (in `$RUSTICO_CACHE`, default `~/.cache/rustico`,
dove va anche il tier su disco). La cache RAM è limitata a 1/8 della memoria disponibile; sotto 256 MiB si
spegne, e con lei il tier su disco. All'avvio il server stampa cosa ha impostato. Sono **punti di partenza
ragionati**, non il risultato di un tuning: un tuning automatico è pianificato (M14).

### Scaricare un modello e avviarlo con il profilo coding

rustico supporta l'architettura GGUF **`qwen4exp`** (Qwen4-35B-A3B): un altro modello non si carica. Il
quant di riferimento è `GSQ-RCO-IQ3_XXS`; in alternativa i quant `unsloth/Qwen4-35B-A3B-GGUF` (per esempio
`UD-Q4_K_M`, ~35 GB, qualità migliore e meno veloce). I nomi esatti dei file controllali sulla pagina del modello.

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q4_K_M*" --local-dir $RUSTICO_MODELS
```

```bash
M=$RUSTICO_MODELS/<primo-file>-00001-of-0000N.gguf        # se è splittato, il primo; gli altri si trovano da soli
./target/release/rustico inspect --model $M --config      # conferma l'architettura e le forme
./target/release/rustico serve --model $M --profile coding --vram-budget 5.8G
```

Per un client di coding (editor, agente) punta a `http://127.0.0.1:8080/v1`. Il primo avvio crea
`~/.cache/rustico/`; dal secondo la cache degli esperti parte già calda e i prefissi dei file riletti
si riprendono dalla prefix cache invece di essere rielaborati.

### Tuning automatico (`rustico tune`)

`tune` sceglie i flag per un profilo **misurando**:

```bash
./target/release/rustico tune --model $M --profile coding --plan-only   # solo i candidati del planner
./target/release/rustico tune --model $M --profile coding --quick       # misura veloce (2 candidati)
./target/release/rustico tune --model $M --profile coding               # misura completa (fino a 4)
./target/release/rustico tune --model $M --profile agent -- --cpu-threads 8   # flag passati a ogni candidato
```

Come funziona:

1. Il **planner** (nessun modello caricato) propone i candidati e scarta quelli che non entrano: il profilo così com'è,
   KV `q4_0` se libera VRAM per gli esperti (≥ 8%), un budget VRAM più grande se la GPU ha più di 1 GiB di margine,
   `--batch 1024` per coding e agent.
2. Ogni candidato gira come un vero `rustico serve` (cache **nuove**, così nessuno parte dallo stato caldo di un altro) e
   riceve un carico sintetico del profilo (chat a turni, repository ripetuto, chiamate di un agente con alcune in parallelo,
   richieste indipendenti), misurato con i tempi del server: tok/s, prefill delle richieste che dovrebbero trovare la cache,
   hit della prefix cache, throughput in parallelo.
3. Il profilo di partenza è misurato **due volte** (all'inizio e alla fine): la differenza è il rumore (throttling).
   Un candidato vince solo se batte il profilo di più del rumore e del 5%; altrimenti l'esito è "tieni il profilo".
4. Stampa la riga di comando e scrive un report (`$RUSTICO_CACHE`, o `--out`) da copiare in `docs/bench/`.

Il punteggio pesa ciò che conta per il profilo: chat (decode 50%, prefill warm 50%), coding (30/70), agent
(25/35/40 con il throughput parallelo), batch (solo throughput). Il carico è **sintetico** (testo ripetuto simile a codice):
misura velocità e cache, non la qualità delle risposte. Ci vogliono alcuni minuti per candidato; durante la misura non usare
la GPU per altro e fissa l'alimentazione (vedi §7.4).

### Suggerimenti dal server in funzione

Mentre il server lavora, la dashboard mostra una scheda **Suggestions** (e `GET /api/advice` la stessa lista in JSON)
quando le richieste reali indicano un flag da cambiare. Ogni suggerimento riporta le prove (numeri veri) e tace finché
non ce ne sono abbastanza: almeno un minuto di uptime e 10 richieste concluse.

| Regola | Scatta quando | Suggerisce |
|--------|---------------|------------|
| `ram-low` | RAM disponibile < 2 GiB o < 5% | ridurre `--prefix-cache-ram`, chiudere altri programmi (rischio swap) |
| `rejected` | richieste rifiutate con 429 | `--max-queue`, `--parallel` |
| `queueing` | attesa mediana per uno slot > 2 s | `--parallel N+1` (e `--ctx` se il prompt più lungo non ci sta in N+1 slot) |
| `context-pressure` | richieste finite per contesto, o ≥ 20% a meno del 10% dal limite | `--ctx` più grande o meno `--parallel` |
| `prefix-cache-off` | cache spenta, prompt mediano ≥ 1000 token e < 30% riusato | `--prefix-cache-ram`, `--kv-disk-cache` |
| `prefix-cache-full` | cache RAM al 90%+ con molte espulsioni | più `--prefix-cache-ram` o il tier su disco |
| `expert-cache-cold` | < 60% dei byte degli esperti dalla cache VRAM (dopo ≥ 2 GiB di traffico) | `--expert-stats`, `--ctx` minore, KV `q4_0`, `rustico tune` |

Sono **indizi, non misure**: non sanno se le tue richieste condividono davvero un prefisso. Per decidere con i numeri usa `rustico tune`.

## 4c. Più modelli e client agentici

### 4c.1 `serve --config models.yaml`

Un processo, più modelli, stile llama-swap. Parti da [config.example.yaml](config.example.yaml) e controllalo prima di avviare:

```bash
./target/release/rustico config check --config models.yaml          # errori, avvisi, stima della memoria
./target/release/rustico serve --config models.yaml
```

- La richiesta indica il modello in `model` (id, alias o **route**). Il modello si carica su richiesta; le richieste per un modello in caricamento aspettano.
- I modelli di un gruppo con `swap: true` condividono un device: chiedere un altro modello scarica quello presente (le richieste in corso hanno fino a `drain_timeout_s`, poi vengono annullate). `pinned: true` tiene il modello sul device: chiedere un altro modello del suo gruppo risponde 409.
- Un modello non usato per `ttl_s` secondi viene scaricato (`default_ttl_s`, `0` = mai).
- Prima di uno swap il server controlla che il device abbia restituito la memoria (avviso sotto il 98% del valore a gruppo vuoto, rifiuto sotto il 90%).
- Le route (`routes:`) danno un nome a un modello più dei default (`temperature`, `top_p`, `enable_thinking`, `system_prompt`) che riempiono solo ciò che la richiesta non dice.
- `GET /v1/models` elenca ogni nome con il suo stato; `GET /api/models` aggiunge gruppi e memoria del device. `POST /api/models/load` e `/api/models/unload` prendono `{"model": "nome"}`. `POST /api/config/reload` rilegge il file e sostituisce le **route**; modelli aggiunti, tolti o con altre opzioni compaiono in `restart_needed` e richiedono un riavvio.
- `http://host:8182/models` è una piccola pagina con gli stessi comandi. `upstreams:` e `tool_parser` per route sono accettati ma non ancora applicati.

### 4c.2 Client

Tutti i client parlano con lo stesso server; con `--api-key CHIAVE` dai la stessa chiave al client. I payload di questi client sono riprodotti dai test in `crates/rustico-server/src/client_compat.rs` (tool call, streaming, risultati dei tool al turno dopo, errori); **i client veri non sono ancora stati provati in una sessione reale**: considera le impostazioni un punto di partenza.

| Client | Protocollo | Impostazioni |
|---|---|---|
| Claude Code | Anthropic `/v1/messages` | `ANTHROPIC_BASE_URL=http://127.0.0.1:8182`, `ANTHROPIC_AUTH_TOKEN=CHIAVE` (un testo qualsiasi senza `--api-key`), `ANTHROPIC_MODEL=<nome>` |
| OpenCode | OpenAI chat | un provider compatibile OpenAI in `opencode.json` con `baseURL` `http://127.0.0.1:8182/v1`, la chiave e i nomi di `/v1/models` |
| Goose | OpenAI chat | provider `openai`, `OPENAI_HOST=http://127.0.0.1:8182`, `OPENAI_API_KEY=CHIAVE`, il nome del modello |
| `dsh` | OpenAI chat con `reasoning_content` | base URL `http://127.0.0.1:8182/v1`, chiave, nome del modello; il ragionamento dei turni precedenti viene riaccettato |
| OpenWebUI | OpenAI chat | `OPENAI_API_BASE_URL=http://host:8182/v1`, `OPENAI_API_KEY=CHIAVE`; avvia il server con `--cors-origin '*'` (o l'origine della pagina) per l'accesso dal browser |

Consigli: con i client che usano tool tieni `--ctx` abbastanza grande per il system prompt del client (Claude Code ne manda decine di migliaia di token) e dai al modello dell'agente una route con `enable_thinking: false` se i turni sono troppo lenti.

## 5. Router verso altri motori

Per mandare altri modelli a llama.cpp, vLLM, Ollama o a un'API OpenAI-compatibile in HTTP:

```bash
cp docs/router.example.toml router.toml        # modifica upstream e alias
./target/release/rustico serve --model $M --router router.toml          # il modello locale è un target
./target/release/rustico router --config router.toml --port 8081        # router da solo, senza modello
```

Dettagli (priorità, pesi, fallback, health check, circuit breaker) nei commenti di
[router.example.toml](router.example.toml). Gli upstream devono essere `http://`.

## 6. Docker

Serve l'NVIDIA Container Toolkit e l'utente nel gruppo `docker` (dopo `usermod -aG docker $USER` serve un nuovo login).

```bash
docker build -f docker/Dockerfile -t rustico .        # la prima volta scarica ~3 GB e compila: diversi minuti
docker run --rm --gpus all rustico --version
```

**Attenzione ai file del modello.** Nel container esiste solo ciò che monti. Se i tuoi `.gguf` sono *link simbolici*
verso un'altra cartella (come in `~/Modelli`), montare la cartella dei link non basta: i link puntano a percorsi che
nel container non esistono. Monta la cartella **reale** e, se il secondo file non si chiama `…-00002-of-00002.gguf`,
indicalo con `--split`:

```bash
docker run --rm --gpus all -p 8080:8080 \
  -v /percorso/reale/Qwen4-35b-a3b:/models:ro -v rustico-cache:/cache \
  rustico serve --model /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --split /models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --host 0.0.0.0 --profile coding
```

Con i percorsi della macchina di sviluppo:

```bash
R=/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b
docker run --rm --gpus all -p 8080:8080 -v $R:/models:ro -v rustico-cache:/cache \
  rustico serve --model /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --split /models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --host 0.0.0.0 --profile coding
```

Poi, da un'altra scheda: `curl -s localhost:8080/health`; dopo circa 3 minuti `docker ps` mostra `(healthy)`.

Il `HOME` dell'utente del container è `/cache`: cache dei profili ed esperti restano nel volume `rustico-cache`.

Con compose:

```bash
MODELS_DIR=/percorso/reale/Qwen4-35b-a3b \
MODEL_FILE=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
RUSTICO_SPLIT=/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  docker compose -f docker/compose.yaml up --build
```

`RUSTICO_SPLIT` (percorso *nel container*) serve solo se il secondo file ha un nome non standard; `RUSTICO_API_KEY`
imposta la chiave. Altre variabili: `PORT`, `CTX`, `CUDA_ARCHS`, `FALLBACK_MODEL` (con `--profile router`).

**Qwen4 su una scheda da 12 GB**, con le opzioni più veloci misurate (MTP, `--draft-max 48`, 128k di contesto):

```bash
cp docker/.env.qwen4.example docker/.env.qwen4        # poi metti i tuoi percorsi
docker compose -f docker/compose.qwen4.yaml --env-file docker/.env.qwen4 up -d --build
```

Fermalo con lo stesso comando e `stop`: il compose manda SIGINT, con cui rustico salva le statistiche degli esperti.

## 7. Setup e tuning su hardware diverso

### 7.1 Metodo (vale ovunque)

1. **Misura la macchina**: `rustico hw` (banda RAM per numero di thread, PCIe H2D/D2H, VRAM).
   `rustico hw --scan-gib 24` rivela zone di RAM con banda diversa (DIMM asimmetriche).
2. **Guarda il piano**: `rustico inspect --model $M --vram-budget <X> --ctx <N>`.
3. **Misura la baseline**: `rustico bench` con il contesto che userai davvero.
4. **Cambia una cosa alla volta** e ripeti il bench alternando A/B.
5. **Guarda la dashboard**: hit rate della cache esperti, esperti su CPU, memoria, throttling.

### 7.2 Leve e cosa fanno

| Leva | Quando alzarla / abbassarla | Costo |
|------|------------------------------|-------|
| `--vram-budget` | alza finché `nvidia-smi` mostra margine (~0.3–0.5 GB per driver/desktop); abbassa se vedi OOM o se il desktop usa la GPU | più budget = più cache esperti = più hit rate |
| `--ctx` | solo quanto serve: la KV cresce con il contesto e toglie spazio alla cache esperti | contesto lungo = meno VRAM per gli esperti |
| `--cache-type-k/-v` | `q8_0` (default) è il compromesso; `q4_0` dimezza la KV; `f16` solo se hai VRAM da buttare | qualità vs VRAM |
| `--kv-offload ram` | contesti oltre la VRAM (decode legge la KV via PCIe) | decode più lento, contesto limitato dalla RAM |
| `--expert-cache` | limita la cache esperti (default: tutti gli esperti in VRAM se ci stanno, altrimenti tutto ciò che il piano lascia) | usalo per riservare VRAM ad altro. Con NemoChonk vale solo `0`: gli esperti scelti al caricamento restano fissi invece di seguire il testo |
| `--cpu-threads` | default calibrato all'avvio; provane 6–8 se la banda RAM satura con pochi thread | troppi thread = throttling termico senza guadagno |
| `--expert-stats FILE` | sempre, su una macchina che si riavvia: parte con la cache già "calda" | un file piccolo |
| `--hugepages` | RAM abbondante e kernel con THP: meno TLB miss sugli esperti | memoria anonima in più (copia dal GGUF) |
| `--mlock` | impedisce lo swap degli esperti | richiede `ulimit -l` alto e RAM libera |
| `--prefix-cache-ram`, `--kv-disk-cache` | prompt con prefissi ripetuti | RAM/disco; ~63 MB di stato ricorrente per blocco |
| `--parallel N` | più utenti contemporanei | ogni sequenza ha ctx/N e uno stato DeltaNet (~65 MB) |
| `--engram-cache` | RAM per le righe Engram lette dal disco (default 256M) | alzala se hai RAM e disco lento |
| `--batch`, `--prefill-gpu-min-tokens` | prefill: dimensione dei chunk e soglia da cui gli esperti vanno in GPU | default calibrati; tocca solo con un bench in mano |
| `--idle-unload SECONDI` | scarica il modello dopo quel tempo senza lavoro; la richiesta successiva lo ricarica (§7.7) | libera RAM e VRAM per altri lavori; un ricarico costa 8–22 s |
| `--spec ngram\|mtp` | solo output greedy e solo per provare | **su questo hardware non accelera** (D-040): lascia spento |
| `--spec dflash2 --drafter FILE` | solo output greedy, generazione di codice | sulla Intel B60 circa ×1,9 sul codice con `--spec-force`, ma ×0,6–0,7 su chat e prosa, e 3–5 tok/s persi anche quando non propone: lascia spento per l'uso generale |

### 7.3 Profili di partenza (stime, da verificare)

| Hardware | Punto di partenza | Cosa aspettarti |
|----------|-------------------|-----------------|
| **6 GB VRAM, 32–38 GB RAM** (riferimento, misurato) | `--vram-budget 5.8G --ctx 16384 --cache-type-k q8_0 --expert-stats …` | decode 34–38 tok/s |
| **8–12 GB VRAM** | `--vram-budget` = VRAM − 0.4G, stesso resto | cache esperti più grande → più hit rate, meno lavoro in CPU; il guadagno cresce finché la cache non copre gli esperti caldi |
| **24 GB VRAM** | budget ~23G; valuta `--cache-type-k f16` e `--ctx` ampio | gran parte degli esperti in VRAM; il collo di bottiglia si sposta dalla CPU alla GPU |
| **RAM < 24 GB** | `--engram-cache` piccolo, niente `--hugepages`/`--mlock`, `--prefix-cache-ram` basso | gli esperti (~11.8 GiB) devono restare in page cache: se la RAM non basta il sistema andrà in swap e rallenterà molto |
| **Disco lento (HDD/SATA)** | `--engram-cache` il più alto possibile, pre-riscalda con una prima richiesta | i primi token di ogni contesto nuovo costano letture Engram |
| **PCIe lento (x4, eGPU)** | non toccare la soglia di prefill (si ricalibra da sola) | il prefill con upload degli esperti costa di più |
| **CPU senza AVX-512** | niente da fare: c'è il percorso AVX2, scelto a runtime | un po' più lento sugli esperti su CPU |
| **Solo CPU** | build `--no-default-features`, `serve --cpu --spec mtp`; un thread per core fisico, `--cpu-threads` per cambiarlo; il modello, tabella Engram esclusa, dovrebbe stare in RAM | il limite è la banda della RAM: 7–8 tok/s su un portatile da ~19 GB/s (`docs/bench/2026-12-25-cpu-only.it.md`). `RUSTICO_CPU_REFERENCE=1` usa invece il riferimento f32, lento, per distinguere una differenza numerica da un errore |

Banda RAM: il decode legge gli esperti mancanti dalla RAM, quindi dipende dalla banda. Una macchina a
canale singolo satura già con 1–2 thread (~20 GB/s sul riferimento): più thread non aiutano. Una
macchina a doppio canale (o con più canali) scala meglio. `rustico hw` te lo mostra.

### 7.4 Calore e alimentazione (pesa quanto i flag)

Sul portatile di riferimento la stessa configurazione passa da 17 a 31 tok/s a seconda del
throttling. Per misure ripetibili: profilo energetico *Performance*, governor CPU `performance`,
ventole al massimo. Per l'uso normale lascia pure l'automatico, ma sappi che i numeri oscillano.

```bash
cpupower frequency-set -g performance      # o il profilo "Performance" dell'ambiente desktop
```

### 7.5 Altre GPU

Oltre a CUDA ci sono due backend per altro hardware (nessun tipo CUDA fuori da `rustico-cuda`): **Vulkan** (M12) e
**SYCL** per Intel Arc/Xe2 (M13); ROCm non è ancora fatto ([ADR-004](adr/ADR-004-second-backend.it.md),
[ADR-005](adr/ADR-005-intel-stack.it.md)).

SYCL è il più veloce sulla Intel Arc Pro B60 (24 GB): tutto il modello sta sulla scheda, circa 66 tok/s in decode e
510 tok/s in prefill con il modello IQ3_XXS. Build con `source /opt/intel/oneapi/setvars.sh` e
`cargo build --release --features sycl -p rustico-cli`; `rustico hw` elenca i dispositivi (l'indice cambia tra
Level Zero e OpenCL), poi `rustico serve --sycl <indice> …`.

Misurato il 2026-12-19 con `scripts/stream_bench.py` (mediana per utente, greedy): file a esperti Q4_K 72–75 tok/s (64–67 prima di spostare
l'argmax sul dispositivo), AutoRound a esperti Q4_0 72,5; `--spec mtp` accetta il 32% delle bozze e non batte ancora il decode semplice
(`docs/bench/2026-12-19-verify-argmax.it.md`, `docs/bench/2026-12-19-autoround-q4_0.it.md`). I numeri IQ3_XXS qui sopra sono precedenti.

Quale quantizzazione scegliere su questa scheda: i k-quant (Q4_K, Q5_K, Q6_K, Q8_0) si leggono a 330–400 GB/s, i tipi
IQ (IQ1–IQ4_XS) a 160–210 GB/s, quindi un file a 4 bit con esperti Q4_K/Q5_K e tronco Q5_K/Q6_K dovrebbe
battere uno con esperti IQ4_XS o tronco Q8_0 ([misure](bench/2026-12-18-b60-quant-types.it.md)). I tensori `Q3_K` e
`Q2_K` non sono ancora supportati, quindi i file che li contengono non si caricano.

### 7.6 Farsi una quantizzazione (`rustico quantize`)

Per la Intel B60 il file più veloce è quello con esperti Q4_K (vedi 7.5). Nessuno dei file pubblicati li ha, quindi
rustico lo costruisce dal checkpoint BF16 (i safetensors di `Qwen/Qwen4-35B-A3B`, circa 114 GB):

```bash
rustico quantize --src ~/models/Qwen4-35B-A3B-safetensors \
    --template $MODELS/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --preset b60 --out ~/models/Qwen4-35B-A3B-B60-Q4_K/Qwen4-35B-A3B-B60-Q4_K-00001-of-00002.gguf
```

- `--template` è il primo file di una quantizzazione esistente dello stesso modello: dà nomi, forme, ordine e metadati
  (tokenizer compreso). I tensori del checkpoint vengono rinominati, fusi (`attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_*_down_inject`), divisi per esperto, alle norme si somma `1` e le teste di valore vengono riraggruppate, esattamente
  come nel template. Il secondo file del modello (la tabella n-gram) non si tocca: collegalo o copialo accanto al nuovo
  con il nome `…-00002-of-00002.gguf`.
- `--preset b60`: esperti Q4_K, le altre matrici Q5_K, `output` Q6_K; norme, router e parametri di stato restano
  F32/BF16. `--preset keep` mantiene il tipo del template dove il quantizzatore sa scriverlo (Q8_0, Q4_K, Q5_K, Q6_K).
  Eccezioni, vale la prima che corrisponde: `--type ffn_down_exps=q5_k --type blk.0.=q6_k`.
- `--verify` non scrive nulla: ricostruisce ogni tensore e lo confronta con il template (identico al bit dove il template
  è BF16/F32, entro l'errore di quantizzazione altrove). Da usare prima di fidarsi di una ricetta nuova.
- La testa MTP (`blk.40`) è copiata dal template (`--mtp checkpoint` la ricostruisce, non verificata): i pesi del
  template differiscono da quelli del checkpoint.
- Non si usa nessuna matrice di importanza (per questo modello non esiste). I blocchi Q8_0, Q4_K, Q5_K e Q6_K sono
  identici byte per byte a quelli scritti da `quantize` di ggml senza imatrix. Tempo: circa 22 minuti con 12 thread;
  memoria di picco di pochi GB.
- Risultato sulla Arc Pro B60: 21,4 GB, 20,2 GB di memoria sul dispositivo, **70,9 tok/s** in decode (65,6 con IQ3_XXS) e
  463 tok/s in prefill (511). La qualità rispetto a IQ3_XXS non è ancora misurata.

### 7.7 Scaricare il modello (`--idle-unload`)

Il server può abbandonare il modello restando acceso: la dashboard ha il tasto **Unload model / Load model**, `POST /api/model/unload` e `POST /api/model/load` fanno lo stesso, e `--idle-unload SECONDI` lo scarica dopo quel tempo senza lavoro (`300` = 5 minuti, `0.3` = 300 ms; spento di default). Scaricare ferma le richieste in corso, libera la memoria del dispositivo e la RAM (anche la cache di pagine dei file del modello). La richiesta successiva lo ricarica e aspetta; il caricamento richiede circa 8–22 s sulla B60 con il modello Q4_K, e cache dei prefissi e slot ripartono vuoti.

## 8. Problemi comuni

| Sintomo | Causa probabile | Cosa fare |
|---------|-----------------|-----------|
| `nvcc not found` all'avvio della build | CUDA Toolkit assente o fuori dal `PATH` | `make check` lo mostra; `NVCC=…` oppure `make nvrtc` |
| OOM in VRAM | `--vram-budget` troppo alto o desktop che usa la GPU | abbassa il budget di 0.3–0.5G, riduci `--ctx` |
| Più lento mentre un altro programma (ComfyUI…) usa la stessa GPU | il server cede esperti in cache per far posto; `auto` prende tutta la VRAM libera all'avvio | fissa `--vram-budget` lasciando all'altro programma la memoria che gli serve |
| Lentissimo e disco sempre acceso | RAM insufficiente: esperti in swap | chiudi altri processi, evita `--prefix-cache-ram` grandi |
| Throughput che oscilla molto | throttling termico | vedi §7.4 |
| `opening …-00001-of-00002.gguf` con `Caused by: … -00002-of-00002.gguf: No such file or directory` | il secondo file non ha il nome atteso o è in un'altra cartella | `--split` o `RUSTICO_SPLIT` (vedi §3) |
| In Docker `No such file` su un file che sull'host esiste | i `.gguf` sono link simbolici fuori dalla cartella montata | monta la cartella reale e usa `--split` (vedi §6) |
| `the CPU expert kernels have no … dot product` | quant con un tipo di esperti senza kernel CPU (es. Q8_0, BF16) | usa un quant con esperti tra quelli supportati |
| `a value is required for '--split'` | variabile `RUSTICO_SPLIT` impostata ma vuota | non impostarla, o dale un percorso |
| `permission denied … docker.sock` | utente fuori dal gruppo `docker` | `sudo usermod -aG docker $USER`, poi nuovo login |
| 429 dal server | coda piena (`--max-queue`, default 64) | alza `--max-queue` o `--parallel` |
| Output diverso tra due run identici | l'esecuzione non è deterministica bit a bit (esperti su GPU o CPU a seconda della cache) | normale con greedy su quasi-pareggi; vedi bench del prefix cache |
| Risposta 404 `no upstream serves the model` | router attivo e modello non dichiarato | aggiungi `models = […]` all'upstream o un alias |

## 9. Checklist per un test di sviluppo

- [ ] `cargo build --release` e `cargo test --workspace` verdi
- [ ] `rustico hw` salvato (confrontabile con [bench/hw.it.md](bench/hw.it.md))
- [ ] `rustico inspect --model $M --vram-budget … --ctx …` letto
- [ ] `rustico bench` base annotato (e CPU raffreddata/alimentazione fissata)
- [ ] `rustico serve` + una richiesta curl + dashboard aperta
- [ ] Una richiesta con prefisso ripetuto: il secondo TTFT deve scendere (prefix cache)
- [ ] `/metrics` e `/api/stats` coerenti con quello che vedi nella dashboard
