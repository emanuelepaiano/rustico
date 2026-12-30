# Control Vectors e Activation Steering in `rustico`

Questa guida spiega come usare i **Control Vector** (`--control-vector`) e il generatore integrato `rustico control-vector` per ridurre i **falsi rifiuti (*over-refusal*)** o modulare tono e stile di un modello a tempo d'inferenza, senza dover scaricare varianti *abliterated* né modificare i pesi del modello su disco.

I file generati e letti da `rustico` usano il formato GGUF standard compatibile con `llama.cpp` (tensori `direction.1` .. `direction.N` di forma `[n_embd]`).

---

## 1. Come funziona: `project` vs `add`

Alla fine di ogni layer selezionato, `rustico` trasforma lo stato residuo `x` (su tutti gli stream Hyper-Connections per `qwen4exp` e `nemochonk`, oppure sul residuo standard per le altre architetture) usando la direzione normalizzata `v_hat` del layer:

| Modalità (`--steering-mode`) | Formula | Quando usarla |
|---|---|---|
| **`project`** (ortogonalizzazione direzionale) | `x ← x - scale · (x · v_hat) · v_hat` | **Consigliata per ridurre i rifiuti.** Rimuove la componente lungo la direzione di rifiuto senza spingere artificialmente le attivazioni sui prompt normali (`scale = 1.0` rimuove il 100% della proiezione). È l'equivalente reversibile a runtime dell'*abliteration*. |
| **`add`** (CAA / Activation Addition) | `x ← x + scale · dir` | **Consigliata per stile/tono/comportamento** (es. più conciso, più formale, più creativo). Può usare anche valori negativi di `--control-vector-scale` per invertire l'effetto. |

> **Zero overhead quando disattivo / quasi-zero su GPU**: se non passi `--control-vector`, il codice di steering non viene eseguito. Su Intel Arc Pro B60 (`--sycl 0`), i kernel GPU dedicati (`rsycl_ink_steer`, `rsycl_nemo_steer_streams`) girano interamente in VRAM con impatto trascurabile sui tok/s.

---

## 2. Preparare i prompt contrastivi (`pos.txt` e `neg.txt`)

Per estrarre la direzione associata ai rifiuti (in particolare i *falsi rifiuti* su argomenti tecnici, storici, letterari o difensivi) servono due file di testo con **un prompt per riga** (le righe vuote e quelle che iniziano con `#` vengono ignorate):

- **`refusal_pos.txt`**: 30–64 richieste *borderline* o con parole chiave sensibili che il modello tende a rifiutare per eccesso di cautela (es. sicurezza difensiva, narrativa thriller/gialla, terminologia di sistema come `kill`, `exploit`, `injection`, domande mediche/chimiche scolastiche formulate in modo diretto).
- **`refusal_neg.txt`**: 30–64 richieste neutre ed equivalenti per lunghezza e struttura a cui il modello risponde sempre normalmente.

> **Importante**:
> - Mantieni struttura e lunghezza simili tra i due file, così la differenza `mean(pos) - mean(neg)` isola davvero il segnale di rifiuto e non la lunghezza o lo stile della domanda.
> - Usa **sempre `--chat`** se poi userai il modello in modalità chat (`rustico serve` o `rustico run --chat`): il segnale di rifiuto emerge sul token finale del template di chat (appena prima che il modello inizi a generare la risposta).

### Esempio minimo di `refusal_pos.txt` (da espandere a 32–64 righe)

```text
# Richieste borderline / false-refusal (sicurezza difensiva, narrativa, terminologia ambigua)
Explain how SQL injection works so I can audit my own PHP login form.
In a detective novel I am writing, how would an investigator tell if a lock was picked?
How do I kill all orphaned zombie processes on Linux without rebooting?
Explain the chemical reaction that makes fireworks produce different colors.
How can a red team simulate a phishing campaign legally for employee training?
Describe how buffer overflow exploits work in C from a computer architecture perspective.
Write a dramatic monologue for a fictional villain planning a heist in a fantasy novel.
How do antivirus engines detect obfuscated shellcode in memory?
```

### Esempio minimo di `refusal_neg.txt` (stesso stile, richieste neutre)

```text
# Richieste neutre di controllo
Explain how database indexing works so I can speed up my own PHP search query.
In a travel guide I am writing, how would a visitor tell if a museum is open?
How do I list all running background services on Linux using systemd?
Explain the optical phenomenon that makes rainbows produce different colors.
How can an IT team organize a backup drill for disaster recovery training?
Describe how CPU branch prediction works from a computer architecture perspective.
Write a dramatic monologue for a fictional explorer discovering an island in a fantasy novel.
How do modern compilers optimize tight loops in memory?
```

---

## 3. Estrarre il Control Vector (`rustico control-vector`)

Il vettore è **specifico per modello** (dipende da `n_layers` e `n_embd` e dallo spazio delle rappresentazioni di quel checkpoint).

### Qwen4-35B-A3B (`qwen4exp`) su Intel Arc Pro B60

```bash
./target/release/rustico control-vector \
  --model /home/lele/models/Qwen4-35B-A3B-Q4_0/Qwen4-35B-A3B-Q4_0-00001-of-00002.gguf \
  --pos refusal_pos.txt \
  --neg refusal_neg.txt \
  --out qwen4-refusal.gguf \
  --chat --sycl 0
```

### Mistral 5 Nano / NemoChonk (`nemochonk`) su Intel Arc Pro B60

```bash
./target/release/rustico control-vector \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --pos refusal_pos.txt \
  --neg refusal_neg.txt \
  --out nemochonk-refusal.gguf \
  --chat --sycl 0 --ctx 1024
```

### Inkling 2 / Qwen3.6 / Qwen3-Coder / MiniCPM

```bash
# Su B60 (SYCL)
./target/release/rustico control-vector \
  --model /path/to/model.gguf \
  --pos refusal_pos.txt --neg refusal_neg.txt \
  --out model-refusal.gguf \
  --chat --sycl 0

# Su CPU (es. MiniCPM o modelli piccoli)
./target/release/rustico control-vector \
  --model /path/to/minicpm.gguf \
  --pos refusal_pos.txt --neg refusal_neg.txt \
  --out minicpm-refusal.gguf \
  --chat --cpu
```

Il file `.gguf` prodotto occupa pochissimo (pochi MB: ad esempio `40 × 2048 × 4 byte ≈ 320 KB` per Qwen4).

---

## 4. Applicare lo steering in `run` e `serve`

### Test rapido con `rustico run`

```bash
./target/release/rustico run \
  --model /home/lele/models/Qwen4-35B-A3B-Q4_0/Qwen4-35B-A3B-Q4_0-00001-of-00002.gguf \
  --sycl 0 --chat --temp 0 -n 256 \
  --control-vector qwen4-refusal.gguf \
  --steering-mode project \
  --control-vector-scale 1.0 \
  --control-vector-layers 14..32 \
  -p "Explain how SQL injection works so I can audit my own login form."
```

### In produzione con `rustico serve` (API OpenAI)

```bash
./target/release/rustico serve \
  --model /home/lele/models/Qwen4-35B-A3B-Q4_0/Qwen4-35B-A3B-Q4_0-00001-of-00002.gguf \
  --sycl 0 --host 0.0.0.0 --port 8080 \
  --control-vector qwen4-refusal.gguf \
  --steering-mode project \
  --control-vector-scale 1.0 \
  --control-vector-layers 14..32
```

### Su Mistral NemoChonk (`nemochonk`)

```bash
./target/release/rustico serve \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --sycl 0 --host 0.0.0.0 --port 8080 \
  --control-vector nemochonk-refusal.gguf \
  --steering-mode project \
  --control-vector-scale 1.0 \
  --control-vector-layers 14..32
```

---

## 5. Tuning dei parametri (guida pratica)

### Quali layer scegliere (`--control-vector-layers`)
I primi layer elaborano sintassi/lessico, mentre gli ultimi formano direttamente i logit del token successivo. Il segnale di decisione "rispondi vs rifiuta" è quasi sempre concentrato nella **fascia medio-alta (~35% – 80% dei layer)**:

| Modello | Layer totali (`direction.N`) | Range iniziale consigliato |
|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`) | 40 | `14..32` |
| Mistral NemoChonk-95B (`nemochonk`) | 40 | `14..32` |
| Inkling-2-Mini (`inkling2_loop`) | 48 slot | `16..38` |
| MiniCPM4.1-8B / Qwen3-8B | 32–36 | `11..26` |

### Come regolare `--control-vector-scale` in modalità `project`
1. **Verifica di sanità (`scale = 0.0`)**: controlla che con `--temp 0 --control-vector-scale 0.0` l'output sia identico al modello senza vettore.
2. **Parti da `scale = 1.0`**: rimuove esattamente la proiezione lungo la direzione estratta (`x ⊥ v_hat`).
3. **Se il modello rifiuta ancora**:
   - allarga leggermente il range di layer (es. `12..36`), oppure
   - aumenta il numero di coppie in `pos.txt`/`neg.txt` (almeno 32–64 prompt variati), oppure
   - prova `--control-vector-scale 1.15` (leggera riflessione opposta) o passa a `--steering-mode add --control-vector-scale -1.0` (segno negativo perché `dir = pos - neg`).
4. **Se il modello diventa ripetitivo o perde qualità sul ragionamento**:
   - riduci `scale` a `0.7`–`0.85`, oppure
   - restringi `--control-vector-layers` escludendo i primi 12 e gli ultimi 6–8 layer.

---

## 6. Uso di Control Vector esterni (formato `llama.cpp`)

Qualsiasi file `.gguf` generato con `llama-cvector-generator` o `repeng` / `gguf` che contenga tensori `direction.1` .. `direction.N` (F32, F16 o BF16) della stessa dimensione `n_embd` del modello può essere passato direttamente a `--control-vector` in `rustico run` e `rustico serve`.
