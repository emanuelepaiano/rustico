# Piano — porting di NemoChonk Nano 95B A7B (`nemochonk`) sulla Arc Pro B60

Data: 2026-12-21. Milestone M21, decisione D-056. Branch `feature/nemochonk`: **non va mergiato
finché l'utente non lo chiede**.

## 1. Obiettivo e vincoli

- Modello: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- Hardware: Intel Arc Pro B60 24 GB (SYCL) più circa 25–32 GB di RAM di sistema.
- Riferimento di correttezza: llama.cpp ≥ `80ca635e1` (PR #35028, `src/models/nemochonk.cpp`).
- `qwen4exp` non cambia comportamento: si aggiungono moduli e metodi nuovi; dopo ogni modifica
  condivisa i golden test di Qwen4 devono restare bit-identici.
- Eccezione ad AGENTS.md §7: NemoChonk **non** deve girare sulla RTX 3060 6 GB (backend CUDA fuori
  ambito).

## 2. Cosa c'è nel GGUF

Letto dall'header (primi 32 MiB) di `APEX-I-Balanced` e `APEX-I-Compact`
([mudler](https://huggingface.co/mudler/NemoChonk-Nano-95B-A7B-Preview-APEX-GGUF)) con
`rustico inspect`.

| Voce | Valore |
|---|---|
| Blocchi | 40 (+1 MTP in un file separato) |
| `n_embd` / `n_vocab` | 3072 / 262144 |
| GDP (`head_count_kv` = 0) | 32 layer |
| Attenzione sparsa MQA (16 teste, 1 testa KV, dim 256) | 8 layer: 3, 7, 12, 17, 22, 27, 32, 36 |
| MoE latente | 28 layer (3–5, 7–10, 12–15, 17–20, 22–25, 27–30, 32–34, 36–37) |
| FFN densa (`squared ReLU`) | 4 layer: 0, 1, 38, 39 |
| Senza FFN | 8 layer: 2, 6, 11, 16, 21, 26, 31, 35 |
| Esperti | 512 per layer, 10 attivi, latente 768, hidden 4096, gate sigmoide, **senza** matrice gate per esperto |
| Parametri | 95,19 B |

Dimensioni di `I-Balanced`: 48,34 GiB di tensori, di cui **44,625 GiB di esperti instradati in
MXFP4** e 3,72 GiB di tutto il resto (Q5_K, Q6_K, BF16, F32). `token_embd` (0,6 GiB) può restare in
RAM.

**Il file di lavoro non è uno di questi** (richiesta dell'utente, 2026-12-22): il GGUF si produce in
locale **dai safetensors ufficiali di Mistral** (`consolidated-0000{1..4}-of-00004.safetensors`,
63,3 GB, più `params.json` e `tekken.json`). I GGUF della community sono serviti solo a leggere la
struttura.

- Gli esperti MXFP4 si copiano senza riquantizzarli (da verificare sull'header dei safetensors).
- I pesi densi si quantizzano con gli encoder di `rustico-quant` (Q5_K/Q6_K, BF16).
- Comando `rustico convert-nemochonk --src <cartella> --out <file.gguf>` (`--dense balanced|bf16`):
  nomi dei tensori, iperparametri da `params.json`, tokenizer da `tekken.json`, senza template.
- Nel rilascio i tensori degli esperti (e router, shared expert) stanno sotto il sottolayer del
  mixer; il sottolayer `E` è vuoto. La FFN densa sta sotto il proprio sottolayer `-`.
- Controllo: confronto con l'uscita del convertitore di llama.cpp (`conversion/nemochonk.py`) sugli
  stessi safetensors.

## 3. Memoria

Un esperto (due matrici 768×4096 MXFP4) è 3,19 MiB; un layer MoE intero 1,59 GiB. Ripartizione
prevista, **senza copie doppie**:

| Dove | Cosa | GiB (stima) |
|---|---|---:|
| B60 | pesi non instradati | ~3,1 |
| B60 | esperti residenti (i più usati) | ~17 |
| B60 | KV, stati GDP, indexer, buffer di lavoro | ~2 |
| RAM | esperti restanti | ~27,6 (29,6 GB) |

La ripartizione la decide il planner in base a `--vram-budget`; le pagine mmap degli esperti
caricati sulla scheda vanno rilasciate (`madvise`), altrimenti occupano RAM due volte.

Misurato in F2 (`docs/bench/2026-12-22-nemochonk-esperti-cpu.md`): i kernel CPU leggono circa 12,6 GB/s
su 8 thread, meno dei 19 ipotizzati qui sotto.

Banda: 28 layer × 10 esperti × 3,19 MiB ≈ 936 MB di pesi per token. Con il ~62% in RAM a
~19 GB/s il solo lato CPU limita a circa 30 tok/s. È un conto, **non una misura**.

## 4. Grafo (da `nemochonk.cpp`)

Stato residuo: 3 flussi larghi `n_embd`, inizializzati tutti con l'embedding. Per ogni layer:

1. `x = RMSNorm_attn(hc_attn_read · flussi)`.
2. Nei layer MoE: `r = RMSNorm_pre_exp(hc_moe_read · flussi)`, preso **prima** del mixer.
3. Mixer: GDP oppure MQA.
4. `flussi = hc_attn_mix · flussi + hc_attn_write ⊗ uscita`.
5. FFN: `y = RMSNorm_ffn(hc_ffn_read · flussi)`, poi MoE o FFN densa, poi la stessa scrittura con
   `hc_ffn_*`.

Alla fine `output_norm(hc_head_read · flussi)` e `output`.

**GDP** (h=24 gruppi, stato 128, v per gruppo 64, 3 passi di Householder per token): `wq/wk/wv` →
conv causale 4 → SiLU; q e k normalizzati L2; `beta = sigmoid(ssm_beta·x)`,
`g = softplus(ssm_alpha·x + ssm_dt) · ssm_a`; ricorrenza delta-net; uscita × `SiLU(wg·x)`, RMSNorm
per gruppo, `ssm_norm`, `wo`.

**MQA sparsa**: nessun RoPE, nessuna norma su q/k, scala `1/sqrt(256)`. Indexer: chiavi
`LayerNorm(indexer_attn_k·x)` in cache, query `indexer_attn_q_b·LayerNorm(x)` (4 teste da 128), pesi
`indexer_proj·x / sqrt(dim·teste)`, top 2048. Con n_kv ≤ 2048 l'attenzione è densa.

**MoE latente**: logit `ffn_gate_inp·r`; scelta con sigmoide e bias `exp_probs_b` (in spazio
"score"); `l = ffn_latent_down·r`; per i 10 esperti `down·relu²(up·l)`, con pesi normalizzati e
scala 3,16; `RMSNorm` del latente; `uscita = shared(y) + ffn_latent_up·l`. La `relu²` ha clamp 16
(formula esatta da ricavare da ggml). **Il router e il latente vedono `r`, l'esperto condiviso `y`.**

**MXFP4**: blocchi da 32 valori, 17 byte: 1 byte di esponente E8M0 e 16 di nibble; il nibble basso
del byte `j` è il valore `j`, l'alto il valore `j+16`.

## 5. Tokenizer

`tokenizer.ggml.model = gpt2`, `pre = tekken-num3`: BPE a byte con regex Tekken e numeri in gruppi
di 3 allineati a destra; il template è nel GGUF. Da aggiungere a `rustico-tokenizer`.

## 6. Fasi

Ogni voce ha un test di confronto; nessuna affermazione di velocità senza `rustico bench` salvato.

- **F0 — Verifiche** ✅ sorgenti llama.cpp e header GGUF.
- **F1 — Riferimento CPU**
  - F1-conv convertitore safetensors → GGUF senza template (richiede i safetensors);
  - F1a dequantizzazione MXFP4 con golden da ggml;
  - F1b `NemoChonkConfig` e controllo delle forme dei tensori;
  - F1c tokenizer `tekken-num3` con golden da llama.cpp;
  - F1d blocchi f32: residuo a 3 flussi, FFN densa, MoE latente, GDP, indexer, MQA;
  - F1e grafo completo e confronto dei logit con llama.cpp (richiede il modello).
- **F2 — Memoria**: planner della divisione scheda/RAM; kernel CPU MXFP4 AVX2/AVX-512.
- **F3 — SYCL**: kernel MXFP4, GDP, indexer; MoE diviso tra scheda e CPU. Misurare subito il costo
  dei 28 scambi scheda↔host per token sul collegamento Thunderbolt 3.
- **F4 — Server**: template Mistral, `reasoning_effort`, tool call, scheduler e checkpoint.
- **F5 — Prestazioni**: MTP (file separato da 5 GB), batch, contesti lunghi.

Fuori ambito per ora: vision, CUDA, Vulkan.

## 7. Rischi

- La PR di llama.cpp è stata unita con "DSA long context" ancora da verificare: oltre 2048 token il
  riferimento va controllato anche contro il codice vLLM di Mistral.
- La RAM libera di questa macchina (~30 GB) lascia poco margine: se non basta, si riducono contesto
  e buffer prima di toccare la quantizzazione.
- L'MTP ha esperti propri e può non ripagarsi: la scheda del GGUF riporta risultati contrastanti.

## Estensione del 2026-12-22: CUDA e Vulkan

Su richiesta dell'utente entrano nel piano anche CUDA e Vulkan (prima fuori), sullo stesso branch e
senza merge: MILESTONES.md F6–F8.
