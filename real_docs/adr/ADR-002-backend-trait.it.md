# ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`

*Italiano · [English](ADR-002-backend-trait.md)*

- Stato: accettata (2026-12-09), da rivedere quando esiste il backend CUDA (M3) e l'ibrido (M4)
- Riferimenti: APP.md §4.1–4.2, MILESTONES M3, ADR-001

## Contesto

In M2 il modello esiste solo come riferimento CPU (`rustico_cpu::reference`): strutture dei pesi,
nomi dei tensori, controlli di forma e calcolo stanno insieme, per blocco. M3 introduce il trait
`Backend` e un grafo di produzione in `rustico-model` che deve girare uguale su CPU e su CUDA (e in
M4 su entrambi insieme: esperti freddi su CPU, il resto su GPU).

Tre cose vanno separate, ognuna in un solo posto:
1. **dove sono i pesi** (nomi GGUF, forme, controlli): conoscenza dell'architettura;
2. **come si calcola un blocco**: diversa per backend (riferimento f32, kernel AVX2, kernel CUDA fusi);
3. **in che ordine si compongono i blocchi** (il grafo): uguale per tutti i backend.

## Decisione

1. **`rustico-backend` definisce i contratti dei blocchi**, senza calcolo:
   - `QTensor<'m>`: vista di un tensore GGUF (tipo, forma, byte presi dal mmap, zero-copy);
   - `blocks`: le dimensioni di ogni blocco (`HcDims`, `DeltaNetDims`, `QsaDims` con `Rope`,
     `MoeDims`, `EngramParams`, `MtpDims`) e le **viste dei pesi** per blocco (`HcMixViews`,
     `DeltaNetViews`, `QsaViews`, `MoeViews`, `EngramViews`, `MtpViews`), fatte di `QTensor`;
   - il trait `Backend`: buffer di attivazioni, stati per sequenza e
     **op a livello di blocco** (`hc_mix`, `hc_combine`, `delta_net`, `sparse_attention`, `moe_ffn`,
     `engram`, più `embed`, `rms_norm`, `matmul`), con lotti di `n` token. Ogni backend
     "prepara" le viste nel proprio formato (`prepare_*`: dequantizza i vettori piccoli, carica in
     VRAM, riordina se serve) con tipi associati; le op ricevono i pesi preparati.
2. **`rustico-model` sa dove sono i pesi**: `qwen4exp::load_*` costruisce le viste per nome dal
   `GgufModel` e controlla le forme contro `ModelConfig`; `Dims::from_config` ricava le dimensioni.
   In seguito vi abita il grafo di produzione generico su `B: Backend`.
3. **Il riferimento CPU usa le stesse viste e dimensioni** (`from_views` al posto di `from_model`):
   nomi e forme non sono più duplicati, e il backend CPU (sotto-voce successiva) sarà il riferimento
   stesso dietro il trait, quindi confrontabile bit a bit con il grafo di M2.
4. Pesi con un lifetime `'m` (prestito dal mmap del `GgufModel`): tipi associati generici
   (`type Weight<'m>`), niente `unsafe` né `Arc` per tenere vivo il mmap.
5. Stream, eventi e memoria pinned di APP.md §4.2 entrano nel trait con il backend CUDA, quando
   c'è un uso reale da cui disegnarli.

## Conseguenze

- Le op a livello di blocco lasciano al backend CUDA la libertà di fondere (MILESTONES M3:
  "kernel fusi hyper-connections + RMSNorm + residual") senza cambiare il grafo.
- Un'architettura nuova aggiunge viste e op in `rustico-backend`: accettabile, le op sono comunque
  specifiche (DeltaNet, sparse attention).
- `rustico-cpu` e `rustico-model` dipendono da `rustico-backend`; `rustico-cpu` dipende già da
  `rustico-model` (D-016) per i caricatori: nessun ciclo, perché `rustico-model` non dipende da
  `rustico-cpu`.

## Alternative scartate

- **Op elementari** (matmul, norm, rope, softmax…) composte nel grafo: centinaia di lanci di kernel
  per token su GPU e niente fusione; contraddice APP.md §4.2 ("op layer-friendly").
- **Il backend carica i pesi per nome**: duplicherebbe i nomi GGUF in ogni backend.
- **Strutture di pesi generiche su `W` riempite con tensori del backend**: obbliga ogni backend a
  esporre un tipo tensore uniforme e sposta la preparazione (dequant dei vettori, upload) nel grafo.

## Note di implementazione (2026-12-09)

- Op del trait: `embed`, `matmul`, `rms_norm`, `hc_init`, `hc_mix` (con `inject` opzionale),
  `hc_combine`, `delta_net`, `sparse_attention`, `moe_ffn`, `engram`; buffer `n × larghezza`
  token dopo token; le op con stato avanzano la sequenza di `n` posizioni consecutive.
- `CpuBackend` (`rustico_cpu::CpuBackend`) delega al riferimento token per token: è la base di
  correttezza, non il backend CPU veloce (che arriva con l'offload MoE in M4).
- Il grafo (`rustico_model::qwen4exp::Model<'m, B>`) possiede il backend e i pesi preparati;
  `State<B>` è una sequenza, `Workspace<B>` i buffer per lotti fino a `max_batch` token.
  `forward(state, workspace, tokens, Logits::{None, Last, All}, out)`: per `Last` l'ultima riga del
  residuo passa da `copy_rows` (op aggiunta al trait) così il mixer finale e `output` girano su un
  token solo.
