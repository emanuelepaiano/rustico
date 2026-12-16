# Idea: inferenza distribuita tra più istanze di `rustico`

Stato: **idea, non pianificata**. Da rivalutare dopo la sezione P0 di `MILESTONES.md`. Le cifre di
latenza qui sotto sono **stime da verificare** con misure sulle macchine reali (AGENTS.md §2.3).

## Obiettivo

Più minipc collegati in rete (10 GbE o USB4, e se possibile anche 1 GbE) che mettono insieme la
potenza di calcolo per eseguire un unico modello.

## Strategie possibili

| Strategia | Cosa si guadagna | Costo di rete | Adatta a rustico? |
|---|---|---|---|
| **Pipeline per layer** (macchina A i layer 0–19, B i layer 20–39) | Capacità: più VRAM e RAM totali, quindi più esperti in cache e meno CPU; modelli più grandi (es. Q8) | Un salto per token, attivazioni di pochi KB | Sì, è la più semplice |
| **Expert parallelism** (gli esperti mancati vanno alla RAM e CPU di un altro nodo) | Banda RAM e core aggregati per gli esperti | Un round trip **per layer**, ~40 per token | Solo con rete veloce |
| **Parallelismo di richieste** (il router M9 smista le richieste tra istanze) | Throughput aggregato | Quasi nullo | Sì, già pianificato in M9; non accelera la singola richiesta |
| **Tensor parallelism** | Poco per questo carico | Troppe sincronizzazioni | No |

La pipeline per layer **non rende più veloce un singolo token**, perché i layer restano
sequenziali. Con ≥ 2 sequenze in decode, però, i micro-batch si sfasano tra i nodi e il throughput
sale: è lo stesso schema di **P0.8** (micro-batch sfasati), e conviene farle in modo coerente.

## Il vincolo è la latenza, non la banda

Le attivazioni sono piccole: un token a 2048 dimensioni in f32 pesa 8 KB (~65 µs di trasmissione a
1 Gb/s, ~6 µs a 10 Gb/s). Pesa di più il round trip (RTT). Oggi un layer MoE in decode dura circa
400 µs, ~35 ms per token.

| Collegamento | RTT tipico (stima) | Costo di 40 round trip per token | Effetto |
|---|---|---|---|
| 10 GbE (TCP ben configurato) | ~50–100 µs | ~2–4 ms | Accettabile; nascondibile sovrapponendo il calcolo |
| USB4 / Thunderbolt in modalità rete | ~100–200 µs | ~4–8 ms | Come sopra, ma solo punto a punto: 2 nodi, o 3 in catena |
| 1 GbE | ~200–500 µs | ~8–20 ms | Si mangia quasi tutto il guadagno dell'expert parallelism |

Quindi: con 10 GbE o USB4 l'expert parallelism è realistico; con 1 GbE funziona solo la pipeline
per layer (1 salto per token).

## Perché con minipc poco dotati di GPU conviene

Il decode è limitato dalla banda RAM. Con gli esperti divisi su N nodi ognuno legge solo il suo
pezzo: a parità di latenza di rete la banda si somma. È la ragione più forte per l'expert
parallelism.

## Disegno proposto

Un unico livello di trasporto con più modalità, scelte a runtime in base a ciò che si misura:

- **Pipeline per layer** (1 salto per token): funziona anche a 1 GbE, è il ripiego.
- **Esperti remoti per layer**: ogni nodo tiene un sottoinsieme degli esperti in RAM. Il
  coordinatore invia `x` e gli id degli esperti a tutti i nodi insieme, i nodi calcolano in
  parallelo e restituiscono i risultati (8 KB a nodo). Va sovrapposto al lavoro locale, come già
  avviene per CPU e GPU in `CudaBackend::moe_ffn`.
- **Autoscelta**: un comando `rustico netbench` misura RTT e banda tra i nodi e sceglie la
  modalità. Se a 1 GbE l'expert parallelism non conviene, ripiega sulla pipeline.
- Trait nuovo (es. `Stage`) dietro cui stanno le modalità; i tipi CUDA restano in `rustico-cuda`
  (AGENTS.md §2.5).

## Misure da fare prima di decidere

1. RTT e banda reali, a pacchetti da 8 KB, su 10 GbE, USB4 e 1 GbE (`rustico netbench`).
2. Dimensione effettiva delle attivazioni tra i layer: con le hyper-connections (HC) potrebbero
   essere più grandi del solo stato nascosto.
3. Costo della CPU di rete sui minipc: una NIC 10 GbE con un thread che fa spin ruba core agli
   esperti (vedi P0.2 e P0.5 per lo spin dei worker).

## Prossimi passi (quando si riprenderà)

- ADR in `docs/adr/` con le due modalità e le misure sopra.
- Nuova milestone in `MILESTONES.md` dopo P0 (AGENTS.md §10: nessun lavoro su router o altro prima
  della chiusura di quanto prioritario, salvo richiesta dell'utente).
- Verificare la compatibilità con la cache degli esperti in VRAM e con la politica di
  prefetch (P0.4), perché lo stesso esperto potrebbe vivere su un altro nodo.
