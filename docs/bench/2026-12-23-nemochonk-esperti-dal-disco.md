# NemoChonk: esperti che non stanno tutti in RAM — 2026-12-23

`NemoChonk-Nano-95B-A7B-balanced.gguf` (51,9 GB), `rustico serve --ctx 4096`, RTX 3060 Laptop 6 GB,
i7-11800H, 38 GB di RAM (31–33 GiB disponibili), SSD Micron 3400 cifrato. Greedy, 80 token per risposta.
Sulla scheda 1,3 dei 44,6 GiB di esperti; gli altri 43,3 non entrano in RAM. Prima di ogni prova il
file è tolto dalla page cache e si usa una copia dello stesso file d'uso degli esperti.

## Causa

Prima, se gli esperti non entravano tutti in RAM, all'avvio non se ne leggeva nessuno: la prima
risposta leggeva 19 GiB dal disco, durante la generazione. Con gli esperti già in RAM: 14,3 tok/s.

## Modifiche

1. **Avvio**: si leggono in RAM gli esperti più usati nelle esecuzioni precedenti, lasciando liberi 3 GiB.
2. **Generazione**: appena il router sceglie, si chiedono al disco tutti insieme gli esperti del layer
   (solo se non stanno tutti in RAM).
3. **Lettori all'avvio** da 4 a 8.

## Disco (3 GiB a offset casuali, blocchi da 3,2 MiB)

| lettura | 4 thread | 8 thread |
|---|---|---|
| dalla mmap con `MADV_WILLNEED` (come rustico) | 1,47 GB/s | 2,31 GB/s |
| `O_DIRECT` | 3,44 GB/s | 3,43 GB/s |

`O_DIRECT` non è usato: vorrebbe una cache degli esperti nostra al posto della page cache.

## Risultati

Prima: 2 prove. Dopo: 6 prove (due intervallate a quelle senza la modifica 2). Media (minimo–massimo).

| richiesta (nell'ordine) | primo token, prima | dopo | tok/s, prima | dopo |
|---|---|---|---|---|
| codice, 35 token | 14,3 s | 4,9 s (4,4–5,3) | 5,9 | 8,7 (8,2–9,2) |
| spiegazione, 32 | 4,3 s | 2,1 s (2,0–2,3) | 7,4 | 10,9 (10,3–11,4) |
| storia in italiano, 31 | 1,9–2,0 s | 1,1–1,8 s | 11,7 | 11,5 (8,9–14,4) |
| codice, ripetuta | 1,3 s | 1,3–1,8 s | 14,3 | 14,4–14,8 |

- Letti dal disco nella prima richiesta: 19,0 → 6,5–6,9 GiB.
- **Avvio: 7 → 20–27 s**. Sommando avvio e prime tre risposte: 58–59 s prima, 49–61 s dopo. Il tempo
  totale all'inizio è quindi quasi uguale: si sposta dalla prima risposta all'avvio.
- A regime (esperti già in RAM) non cambia nulla: lì conta la banda della RAM.
- La terza richiesta oscilla molto e in tre prove su sei è più lenta di prima; causa non accertata.
- Il testo generato è identico in tutte le prove (stesso MD5 per richiesta).

Contributi:

- solo modifica 2 (1 prova): prima richiesta 5,9 → 6,5 tok/s, primo token 11,5 s;
- modifiche 1 e 3 senza la 2 (2 prove): 3,2–3,8 tok/s, peggio di prima. La 2 è necessaria;
- margine di 5 o 8 GiB invece di 3: nessun vantaggio.

## Limiti

- Il guadagno dipende da quanto l'uso precedente somiglia al nuovo. Senza file d'uso si leggono gli
  esperti in ordine di indice: caso non misurato.
- Riempire la RAM spinge in swap pagine di altri programmi (circa 0,7 GiB per prova).
- **B60 non misurata** (scollegata). Il codice è comune ai tre backend. Se lì gli esperti dell'host
  entrano tutti in RAM, cambia solo il numero di lettori all'avvio.
