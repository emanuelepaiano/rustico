# Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`

*Italiano · [English](2026-12-10-prefix-cache.md)*

`rustico serve --ctx 16384 [--prefix-cache-ram 2G --prefix-block 1024]`, GSQ-RCO-IQ3_XXS, RTX 3060
6 GB, 1 slot. Prefisso comune di ~7100 token, tre code diverse (greedy, 24 token generati).

| Richiesta | Senza cache | Con cache | Token da cache |
|-----------|-------------|-----------|----------------|
| 0 (prefisso nuovo)         | 25.56 s | 23.65 s | 0 |
| 1 (stesso prefisso, altra coda) | 23.00 s | **3.99 s** | 6144 |
| 2 (stesso prompt della 0)  | 21.58 s | **3.43 s** | 6144 |

TTFT ~5.8× più basso sul prefisso riusato (6 blocchi da 1024 su 7098 token).

Correttezza: le richieste 0 e 1 danno lo stesso testo con e senza cache. La 2 con cache dà lo
stesso testo della 0 (come deve); **senza** cache la 2 differisce dalla 0 pur con prompt identico:
il percorso di base non è deterministico bit a bit (esperti su GPU o su CPU a seconda della
cache dinamica, somme in ordine diverso), quindi il confronto testuale esatto vale solo
finché il greedy non incontra un quasi-pareggio. Non è un effetto della cache.
Test deterministico: `prefix_cache_serves_shared_blocks` (modello finto) e
`rewind_matches_fresh_sequence` (export/import bit-exact a livello di backend).

## Disco (L2) e slot, stessa macchina

`--prefix-cache-ram 2G --kv-disk-cache DIR --kv-disk-zstd` (6 blocchi = 449.8 MiB sul disco):

| Scenario | Richiesta 0 | Token da cache |
|----------|-------------|----------------|
| Primo avvio (cache vuota)          | 26.9 s | 0 |
| Dopo riavvio (RAM vuota, disco ok) | 7.0 s  | 6144 (letti dal disco) |

Slot (`--slot-save-path`), prompt di 2740 token: save 0.51 s (99.5 MB), restore 0.31 s;
la richiesta che continua la sequenza ripristinata: 1.04 s invece di 11.65 s (2740 token dalla
cache), testo identico alla valutazione da zero.

Overhead della cattura (checkpoint + export per blocco): prima richiesta 23.7 s → 25.6–26.9 s.
