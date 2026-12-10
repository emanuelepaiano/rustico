# Speculative decoding con drafter n-gram (M7, prima parte)

`rustico serve --ctx 8192 [--spec ngram [--spec-force]]`, GSQ-RCO-IQ3_XXS, RTX 3060 6 GB,
`scripts/spec_check.py` (3 prompt greedy, 160 token: codice, lista, prosa). Verifica di un draft:
un solo passaggio su `[last, draft…]` con i logit di ogni posizione; se il draft è in parte errato
si torna indietro (copia degli stati DeltaNet in VRAM + `rewind` di KV ed Engram) e si rieseguono
i token tenuti.

| Configurazione | codice | lista | prosa |
|----------------|--------|-------|-------|
| senza speculazione                       | 25.5 tok/s | 38.1 | 23.5 |
| `--spec ngram --spec-force` (sempre)     | 13.9 | 22.7 | 16.0 |
| `--spec ngram` (modello di costo, default) | 26.7 | 36.0 | 21.1 |

Con `--spec-force`: 121 passaggi di verifica, 370 token proposti, 183 accettati (49%), 67
rollback; **149 ms per passaggio di verifica** (media ~4 token) contro ~26 ms di un passo di
decode, 56 ms per rollback.

## Perché non conviene su questa macchina

Con gli esperti in parte su CPU un passaggio di `n` token legge circa `n` volte gli esperti di un
token solo (i token scelgono esperti diversi: nessun riuso): ~37 ms per token verificato contro
26 ms per un token decodificato. Anche con accettazione del 100% il guadagno atteso è < 1.
Il modello di costo (`SpecCosts`, misura online di decode / verifica / rollback / accettazione)
lo rileva e tiene la speculazione spenta (una sonda ogni 128 occasioni): nessuna regressione
(25.5 → 26.7, 38.1 → 36.0, 23.5 → 21.1: rumore di misura tra due avvii).

Uscita M7 (speedup ≥ 15%, O9) **non raggiunta** con il drafter n-gram su questo hardware.
Leve: verifica più economica (batch di esperti vicini, esperti in cache per i token del draft),
MTP (un solo token extra, riuso degli esperti condivisi), stati intermedi dal kernel DeltaNet
per evitare la riesecuzione dopo un rollback.

## Correttezza

Test deterministico (modello finto): output greedy identico con e senza speculazione, anche con
draft sbagliati, stop token nel mezzo di un draft, `max_tokens`, slot riutilizzabile dopo uno
stop (`speculative_greedy_output_equals_sequential`, `speculation_respects_stops_…`).
Modello reale con `--spec-force`: codice e lista identici ai testi senza speculazione; la prosa
differisce dal carattere 69 (il percorso base non è deterministico bit a bit, vedi
`2026-12-10-prefix-cache.md`: una verifica a batch usa kernel diversi dal decode singolo).

## Costo di verifica per lunghezza del batch (limite superiore per MTP)

`--spec ngram --spec-force --draft-max k`, stessi 3 prompt, `scripts/spec_check.py`:

| k | token/passaggio | ms/passaggio | ms/token | accettazione | rollback (ms) | tok/s codice / lista / prosa |
|---|-----------------|--------------|----------|--------------|---------------|------------------------------|
| – (decode) | 1 | 26 | 26 | – | – | 25.5 / 38.1 / 23.5 |
| 1 | 2 | 47.9 | 24 | 68% | 32.4 | 24.6 / 43.0 / 21.1 |
| 2 | 3 | 115.4 | 38 | 63% | 49.7 | 13.9 / 20.0 / 12.7 |
| 8 (max) | ~4 | 148.7 | 37 | 49% | 55.7 | 13.9 / 22.7 / 16.0 |

Due token costano ~2× uno (48 vs 26 ms): i token di un batch scelgono esperti diversi e il
lavoro CPU è proporzionale. Un drafter MTP con k=1 (costo di bozza trascurabile, accettazione `p`)
rende `(1+p)` token in `48 + 3 + (1−p)·32` ms contro `26·(1+p)` del decode: pareggio a
`p ≈ 0.98`, a `p = 1` il guadagno è +0%. Nemmeno con stati intermedi del kernel (rollback
gratis) si scende sotto `p ≈ 0.96`. MTP **non può dare speedup** con questa ripartizione degli
esperti, qualunque sia la qualità del drafter: non implementato (D-040).
