# NemoChonk: esperti sulla scheda che seguono il testo — 2026-12-24

`NemoChonk-Nano-95B-A7B-balanced.gguf` (51,9 GB). Finora gli esperti residenti erano scelti al
caricamento, dalle statistiche d'uso, e non cambiavano più. Ora, dopo ogni passaggio, alcuni esperti
appena eseguiti dalla CPU possono prendere il posto dei meno usati del loro strato.

**La B60, per cui la modifica è pensata, non era collegata: per quella scheda ci sono solo simulazioni.**

## Simulazione (scelte del router registrate sul modello vero, 5300 posti come sulla B60)

Quattro testi in fila nella stessa sessione, statistiche d'uso dell'utente (568 token). Quota di usi
eseguiti dalla scheda in generazione:

| testo | fissi | adattivi | scambi per token | massimo per un insieme fisso scelto a posteriori |
|---|---|---|---|---|
| codice | 36,8% | 76,9% | 3,5 | 90,0% |
| italiano | 69,8% | 83,0% | 3,1 | 96,8% |
| matematica | 37,3% | 78,8% | 4,7 | 96,3% |

Il massimo è calcolato su tutto il testo, prompt compreso. Il quarto testo (riassunto di un documento)
si è fermato durante il prompt per il limite di tempo dello script.

Politica: punteggio = usi che dimezzano ogni 100 token, sopra un minimo dalle statistiche precedenti
(peso 10 token); si scambia solo con 5 usi di vantaggio, al massimo 8 scambi per token.
Con un costo **ipotizzato** di 0,15 ms per esperto su CPU e 1,4 ms per scambio, esperti e scambi
passano da 21,9 a 13,8 ms per token. Le costanti sono state scelte sugli stessi testi: vanno ricontrollate.

Lettura del prompt a blocchi di 64 token, per tetto di scambi a blocco (quota sulla scheda):

| tetto | codice | italiano | matematica | documento |
|---|---|---|---|---|
| fissi | 29% | 76% | 56% | 42% |
| 32 | 46% | 65% | 55% | 60% |
| **64** | 52% | 64% | 56% | 65% |
| 128 | 61% | 63% | 56% | 71% |
| 512 | 74% | 60% | 56% | 76% |

Il prompt italiano (31 token) peggiora perché la scheda è ancora sistemata per il codice venuto prima.

## RTX 3060 Laptop 6 GB (1,3 GiB di esperti sulla scheda, il resto in RAM e su disco)

`serve --ctx 4096`, un prompt di codice, greedy, prove alternate, ogni volta la stessa copia delle
statistiche. `fissi` = `--expert-cache 0`. tok/s misurati su 20 token, che finiscono al token indicato:

| prova | 20 | 60 | 140 | 220 | 300 | 380 |
|---|---|---|---|---|---|---|
| fissi 1 | 2,9 | 7,7 | 10,6 | 5,5 | 8,8 | – |
| adattivi 1 | 2,6 | 7,7 | 13,7 | 8,6 | 12,1 | 15,0 |
| fissi 2 | 2,6 | 6,5 | 11,2 | 8,8 | 8,9 | – |
| adattivi 2 | 2,8 | 9,3 | 13,4 | 8,3 | 11,7 | 14,6 |
| fissi 3 | 2,9 | 8,3 | 10,9 | 8,7 | 12,5 | 11,8 |
| adattivi 3 | 2,8 | 7,3 | 13,9 | 9,0 | 12,3 | 13,3 |
| adattivi 4 (binario finale) | 3,2 | 8,3 | 15,0 | 10,5 | 8,7 | 11,1 |
| fissi 4 (binario finale) | 3,0 | 8,7 | 11,8 | 7,7 | 12,0 | 12,1 |

- Usi sulla scheda: 1,2–1,4% → 28,2%; 902 scambi in 0,7–0,8 s.
- Al token 140 gli adattivi sono sempre avanti; dopo le prove si mescolano. **Un guadagno stabile di
  velocità su questa scheda non è dimostrato**: qui contano soprattutto disco e RAM.
- **Due prove adattive precedenti sono state molto più lente** (0,5 tok/s sui primi 20 token; 84 token in
  150 s). In entrambe la lettura iniziale degli esperti, che precede ogni scambio, era già due volte più
  lenta (35 s contro 14–20). Il caso non si è ripetuto in 4 prove; la causa non è accertata.

## Da misurare sulla B60

Suite SYCL, poi fissi contro adattivi sugli stessi testi (generazione e prompt), costo reale di uno
scambio via Thunderbolt, e di conseguenza i tetti e il margine.
