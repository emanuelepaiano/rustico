# NemoChonk: esperti sulla scheda che seguono il testo — 2026-12-24

`NemoChonk-Nano-95B-A7B-balanced.gguf` (51,9 GB). Finora gli esperti residenti erano scelti al
caricamento, dalle statistiche d'uso, e non cambiavano più. Ora, dopo ogni passaggio, alcuni esperti
appena eseguiti dalla CPU possono prendere il posto dei meno usati del loro strato.

**Sulla B60: 26,8 → 29,6 tok/s in generazione (+10%) su cinque testi diversi.** La prima versione, tarata
solo in simulazione, era invece più lenta (circa 15 contro 21 tok/s): vedi in fondo.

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

Dopo le modifiche per la B60 (una prova per versione, 128 token, due testi): adattivi 12,3 tok/s, fissi 10,6.

## Arc Pro B60 (Thunderbolt, SYCL, 19,1 GiB di esperti sulla scheda, 25,5 in RAM)

`serve --sycl 0 --ctx 4096`, cinque testi in fila, greedy, 128 token l'uno, stessa copia delle statistiche.
I 38 GB di RAM del portatile bastano appena.

### Perché la prima versione era più lenta

| ms per token, primo testo | totale | esperti su CPU | scambi | esperti su CPU per token |
|---|---|---|---|---|
| fissi | 54,7 | 40,1 | – | 144 |
| adattivi, prima versione | 74,3 | 44,0 | 14,7 | 62 |

- L'esperto che usciva dalla scheda non era in RAM: la CPU lo leggeva dal disco mentre generava.
- `read_ahead` chiedeva la matrice intera, ma il kernel legge al massimo `read_ahead_kb` (128 KiB) per
  richiesta: arrivava l'8%. Il difetto c'era già e riguardava anche gli esperti letti dal disco.
- La generazione aspettava ogni trasferimento, circa 2 ms.

### Modifiche

1. Un esperto esce solo quando la sua copia è già in RAM; la lettura la chiede un thread a parte (`pager`).
2. La RAM di chi sale sulla scheda si libera; all'avvio si liberano le copie lasciate dal caricamento e si
   leggono i residenti meno usati, i primi a uscire (circa 4 GiB).
3. `read_ahead` chiede a blocchi di 128 KiB.
4. I trasferimenti si accodano dietro il lavoro di uno strato, mentre la CPU esegue i suoi esperti.
5. Margine da 5 a 10 usi: misurati 1,4 ms per scambio e 0,18 ms per esperto su CPU, il pareggio è a 8.

### Risultato (prove alternate, margine 10, CPU a 2,5–2,7 GHz)

| prova | fissi | adattivi |
|---|---|---|
| 1 | 26,6 | 29,4 |
| 2 | 27,0 | 29,8 |
| 3 (binario pulito) | 27,0 | 29,6 |

Terza prova, per testo:

| testo | prompt fissi | prompt adattivi | generazione fissi | generazione adattivi |
|---|---|---|---|---|
| codice (639 token) | 48,7 | 54,2 | 23,1 | 25,7 |
| italiano (31) | 87,2 | 77,7 | 34,3 | 34,1 |
| matematica (40) | 63,9 | 60,6 | 23,2 | 25,6 |
| documento (786) | 57,9 | 76,1 | 25,7 | 31,5 |
| inglese (30) | 76,0 | 80,3 | 31,3 | 32,3 |

- Usi sulla scheda: 48,2% → 67,6%.
- I due prompt lunghi sono più veloci; su quelli corti il risultato varia (da −11% a +6%).
- Margine 5, CPU a 1,3–1,4 GHz: 22,7–22,8 contro 21,1–21,5. Margine 15: usi sulla scheda 66%; velocità non
  confrontabile, perché la frequenza della CPU è cambiata durante la prova.
- **Il calore conta quanto gli scambi**: poco dopo l'avvio del portatile la CPU stava a 1,3–1,4 GHz e le stesse prove
  fisse davano 21 tok/s invece di 27. I 42 tok/s del 22 dicembre erano con statistiche adatte al testo.
- Ogni testo legge 0,4–3 GiB dal disco, in sottofondo. Con più RAM non servirebbe.
