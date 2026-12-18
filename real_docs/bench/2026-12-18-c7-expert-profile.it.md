# 2026-12-18 — C7: avvio a caldo della cache esperti da un profilo — nessun guadagno robusto (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-c7-expert-profile.md)*

Voce C7 di `docs/piano-cuda.md`. Il meccanismo esiste già: `rustico serve --expert-stats FILE` carica i punteggi
per (layer, esperto) di una esecuzione precedente e all'avvio riempie la cache con gli esperti più caldi
(`warm_up_experts`), e riscrive il file allo spegnimento (SIGINT). Un profilo si costruisce quindi facendo girare
una volta il server con il flag su prompt tipici; non serve un nuovo comando. (L'idea della classifica
`--dump-routing` di Strata è la stessa.)

## Misura

Profilo: `spec_check.py --n 300` più tre prompt da chat (italiano/inglese, codice), 40 976 byte. Poi, con
`--cpu-threads 6 --prefill-gpu-min-tokens 8` fissi (la calibrazione all'avvio sceglie 4–8 thread da una volta
all'altra e sposta i numeri più dell'effetto), tre richieste su un server nuovo: 64, 64 e 200 token, su prompt non
presenti nel profilo. tok/s, avvio a freddo contro a caldo, alternati:

| prova | freddo | caldo |
|--|--|--|
| 1 | 21,0 / 22,5 / 30,4 | 23,4 / 20,1 / 24,2 |
| 2 | 16,4 / 19,3 / 25,8 | 18,0 / 16,1 / 18,6 |
| 3 | 16,8 / 15,8 / 21,1 | 15,2 / 13,4 / 16,5 |
| (dopo la correzione sotto) 1 | 17,7 / 16,7 / 24,3 | 23,2 / 18,4 / 25,8 |
| (dopo la correzione) 2 | 17,0 / 16,8 / 21,9 | 16,4 / 12,0 / 18,1 |

GPU 70–85 °C e calibrazione CPU che deriva (60 → 270 µs per coppia nella sessione): dentro una prova la prima
richiesta a volte va meglio a caldo (+11…+30%), le successive peggio che a freddo (la cache fredda si adatta ai
prompt veri in ~60 token, un profilo generico no). Nessun guadagno coerente.

## Cosa è cambiato

`warm_up_experts` ora smette di ammettere quando al pool restano meno di 384 MiB di budget: prima riempiva tutto il
budget, quindi il primo grande passo doveva subito prestare slot (restano 50 slot prestati nelle prove a caldo: lo
scratch del primo prefill si impara solo dopo che è girato).

## Decisione

Il flag resta com'è (spento se non dato, come già lo imposta `rustico tune`); un profilo non diventa il default.
Due cose lo farebbero rendere e non sono fatte: pesare il profilo per recenza/tipo di prompt, e una ricarica in
blocco dopo il prestito di C1b (≈ 0,4 s per prompt lungo secondo i numeri sopra: non vale un nuovo hook).
