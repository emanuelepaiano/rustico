# Bozze lunghe dal testo della richiesta, e speculazione su Vulkan — 2026-12-23

## 1. Bozze dal testo della richiesta

Con `--spec mtp` rustico cerca già nel testo della richiesta un passaggio uguale a quello che sta
scrivendo, ma proponeva al massimo 4 token. Ora, dopo 8 token uguali, la bozza può arrivare a
`--draft-max`. La lunghezza parte da 8, cresce della metà quando una bozza piena è accettata per
intero e si accorcia a un errore (`next_lookup_k`).

RTX 3060 12 GB, `--spec mtp --spec-force`, greedy, 256 token, tok/s medi dei due giri:

| richiesta | IQ3_S prima | IQ3_S, `--draft-max 48` | Q4_K_M prima | Q4_K_M, `--draft-max 48` |
|---|---|---|---|---|
| riscrittura di uno script, un nome cambiato | 107 | **202** | 92 | **144** |
| elenco con due numeri cambiati per riga | 80 | 79 | 73 | 70 |
| elenco convertito in JSON | 84 | 84 | 75 | 74 |
| spiegazione (testo nuovo) | 68 | 69 | 58 | 60 |

- Con `--draft-max 8` (predefinito) la riscrittura con IQ3_S va a 121 tok/s.
- Temperatura 0,7, IQ3_S, `--draft-max 48`: 201 tok/s sulla riscrittura (nessuna misura di prima).
- Portatile, 6 GB, IQ3_XXS, 100 token: riscrittura 59–65 → 75–84 tok/s; il resto nel rumore. Prove
  con pause: senza, la CPU arriva a 93 °C, scende a 800 MHz e i numeri non valgono.
- Provato e scartato: bozze sempre di 48 token dopo 8 uguali. Riscrittura 250 tok/s, ma elenco con i
  numeri cambiati 80 → 61.

## 2. Vulkan

Mancavano le funzioni che rendono economico scartare una bozza. Ora:

- **ritorno indietro**: la passata scrive in una seconda coppia di buffer; dopo un errore si riesegue
  solo la ricorrenza DeltaNet dagli ingressi salvati, non il modello;
- **taglio della cache di attenzione**: cambia solo la lunghezza;
- **token migliore scelto sulla scheda** (`argmax.comp`): prima si scaricavano tutti i punteggi.

RTX 3060 Laptop, IQ3_XXS, passata di 8 token, mediane di 40 giri, due prove
(`going_back_into_a_verification_pass_matches_a_rerun`):

| | 4 layer: prima | dopo | 12 layer: prima | dopo |
|---|---|---|---|---|
| verifica | 58–65 ms | 46 ms | 118–125 ms | 97–104 ms |
| ritorno indietro | 20–22 ms | 1,5 ms | 43–49 ms | 2,4 ms |

Correttezza: ricorrenza, Engram e attenzione identici bit per bit a chi esegue solo i token tenuti;
primi 4 layer contro la CPU, errore massimo 2,3e-6.

**Limiti**

- Velocità col modello intero **non misurata**: serve una scheda che lo contenga (B60, scollegata).
- Su una scheda più piccola del modello Vulkan non è utilizzabile: `serve` si rifiuta di partire, e
  forzandolo i layer rimasti fuori usano il calcolo di riferimento della CPU, lentissimo.
- Con temperatura maggiore di 0 i punteggi si scaricano ancora tutti.
