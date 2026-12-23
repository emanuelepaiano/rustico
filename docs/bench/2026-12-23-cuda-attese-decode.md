# CUDA: meno attese della GPU in decode — 2026-12-23

RTX 3060 12 GB (`seldon`, VM, Xeon E5-2680 v4), Qwen4-35B, server con `--ctx 64000
--cache-type-k q4_0 --spec mtp --spec-force --draft-max 48` (Q4_K_M anche `--cpu-threads 14`).

## Dove andava il tempo

`nsys` sul server mentre genera testo nuovo: la GPU calcolava per il 70% circa del tempo. I prodotti
densi sono già al limite della memoria (`lm_head` Q8_0: 540 MB in 1,59 ms, ~340 GB/s): il margine era
nelle attese.

## Cosa è cambiato

1. **Shared expert durante il routing**: non dipende dagli esperti scelti, quindi parte subito dietro
   la copia dei punteggi del router. Router e token per la CPU tornano con una sola copia asincrona.
2. **Esperti sulla CPU avviati mentre l'host lancia quelli sulla GPU** (`CpuExperts::run_beside`).
3. **Scelta del posto da liberare**: si chiede al driver se un posto è libero solo per i candidati
   col punteggio più basso, non per tutti i 176. La scelta è la stessa.
4. **Routing sull'host**: si selezionano i primi 8 esperti invece di ordinare tutti i 256 punteggi.
   Stesso risultato (test con molti pari merito).

## Risultati

Server, greedy, 200 token, tok/s dei due giri, prove alternate prima/dopo/prima/dopo:

| | Q4_K_M prima | dopo | IQ3_S prima | dopo |
|---|---|---|---|---|
| testo nuovo | 55/57, 56/55 | **62/61, 61/61** | 69/66, 70/65 | **75/72, 78/75** |
| riscrittura | 133–138 | 139–140 | 184–186 | 187–191 |
| modifiche fitte | 69–70 | 71–73 | 77–78 | 83–84 |
| conversione in JSON | 68–79 | 70–74 | 83–84 | 89–92 |
| ms per passata | 42,7 / 41,7 | 39,6 / 39,6 | 35,5 / 35,5 | 33,0 / 33,4 |

`rustico bench`, solo il punto 1: `tg128` 65,4 → 69,3 tok/s (IQ3_S). I punti 2 e 3 da soli restano nel
rumore di `rustico bench`.

## Provato e scartato

- `--decode-pcie-share 0.5`: media 84 → 58 tok/s con Q4_K_M.
- Risveglio dei thread CPU ad albero e barriere sul lavoro finito: nessun guadagno.
- `RUSTICO_CPU_SPIN_US=1000` o `3000`: +4% col solo punto 1, 1–3% nel bench col punto 2. Resta 0: tiene i
  core sempre accesi, e sul portatile il calore costa di più.

## Cosa resta

L'attesa più grande è ancora il calcolo degli esperti che non stanno nella scheda: dipende dalla VRAM.
