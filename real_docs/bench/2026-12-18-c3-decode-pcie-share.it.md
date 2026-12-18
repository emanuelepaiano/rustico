# 2026-12-18 — C3: parte degli esperti mancanti sul PCIe nel decode — risultato negativo (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-c3-decode-pcie-share.md)*

Voce C3 di `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `rustico bench --pp 0 --tg 192 --depth 0
--ctx 4096 --decode-pcie-share F`, prove alternate. GPU 79–84 °C (deriva in calo lungo la serie), governor
`powersave` (D-029): confrontare solo prove vicine.

## Cosa è stato provato

`--decode-pcie-share F` (default 0 = spento): `round(F × mancanti)` degli esperti mancanti di un layer (non quelli in
ammissione alla cache) vengono copiati in memoria pinned con `ExpertCache::stream_group` (4 thread di copia),
caricati e calcolati dal matvec GPU raggruppato insieme a quelli in cache; la CPU tiene il resto. `F` è fisso,
quindi la divisione dipende solo da quanti esperti mancano (deterministica). In `CudaBackend::moe_ffn`.

## Risultati (decode tok/s)

| F | prova A | prova B | prova C |
|--:|--:|--:|--:|
| 0 | 36,6 | 33,4 | 32,9 / 31,3 |
| 0,1 | | 31,2 | |
| 0,2 | 32,2 / 33,1 | 30,5 | 30,1 |
| 0,35 | 32,2 / 30,8 | | |
| 0,5 | 28,3 / 28,4 | | |

(La prima prova di ogni serie era a freddo, 17,1 tok/s, scartata.) Ogni quota è **più lenta**, tanto più quanto è
alta: circa −6…−9% a 0,2 e −22% a 0,5.

## Perché (non misurato a parte)

Il modello del piano prevedeva ~−0,17 ms per layer (un esperto costa ~110 µs sul pool CPU, ~340 µs per due sul
PCIe, in parallelo). Mancavano i costi sul thread dell'host, prima che partano gli esperti CPU: quattro thread di
copia creati per layer (`stream_group`; ~40 creazioni da 4 per token), l'attesa dell'evento di staging precedente,
la copia RAM → pinned (che compete con il pool CPU per la banda RAM) e lo stream principale che aspetta l'upload.
Niente di questo si sovrappone agli esperti CPU. Una versione che lo faccia richiede un thread di copia
persistente, avviato subito dopo il routing, e i lanci degli esperti in cache separati da quelli caricati (due
passate raggruppate): una modifica più grande per un guadagno stimato ≤ 10%.

## Decisione

Resta come opzione sperimentale, **spenta di default**, senza effetto a 0 (percorso del decode invariato: valgono i
test di C2 e la baseline di C0). Non vale altro lavoro sui 6 GB prima delle altre voci; sulla scheda da 12 GB (meno
esperti mancanti per layer) serve ancora meno.
