# NemoChonk su B60: prestazioni (F5), 2026-12-22

Arc Pro B60, 8 thread CPU, `--vram-budget 22G`, contesto 8192, GGUF `balanced`.

## Esperti residenti scelti in base all'uso

40% dei 14.336 esperti in VRAM. Statistiche raccolte su 4000 token di testi vari; verifica su
altri 4018: la quota di usi serviti dalla scheda passa dal 39,5% (primi N per strato) al 78,2%.

Decode (un token per volta, 96 token di testi non usati per le statistiche, cache dei file calda,
un solo processo, secondo e terzo passaggio):

| Residenti | ms/token | token/s | esperti su CPU/token | ms esperti CPU |
|---|---|---|---|---|
| primi N | 74–87 | 11,5–13,5 | 167 | 53–62 |
| più usati | 53–56 | 18–19 | 62 | 30–32 |

Sul server (tre richieste di chat, 128 token, secondo e terzo passaggio) la media passa da circa
8,1 a 9,8 token/s, con molto rumore (6,6–12,2): macchina non scarica.

## Avvio a freddo

Allo scaricamento il server libera la cache dei file del modello: al riavvio le prime richieste
rileggono gli esperti dal disco (1,5–6 token/s), poi risalgono.

## Costo di una chiamata con più token

1 token 83–93 ms, 4 token 306–312 ms, 8 token 583–593 ms (cache tiepida, primi N).
