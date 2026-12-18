# 2026-12-18 — F2: drafter DFlash 2 sulla B60 (SYCL), tok/s e accettazione

*Italiano · [English](2026-12-18-f2-dflash2-sycl.md)*

Target Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `run --sycl 2` (Arc Pro B60, OpenCL), drafter `qwen4-dflash2-bf16.gguf`
(lo stesso di `2026-12-17-f2-dflash2-cpu.it.md`). Branch `feature/f2-dflash2`, commit `aacb9ac`. Build release
nuova (`--features sycl`); prima un'esecuzione non cronometrata (JIT).

## Cosa gira sul dispositivo

`DFlash<'a, OnBackend<SyclBackend>>` (`rustico_cpu::reference::dflash`): le matrici del drafter (fc, q/k/v/o,
gate/up/down, le due proiezioni conv per layer, `sel_proj`; BF16) sono preparate da un secondo `SyclBackend`
sulla stessa scheda; ogni prodotto è upload di `x` → `Backend::matmul` → download di `y`. Norme, convoluzioni a
due tap, RoPE, l'attenzione di ≤ 8 righe sulla finestra di contesto e il selettore a codebook restano
sull'host. La testa `output` del target gira nel workspace del modello sul dispositivo. `run`/`serve --sycl N
--spec dflash2 --drafter <gguf>` scelgono questa via; senza `--sycl` il drafter è il riferimento f32 su CPU.

## Identità greedy

- `rustico run --sycl 2 --temp 0 -n 64 -p "The history of the printing press"`: md5
  `d2425e3e23243ad3243549025270bf73` senza drafter, con `--spec dflash2` e con `--spec dflash2 --spec-force`
  (uguale alla baseline della sessione principale).
- `scripts/dflash_check.sh` (4 prompt chat × 128 token, `BACKEND="--sycl 2"`): id identici su tutti i prompt,
  con `--spec-force` e con la politica predefinita (`FORCE=""`).

## Velocità e accettazione (128 token, contesto corto, `--spec-force`: catena di 7, tutte verificate)

| Prompt | tg senza drafter | tg con drafter | Passi | Proposti | Accettati | Token per passo | Tenuti in posizione 1 / 2 / 3 / 4 |
|---|--:|--:|--:|--:|--:|--:|---|
| codice (`is_prime`) | 58,7 | **98,5** (×1,68) | 18 | 120 | 109 (90,8 %) | **7,06** | 100 / 100 / 89 / 83 % |
| matematica (somma 1..100) | 58,2 | 57,3 (×0,98) | 29 | 195 | 90 (46,2 %) | 4,10 | 86 / 59 / 48 / 38 % |
| chat (cielo blu) | 57,4 | 36,4 (×0,63) | 31 | 217 | 41 (18,9 %) | 2,32 | 71 / 45 / 16 % |
| prosa (racconto) | 57,4 | 32,2 (×0,56) | 51 | 350 | 46 (13,1 %) | 1,90 | 71 / 14 / 4 / 2 % |
| **tutti** | | | 129 | 882 | 286 (32,4 %) | **3,22** | |

tok/s = il "generation … after the first" del run. Senza drafter la stessa build fa 64,3 tok/s sul prompt
della stampa (senza template chat).

**Costo di un passo**: drafter 19,6–21,3 ms (sul riferimento CPU erano 2 250–3 715 ms), verifica di 8 righe
42,7–47,6 ms, un decode ~17,2 ms. Un passo costa ~66 ms ≈ 3,8 decode: la speculazione conviene solo sopra
~3,8 token per passo. Codice (7,06) sì, matematica (4,10) in pari, chat e prosa no.

**Politica predefinita** (senza `--spec-force`): il modello di costo propone di rado (6–8 passi per prompt,
1–2 bozze) e la velocità resta quella base: 61,0 / 60,0 / 59,0 / 54,8 tok/s (codice / matematica / chat /
prosa).

## Dove va il tempo, prossimi passi

- Verifica: 8 righe costano 2,7 decode (F0 aveva misurato 2,46×): lavoro di F1/F3.
- Drafter: ~45 prodotti, ognuno con un giro upload / download bloccante, più la testa del target su 7 righe.
  Tenere le attivazioni sul dispositivo (una coda, niente sync per prodotto) e fondere il lavoro piccolo per
  riga dovrebbe portarlo a pochi ms; con ~5 ms di drafter e la verifica di oggi il pareggio scende a ~3
  token per passo.
- I ≥ 150 tok/s del piano richiedono entrambe le cose (e F3).

## Secondo giro: prodotti raggruppati, attenzione e top-k su un pool (stesso giorno)

Profilo di una passata del drafter prima (timer temporanei, prompt chat): 17,5 ms = prodotti 7,2 (~57 giri
bloccanti), testa del target su 7 righe 4,8 (un matvec + 7 × 248k logit scaricati), attenzione sull'host 2,9
(a thread singolo, cresce col contesto fino alla finestra di 2048), top-k del selettore 1,2, il resto ~1,3.

Modifiche (`crates/rustico-cpu/src/reference/dflash.rs`): `DraftDevice::matmul_many` (prodotti con lo stesso
input: q/k/v, gate/up, k/v del contesto — un upload, tutti i prodotti in coda, poi i download); l'attenzione,
una (riga, testa) per task, e il top-k delle righe di bozza sul `ThreadPool` del drafter (8 worker non
pinnati). Stessa aritmetica per elemento: i test bit per bit passano ancora.

| Prompt | tg senza drafter | tg con drafter | × | Drafter ms per passo | Verifica ms per passo |
|---|--:|--:|--:|--:|--:|
| codice | 62,8 | **116,9** | 1,86 | 14,2 | 40,2 |
| matematica | 62,8 | **70,2** | 1,12 | 14,5 | 39,4 |
| chat | 62,8 | 42,5 | 0,68 | 15,5 | 40,1 |
| prosa | 62,8 | 37,5 | 0,60 | 15,6 | 38,6 |

Stesse bozze e accettazione di sopra (`--spec-force`, 128 token); id greedy identici su tutti e quattro, md5
del run sulla stampa invariato. La baseline di questo run è 62,8 tok/s (58 nel primo giro: la scheda era più
calda). Un passo costa ora ~55 ms ≈ 3,4 decode. Cosa resta nel drafter: la testa del target (~5 ms, un top-k
sul dispositivo eviterebbe di scaricare i logit) e ~35 prodotti.

## Terzo giro: il top-k della testa del target sul dispositivo (stesso giorno)

`Backend::top_k_rows` (default: download e `host::top_k`); `Model::head_rows_top_k`; `DraftTarget::head`
diventa `head_top_k`, così il drafter non vede più i 7 × 248k logit. Su SYCL, `rsycl_topk_parts`: un
work-group da 256 per (riga, pezzo di 16 384 colonne), ogni lane tiene i migliori k delle sue colonne
alternate, un albero di fusioni in memoria locale (valore, poi la colonna più bassa) lascia i migliori k del
pezzo; l'host fonde 16 × 16 coppie per riga (`host::merge_top_k`). Stessa scelta del `top_k` host, pareggi
compresi (`device_top_k_matches_the_host` su Level Zero e OpenCL; `merged_parts_give_the_row_top_k`).

Micro-benchmark, 7 × 248 320, k = 16 (OpenCL): top-k sul dispositivo 0,53 ms (pezzi da 2 048: 1,75; 4 096:
0,93; 65 536: 0,53; una prima versione con una lane per parte alternata e nessuna fusione di gruppo: 4,5 ms)
contro 2,65 ms di download dei logit più 1,1–1,6 ms di top-k sull'host.

| Prompt | tg senza drafter | tg con drafter | × | Drafter ms per passo | Verifica ms per passo |
|---|--:|--:|--:|--:|--:|
| codice | 62,6 | **112,2–119,2** (3 run) | 1,8–1,9 | 12,0–13,4 | 40,4–41,0 |
| matematica | 63,2 | **70,0** | 1,11 | 13,0 | 39,8 |
| chat | 62,8 | 45,7 | 0,73 | 12,0 | 39,7 |
| prosa | 62,4 | 40,2 | 0,64 | 11,9 | 38,2 |

Id greedy identici su tutti e quattro i prompt, md5 del run sulla stampa invariato. La passata del drafter è
passata da 20 → 14,5 → ~12,5 ms; un passo costa ~52 ms ≈ 3,3 decode. La verifica di 8 righe (~40 ms) ne è
ora tre quarti.

## Test (B60)

- `cargo test -p rustico-sycl --release` (`RUSTICO_SYCL_DEVICE=0`, Level Zero): matvec 7 ok (1 ignorato), qsa 2 ok.
- `--features golden --test golden_sycl --test multi_seq -- --ignored` (`RUSTICO_MODELS=~/Modelli`): golden 5
  ok (perplexity compresa, 104 s), `forward_multi_matches_single` ok.
- `rustico-cpu` `reference::dflash::tests::a_backend_device_matches_the_host_pass`: `OnBackend<CpuBackend>`
  contro il riferimento (hidden < 10⁻⁴, stesse bozze, buffer riusati).
