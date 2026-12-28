# NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22)

`NemoChonk-Nano-95B-A7B-balanced.gguf` (51,9 GB, dai safetensors di Mistral). B60 in box Thunderbolt 3,
i7-11800H, 38 GB di RAM, 8 thread per gli esperti sulla CPU, contesto 4096, budget VRAM 22 GiB
(`rustico_moe::nemochonk::split`). Carico della macchina all'inizio: 2,6.

```
RUSTICO_NEMOCHONK_GGUF=… RUSTICO_NEMOCHONK_REF=… cargo test --release -p rustico-sycl \
  --test nemochonk released_model_matches -- --ignored --nocapture
```

## Correttezza contro llama.cpp (71cc0a444), 13 token

- Livello per livello (ogni livello parte dai flussi di llama.cpp): `attn_norm` ≤ 2,6e-7, `l_out`
  ≤ 2,2e-2, `ffn_moe_out` ≤ 1,8e-2, `kqv_out` ≤ 6,3e-2.
- A corsa libera: top-1 uguale 13/13, KL ≤ 8,8e-3.
- `kqv_out` è lontano da llama.cpp per l'arrotondamento delle attivazioni (q8_1 a blocchi di 32 contro
  Q8_K a blocchi di 256): in f32 puro (`released_model_in_float_matches_the_cpu_reference`, 6 token)
  scheda e CPU coincidono entro 5e-6 (`attn_norm` entro 3,1e-7).

## Velocità (decode greedy di 32 token dopo il prompt di 13)

| corsa | token/s | esperti sulla CPU, ms a token |
|---|---|---|
| 0 (pagine da caricare) | 7,05 | 111 |
| 1 | 15,93 | 34 |
| 2 | 15,63 | 35 |

A token: 116 esperti sulla scheda e 164 sulla CPU (17,8 dei 44,6 GiB di esperti residenti, i primi di
ogni livello). Caricamento 9,5–20 s.

Limiti della misura: contesto di poche decine di token (attenzione quasi gratis); un solo prompt; il
prompt si legge un token alla volta (nessun prefill a blocchi); i due esecuzioni (scheda e CPU) non
sono sovrapposte oltre agli esperti di un livello.
