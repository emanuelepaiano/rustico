# Sito di rustico

Sito statico (HTML + Tailwind da CDN, nessuna build Node). Si apre con qualunque server di file:

```bash
cd site && python3 -m http.server 8000     # poi http://localhost:8000/
```

- `index.html`, `install.html`, `docs.html`, `examples.html`: le pagine (contenuti in italiano).
- `assets/site.js`: header, footer, pulsanti «copia», tab e indice laterale condivisi.
- `assets/site.css`: stili dei blocchi di codice e della prosa.
- `assets/logo.svg`: **logo provvisorio**; sostituiscilo con quello definitivo (stesso nome file).

I numeri di memoria in `examples.html` vengono da `rustico inspect --vram-budget … --ctx …`;
le velocità da `docs/bench/`. Quando si misura su 12 GB, aggiornare la scheda «12 GB» con il benchmark datato.
