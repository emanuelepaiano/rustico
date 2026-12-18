# Sito di rustico

Sito statico (HTML + Tailwind da CDN, nessuna build Node). Si apre con qualunque server di file:

```bash
cd site && python3 -m http.server 8000     # poi http://localhost:8000/ (reindirizza a it/ o en/)
```

- `index.html`: reindirizza alla lingua del browser (italiano → `it/`, altrimenti `en/`).
- `it/` e `en/`: le pagine `index.html`, `install.html`, `docs.html`, `examples.html`, `tutorial-nvidia.html`, `tutorial-b60.html` nelle due lingue (autore → emanuelepaiano.it / emanuelepaiano.com). Vanno tenute allineate; il selettore di lingua in header porta alla stessa pagina nell'altra lingua.
- `assets/site.js`: header, footer, pulsanti «copia», tab e indice laterale condivisi; i testi dell'interfaccia sono in un dizionario IT/EN scelto da `data-lang` sul `<body>`.
- `assets/site.css`: stili dei blocchi di codice e della prosa.
- `assets/logo.svg`: **logo provvisorio**; sostituiscilo con quello definitivo (stesso nome file).

I numeri di memoria in `examples.html` vengono da `rustico inspect --vram-budget … --ctx …`;
le velocità da `docs/bench/`. Quando si misura su 12 GB, aggiornare la scheda «12 GB» con il benchmark datato.
