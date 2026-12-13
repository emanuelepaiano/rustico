# Libri di rustico

*Italiano · [English](README.md)*

Due libri su rustico, ciascuno in italiano e in inglese (PDF generati dai sorgenti in questa cartella):

| Libro | Per chi | Italiano | English |
|---|---|---|---|
| **Guida all'architettura per principianti** | chi vuole leggere il codice e capire come funziona un motore LLM, senza basi di ML | [PDF](rustico-book-beginner.it.pdf) | [PDF](rustico-book-beginner.en.pdf) |
| **Dal software all'AI engineering** | sviluppatori (middle/senior) che passano all'AI engineering: costi, memoria, serving, verifica, piano di studio di 12 settimane | [PDF](rustico-book-pro.it.pdf) | [PDF](rustico-book-pro.en.pdf) |

## Rigenerare i PDF

I libri sono HTML (moduli Python con figure SVG in linea) stampati in PDF da un browser Chromium-based in modalità headless
(`google-chrome`, `chromium`, Chrome, Brave o Edge; oppure `CHROME=/percorso/del/browser`).

```bash
cd docs/libro
python3 build.py                 # tutti e quattro i PDF
python3 build.py pro/it          # un solo libro/lingua (beginner|pro / it|en)
```

Struttura: `<libro>/<lingua>/part*.py` (capitoli), `<libro>/<lingua>/meta.py` (titolo, indice),
`style.css` e `svg.py` condivisi. Quando modifichi un capitolo, tieni allineata l'altra lingua.
