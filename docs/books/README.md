# rustico books

*[Italiano](README.it.md) · English*

Two books about rustico, each in English and Italian (PDF, generated from the sources in this folder):

| Book | For whom | English | Italiano |
|---|---|---|---|
| **Architecture guide for beginners** | anyone who wants to read the code and understand how an LLM engine works, no ML background needed | [PDF](rustico-book-beginner.en.pdf) | [PDF](rustico-book-beginner.it.pdf) |
| **From software to AI engineering** | developers (mid/senior) moving into AI engineering: costs, memory, serving, verification, a 12-week study plan | [PDF](rustico-book-pro.en.pdf) | [PDF](rustico-book-pro.it.pdf) |

## Rebuilding the PDFs

The books are HTML (Python modules with inline SVG figures) printed to PDF by a headless Chromium-based browser
(`google-chrome`, `chromium`, Chrome, Brave or Edge; or set `CHROME=/path/to/browser`).

```bash
cd docs/libro
python3 build.py                 # all four PDFs
python3 build.py pro/en          # a single book/language (beginner|pro / it|en)
```

Layout: `<book>/<lang>/part*.py` (chapters), `<book>/<lang>/meta.py` (title, table of contents),
`style.css` and `svg.py` shared. When you change a chapter, keep the other language aligned.
