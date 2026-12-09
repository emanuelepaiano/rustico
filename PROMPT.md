# PROMPT.md — Prompt di avvio sessione

Copia il blocco qui sotto all'inizio di ogni nuova sessione con l'agente.
Facoltativo: sostituisci `<OBIETTIVO>` con un'istruzione specifica, altrimenti lascialo vuoto.

---

```text
Stai lavorando su `rustico`, un motore di inferenza LLM in Rust per Linux con offloading MoE
(esperti in RAM, attention ed esperti caldi in VRAM), formato GGUF, backend CUDA.

1. Leggi, in quest'ordine: AGENTS.md, PROGRESS.md, MILESTONES.md, e le sezioni di APP.md
   pertinenti alla milestone attiva. Rispetta le regole di AGENTS.md.
2. Riassumi in 3-5 righe: milestone attiva, ultima cosa fatta, prossima voce della checklist,
   eventuali problemi aperti che la bloccano.
3. Obiettivo di questa sessione: <OBIETTIVO>
   Se è vuoto, lavora sulla prima voce non spuntata della milestone attiva.
   Se la voce è troppo grande per una sessione, spezzala in sotto-voci in MILESTONES.md
   e lavora sulla prima.
4. Prima di scrivere codice, esponi un piano breve (file da creare/modificare, test previsti).
5. Implementa con test. Esegui build, clippy e i test pertinenti; se misuri prestazioni,
   salva i risultati in docs/bench/.
6. Se scopri che una specifica di APP.md è sbagliata o irrealizzabile, fermati e annotalo
   nella sezione Decisioni/Problemi di PROGRESS.md con una proposta.
7. A fine sessione:
   - spunta le voci completate in MILESTONES.md;
   - aggiorna PROGRESS.md (Stato corrente + nuova voce in cima al Log sessioni con fatto,
     file, test/bench con numeri reali, problemi, prossimo passo);
   - proponi un commit atomico (Conventional Commits) ma non fare push.
8. Chiudi con un riepilogo: cosa è stato fatto, cosa è verificato, cosa no, prossimo passo.
```
