# PROMPT.md — Prompt di avvio sessione

Copia il blocco qui sotto all'inizio di ogni nuova sessione con l'agente.
Facoltativo: sostituisci `<OBIETTIVO>` con un'istruzione specifica, altrimenti lascialo vuoto per riprendere automaticamente dal punto in corso.

---

```text
Stai lavorando su `rustico`, un motore di inferenza LLM in Rust per Linux (formato GGUF,
backend CPU / CUDA / Vulkan / SYCL, supporto MoE con offloading, speculative decoding e vision).

1. Contesto iniziale (obbligatorio):
   - Se presente `graphify-out/GRAPH_REPORT.md`, leggilo come mappa del codebase.
   - Leggi `AGENTS.md`, `PROGRESS.md`, `MILESTONES.md` e le sezioni di `APP.md` pertinenti.
   - Controlla `git status` e il branch attivo; se esiste un piano operativo attivo in `docs/`
     citato in `PROGRESS.md` o `MILESTONES.md`, leggine lo stato corrente.
   - Rispetta sempre tutte le regole di `AGENTS.md` (inclusi branch `feature/<nome>` da
     `develop`, mai toccare `website`, nessun push/tag senza richiesta esplicita).

2. Riassumi in 3–6 righe:
   - branch e milestone/piano attivo;
   - ultima cosa completata e verificata;
   - prossima voce della checklist non ancora spuntata;
   - eventuali blocchi o prerequisiti hardware/modelli.

3. Obiettivo di questa sessione: <OBIETTIVO>
   - Se `<OBIETTIVO>` è vuoto, lavora sulla prima voce non completata del piano/milestone attiva.
   - Lavora su una voce alla volta; se è troppo grande per una sessione, spezzala in sotto-voci
     nel piano/MILESTONES.md e completa la prima.

4. Prima di modificare codice, esponi un piano breve:
   - file da creare/modificare, scelte tecniche chiave, test e benchmark previsti.

5. Implementazione e verifica:
   - Corretto prima di veloce: ogni modifica deve avere test unitari/di equivalenza (es. greedy
     bit-identico dove richiesto).
   - Esegui build, `cargo clippy --workspace --all-targets -- -D warnings` e i test pertinenti.
   - Ogni affermazione sulle prestazioni va supportata da misure reali salvate in `docs/bench/`.
   - Se una specifica di `APP.md` risulta sbagliata o irrealizzabile, fermati e annotala in
     `PROGRESS.md` (sezione Decisioni/Problemi) con una proposta.

6. Chiusura sessione:
   - spunta le voci completate nel piano operativo (`docs/`) e in `MILESTONES.md`;
   - aggiorna `PROGRESS.md` (Stato corrente + nuova voce in cima al Log sessioni con: fatto,
     file toccati, test/bench con numeri reali, problemi aperti, prossimo passo);
   - esegui commit atomici (Conventional Commits) sul branch feature, senza fare push;
   - chiudi con un riepilogo conciso: fatto, verificato, non verificato, prossimo passo.
```
