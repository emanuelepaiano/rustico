# ADR-007 — Tool calling: la sintassi nativa del modello diventa `tool_calls` OpenAI

*Italiano · [English](ADR-007-tool-calls.md)*

- Stato: **accettata** (2026-12-18), realizza APP.md §8.1 (tools/function-calling via template)
- Riferimenti: MILESTONES M1 (chat template con tools), `crates/rustico-server/src/toolcalls.rs`

## Contesto

APP.md §8.1 prometteva `tools`/function-calling OpenAI-compatibile. Il template di chat renderizza
i tools nel prompt (fatto in M1) e il modello risponde con la sua sintassi nativa — per Qwen4, un
blocco <function=NAME>, gli argomenti, poi </function> — ma il server restauiva quella sintassi come
`content` semplice: i client OpenAI non vedevano `tool_calls` e un harness agent non poteva agire
sulle chiamate (lo smoke test dell'eval executive-assistant falliva proprio per questo).

## Decisioni

1. **Parsing al confine del server; modello e template non si toccano.** La sintassi nativa è quella
   su cui il modello è stato addestrato e che il template Qwen4 documenta. Forzare una modalità
   JSON-only dipenderebbe dalla cooperazione template/modello e perderebbe il testo di reasoning
   intorno alle chiamate. `toolcalls::Parser` converte la sintassi in forma OpenAI: le chiamate
   escono da `content`, la prosa intorno resta e `finish_reason` diventa `tool_calls`.
2. **Incrementale, come `reasoning::Splitter`.** `push` per ogni pezzo generato, `finish` a fine
   stream; un tag parziale a bordo di chunk è trattenuto (`reasoning::partial_suffix`, ora
   `pub(crate)`) e nessun byte viene perso: una chiamata non chiusa a fine stream esce come testo
   letterale. Lo streaming emette chunk `delta.tool_calls`; il non-streaming assembla
   `message.tool_calls`.
3. **Forma OpenAI.** Ogni voce di `tool_calls[]` porta un id sequenziale (`call_0`, `call_1`, … — la
   sintassi nativa non ne ha), `type: "function"` e `function.arguments` come stringa JSON (i blocchi parametrici nativi
   convertiti; vuoti diventano `{}`). Il parsing si attiva quando la richiesta
   porta `tools`, e solo per `Kind::Chat`; `/v1/completions` non fa mai parsing.
4. **Limiti v1 (documentati).** `tool_choice` non è onorato — le chiamate si estraggono quando la
   richiesta porta `tools`; i blocchi <parameter=NOME>valore</parameter> diventano una stringa JSON (il JSON già scritto dal modello passa come è); il primo </function> chiude la
   chiamata (una annidata dentro gli argomenti resta nel testo).

## Conseguenze

- I client OpenAI e l'eval agent ricevono chiamate strutturate; il parser è ~290 righe con 8 test
  unitari e nessuna dipendenza nuova.
- La macchina a stati è sagomata sulla sintassi Qwen4; la sintassi nativa di un altro modello
  richiede un parser suo, anche se la logica di trattenuta è riutilizzabile così com'è.
- Argomenti malformed arrivano al client come li ha scritti il modello: gli harness devono tollerare
  JSON non valido (l'eval lo fa).
- `tool_choice: "required"` e i flussi a chiamata forzata sono responsabilità del chiamante —
  prompt/template devono indurre la chiamata; il server non ne forza mai una.
- Il playground della dashboard mostra le tool call come testo del content finché non arriva M16c
  («tool call come schede»).

## Aggiornamento 2026-12-23

`tool_choice` è onorato, gli id sono unici in tutta la conversazione (erano `call_0…` a ogni risposta) e gli argomenti della cronologia che non sono un oggetto JSON non fanno più fallire la richiesta. I limiti v1 qui sopra che dicono il contrario sono superati; il comportamento attuale è in `docs/GUIDA.it.md`.
