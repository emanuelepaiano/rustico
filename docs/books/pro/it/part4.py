from svg import *

def figs():
    F = {}
    rows = [('MoE ibrido, matvec f32', 18.8, 'b0'), ('+ mmvq (attivazioni q8_1, dp4a)', 27.5, 'b1'), ('+ esperti raggruppati, upload unico', 30.4, 'b3'), ('+ niente eventi cudarc per ogni uso', 34.2, 'b2')]
    b = ''
    for i, (n, v, c) in enumerate(rows):
        y = 10 + i * 34
        w = v * 11
        b += text(250, y + 17, n, 12, 'end') + f'<rect x="260" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>' + text(268 + w, y + 17, f'{v} tok/s', 11, 'start', 'sub')
    F['ladder'] = cap(svg(720, 150, b), 'Figura 11 — Decode sul modello intero: ogni gradino è una misura, una causa trovata, una correzione (stessa macchina, ctx 4096).')
    b = box(10, 30, 110, 56, 'Ipotesi', 'b1', 13, 'cosa pensi che pesi')
    b += box(150, 30, 110, 56, 'Misura', 'b3', 13, 'profilo, contatori')
    b += box(290, 30, 110, 56, 'Cambio', 'b2', 13, 'una cosa alla volta')
    b += box(430, 30, 110, 56, 'Verifica', 'b4', 13, 'correttezza + A/B')
    b += box(570, 30, 110, 56, 'Registra', 'b5', 13, 'anche se negativo')
    for x1, x2 in [(120, 150), (260, 290), (400, 430), (540, 570)]:
        b += arrow(x1, 58, x2, 58)
    b += arrow(625, 86, 625, 112, dash=True) + arrow(625, 112, 65, 112, dash=True) + arrow(65, 112, 65, 86, dash=True)
    F['cycle'] = cap(svg(700, 128, b), 'Figura 12 — Il ciclo di lavoro: la misura viene prima, e un risultato negativo si scrive.')
    return F

HTML = '''
<section class="chapter" id="c10"><h1><span>10</span>Il metodo di lavoro</h1>
<p class="lead">La parte più riutilizzabile di rustico non è un kernel: è la disciplina con cui si lavora. Se già fai software di qualità, molte regole ti suonano familiari; la differenza è che qui i colli di bottiglia sono fisici (byte, cicli, watt, gradi), quindi sbagliare un'ipotesi costa molto di più.</p>
<h2>10.1 Le regole</h2>
@@cycle@@
<ul><li><b>Corretto prima di veloce.</b> Nessuna ottimizzazione senza un test di correttezza che la copra (cap. 8).</li>
<li><b>Misura, non indovinare.</b> Ogni affermazione di prestazioni ha un benchmark salvato e datato (<code>docs/bench/</code>), con configurazione e hardware.</li>
<li><b>Una voce di checklist alla volta</b>; se è troppo grande, la si spezza.</li>
<li><b>Niente iperparametri nel codice</b>: tutto dai metadati del modello.</li>
<li><b>Isolamento del codice specifico dell'hardware</b>: nessun tipo CUDA/Vulkan fuori dal suo crate; il resto parla con un trait.</li>
<li><b>Non cancellare test per farli passare.</b> Se un test è sbagliato, lo si spiega.</li>
<li><b>Se una specifica è sbagliata, ci si ferma e si annota</b> invece di deviare in silenzio.</li>
<li><b>Ogni <code>unsafe</code> ha un commento <code>// SAFETY:</code></b> con l'invariante.</li>
<li><b>Decisioni registrate</b> come ADR (<code>docs/adr/</code>) e come voci D-0xx in <code>PROGRESS.md</code>.</li></ul>
<h2>10.2 Un protocollo per misurare su hardware reale</h2>
<p>Su un portatile il throttling termico può dimezzare le prestazioni. Il protocollo del progetto:</p>
<ol><li>Profilo energetico <i>Performance</i>, ventole al massimo, alimentazione da rete.</li>
<li>Raffreddamento di 180 s prima di ogni misura; temperatura registrata.</li>
<li>Configurazioni <b>alternate</b> (A B A B) invece di una dopo l'altra.</li>
<li>Ripetizioni e margine di rumore dichiarato.</li>
<li>Una sola variabile per volta.</li></ol>
<div class="box num"><span class="tag num">Misura</span> Stessa configurazione di llama.cpp: 30.5 tok/s con CPU fredda, 22.9 subito dopo altri run, 13.6 dopo ~30 minuti di benchmark consecutivi (85 °C). Una "prima passata" senza protocollo aveva trovato un calo del 52% con il contesto; col protocollo il calo vero è il 12% (<code>docs/bench/baseline-llamacpp.it.md</code>). Il bug era nel metodo, non nel software.</div>
<h2>10.3 Quattro storie di debugging</h2>
<table class="t"><tr><th>Sintomo</th><th>Causa</th><th>Cosa insegna</th></tr>
<tr><td>2 prompt in parallelo: 7.4 tok/s e 0% di hit della cache</td><td>La calibrazione misurava il disco a page cache fredda, il costo CPU risultava enorme e la soglia GPU scendeva a 1 token: ogni decode caricava esperti via PCIe senza cache</td><td>Calibrare senza riscaldare misura il rumore. Fix: ripetizione di riscaldamento con gli stessi esperti e soglia minima di 2</td></tr>
<tr><td>Numeri Vulkan 0.8–2.6 tok/s "non tornano" coi microbenchmark</td><td>Indice del dispositivo sbagliato: si stava misurando la GPU integrata, non la B60</td><td>Quando i numeri sono incoerenti controlla <i>cosa stai misurando</i> prima del codice</td></tr>
<tr><td>Decode GPU lento con kernel veloci</td><td>~9 000 chiamate al driver per token (un wait/record di evento per ogni argomento di kernel): ~8 ms di CPU</td><td>Il collo era l'overhead dell'orchestrazione, non i kernel. Fix: disattivare il tracciamento e ordinare a mano: +12% (30.4 → 34.2 tok/s)</td></tr>
<tr><td>Output greedy diverso tra due esecuzioni</td><td>Esperti sulla GPU o sulla CPU a seconda della cache dinamica: arrotondamenti diversi</td><td>Il determinismo bit a bit non è gratis; va definito cosa si garantisce e testato</td></tr></table>
@@ladder@@
<h2>10.4 I risultati negativi sono risultati</h2>
<p>Il progetto conserva con cura ciò che <i>non</i> ha funzionato: speculative decoding senza speedup (cap. 7), CUDA graphs rinviati (la parte non sovrapposta dell'overhead di lancio è ~4.8 ms/token, ma servirebbe riscrivere la gestione dei buffer), GEMM raggruppato per esperto su Vulkan (corretto, ma 177–182 contro 188 tok/s), prefetch software della riga successiva (nessun guadagno distinguibile dal rumore). Ognuno è in un file datato con i numeri. Il vantaggio per chi arriva dopo è enorme: non ripete l'esperimento.</p>
<div class="box analogia"><span class="tag analogia">Analogia</span> Sono i postmortem senza colpa applicati agli esperimenti: il valore è nella conoscenza che resta, non nell'esito.</div>
</section>

<section class="chapter" id="c11"><h1><span>11</span>Un percorso di transizione concreto</h1>
<h2>11.1 Dalle competenze che hai a quelle che servono</h2>
<table class="t cmp"><tr><th>Se conosci…</th><th>…nell'inferenza LLM incontri</th></tr>
<tr><td>Cache e memoizzazione</td><td>KV cache, cache dei prefissi, cache degli esperti (politiche di eviction)</td></tr>
<tr><td>Capacity planning</td><td>piano di memoria: pesi + KV (token × sequenze) + buffer</td></tr>
<tr><td>Event loop e scheduler</td><td>continuous batching, chunked prefill, priorità</td></tr>
<tr><td>Backpressure e rate limiting</td><td>limite della coda, risposta 429, cancellazione</td></tr>
<tr><td>Test con oracolo, property testing</td><td>golden test, tolleranze dichiarate, KL e top-1</td></tr>
<tr><td>Profiling (flamegraph, tracing)</td><td>timeline GPU (nsys, timestamp per dispatch), contatori di sync</td></tr>
<tr><td>Compressione con perdita</td><td>quantizzazione e metriche di fedeltà</td></tr>
<tr><td>Database e working set</td><td>MoE: dataset enorme, accessi concentrati su pochi esperti</td></tr>
<tr><td>API gateway, fallback</td><td>router tra motori, circuit breaker</td></tr>
<tr><td>Concorrenza e memoria condivisa</td><td>stream GPU, copie asincrone, memoria pinned, hazard tra stream</td></tr></table>
<h2>11.2 Cosa non è coperto (e dove andare)</h2>
<ul><li><b>Addestramento e fine-tuning</b>: dati, ottimizzatori, LoRA. Richiede più matematica e un altro stack.</li>
<li><b>Applicazioni sopra il motore</b>: RAG, agenti, tool calling, sicurezza dei prompt. Il motore è il livello sotto: qui hai visto cosa costa e come si riusa la cache.</li>
<li><b>Serving su scala</b>: parallelismo tra GPU, batching su cluster, autoscaling. rustico è un singolo nodo con hardware piccolo.</li></ul>
<h2>11.3 Un piano di 12 settimane (indicativo)</h2>
<table class="t"><tr><th>Settimane</th><th>Obiettivo</th><th>Cosa fare</th></tr>
<tr><td>1–2</td><td>Eseguire e misurare</td><td>Installa, lancia <code>rustico inspect</code> e <code>rustico bench</code>; ritrova nel piano di memoria i numeri del cap. 3; calcola a mano il tetto di banda e confrontalo con la misura</td></tr>
<tr><td>3–4</td><td>Capire il ciclo</td><td>Leggi <code>sampler.rs</code> e <code>scheduler.rs</code>; riscrivi il sampler in Python (cap. 2) e confronta con la risposta del server a temperatura 0</td></tr>
<tr><td>5–6</td><td>Client e prestazioni lato utente</td><td>Scrivi un client che misura TTFT/TPOT; verifica l'effetto della cache dei prefissi cambiando l'ordine del prompt (cap. 9)</td></tr>
<tr><td>7–8</td><td>Valutazione</td><td>Costruisci un set di 50–100 casi sul tuo dominio; confronta due quant o due prompt con margine di rumore (cap. 8)</td></tr>
<tr><td>9–10</td><td>Leggere un kernel</td><td>Confronta <code>block_q8_0</code> in <code>rustico-quant</code> con il kernel CPU o uno shader di matvec; leggi il test di confronto</td></tr>
<tr><td>11–12</td><td>Contribuire o replicare</td><td>Riproduci un benchmark della cartella <code>docs/bench/</code> sul tuo hardware e scrivi il risultato con lo stesso formato (anche se diverso)</td></tr></table>
<div class="box note"><b>Esercizi rapidi.</b> (1) Con la formula del §3.4 calcola la KV per token di un modello che conosci. (2) Misura quanto dura il prefill di un prompt lungo con e senza prefisso in cache. (3) Per <code>tok/s ≤ banda / byte</code>: se una macchina ha 400 GB/s e il modello legge 4 GB per token, qual è il tetto? E con un quant a metà dei bit? (4) Nel §7.2 ricava il valore di <code>p</code> in cui il pareggio si sposta se il rollback costasse 10 ms invece di 32.</div>
<h2>11.4 Letture consigliate (da cercare per titolo)</h2>
<ul><li>Vaswani et al., <i>Attention Is All You Need</i> (2017): l'architettura di base.</li>
<li>Williams et al., <i>Roofline: An Insightful Visual Performance Model</i> (2009): il modello mentale del cap. 3.</li>
<li>Shazeer et al., <i>Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</i> (2017): il MoE.</li>
<li>Dao et al., <i>FlashAttention</i> (2022): attenzione e gerarchia di memoria.</li>
<li>Kwon et al., <i>Efficient Memory Management for LLM Serving with PagedAttention</i> (2023): KV cache e batching.</li>
<li>Leviathan et al., <i>Fast Inference from Transformers via Speculative Decoding</i> (2022): il cap. 7.</li>
<li>La documentazione e il codice di llama.cpp (formato GGUF, quantizzazioni K e IQ): il riferimento con cui rustico si confronta.</li></ul>
</section>

<section class="chapter" id="c12"><h1><span>12</span>Glossario e formule</h1>
<h2>12.1 Formule da tenere a portata di mano</h2>
<table class="t"><tr><th>Cosa</th><th>Formula</th></tr>
<tr><td>Tetto del decode</td><td><code>tok/s ≤ banda_memoria / byte_letti_per_token</code></td></tr>
<tr><td>Byte di KV per token</td><td><code>2 × n_layer_attn × n_kv_head × head_dim × byte_elemento</code></td></tr>
<tr><td>Dimensione del modello</td><td><code>n_parametri × bit_per_peso / 8</code></td></tr>
<tr><td>Attenzione</td><td><code>softmax(Q·Kᵀ / √d) · V</code></td></tr>
<tr><td>Token medi per passata speculativa</td><td><code>E = (1 − p^(k+1)) / (1 − p)</code></td></tr>
<tr><td>Hit rate in byte</td><td><code>byte_trovati_in_cache / byte_richiesti</code></td></tr></table>
<h2>12.2 Glossario</h2>
<table class="t gl">
<tr><td><b>Attenzione</b></td><td>meccanismo con cui un token pesa i token precedenti.</td></tr>
<tr><td><b>Backend</b></td><td>un motore di calcolo (CPU, CUDA, Vulkan) dietro un'interfaccia comune.</td></tr>
<tr><td><b>Batch / chunk</b></td><td>gruppo di token elaborati insieme in un forward.</td></tr>
<tr><td><b>Continuous batching</b></td><td>composizione dinamica del batch a ogni passo: sequenze che entrano e escono.</td></tr>
<tr><td><b>Decode</b></td><td>generazione di un token alla volta; limitata dalla banda.</td></tr>
<tr><td><b>Embedding</b></td><td>vettore che rappresenta un token.</td></tr>
<tr><td><b>Esperto (MoE)</b></td><td>una delle FFN alternative di un layer; ne lavorano pochi per token.</td></tr>
<tr><td><b>GGUF</b></td><td>formato di file del modello (pesi e metadati).</td></tr>
<tr><td><b>Golden test</b></td><td>test che confronta un'implementazione con un riferimento fidato.</td></tr>
<tr><td><b>KL divergence</b></td><td>distanza tra due distribuzioni di probabilità (qui, dei token).</td></tr>
<tr><td><b>KV cache</b></td><td>chiavi e valori dei token passati, conservati per l'attenzione.</td></tr>
<tr><td><b>Logit</b></td><td>punteggio non normalizzato di ogni token del vocabolario.</td></tr>
<tr><td><b>MTP</b></td><td>Multi-Token Prediction: layer che predice più token avanti; usabile come drafter.</td></tr>
<tr><td><b>Perplexity</b></td><td>misura di quanto un modello è "sorpreso" da un testo; più bassa è meglio.</td></tr>
<tr><td><b>Prefill</b></td><td>lettura del prompt, tutti i token insieme; limitata dal calcolo.</td></tr>
<tr><td><b>Prefix cache</b></td><td>riuso della KV di un prefisso già calcolato.</td></tr>
<tr><td><b>Quantizzazione</b></td><td>rappresentare i pesi con pochi bit più una scala.</td></tr>
<tr><td><b>Roofline</b></td><td>modello: prestazione = min(tetto di calcolo, banda × intensità aritmetica).</td></tr>
<tr><td><b>Sampler</b></td><td>trasforma i logit nella scelta del prossimo token (temperatura, top-k, top-p).</td></tr>
<tr><td><b>Speculative decoding</b></td><td>bozza di k token verificata in un solo forward.</td></tr>
<tr><td><b>TTFT / TPOT</b></td><td>tempo al primo token / tempo tra token.</td></tr>
<tr><td><b>VRAM</b></td><td>memoria della scheda grafica.</td></tr></table>
<p class="end">Il modo migliore per assimilare questo libro è lanciare i comandi, aprire i file indicati e rifare i conti con i tuoi numeri.</p>
</section>
'''

def html(F):
    return fill(HTML, F)
