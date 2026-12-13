from svg import *

def figs():
    F = {}
    # 1. AI engineering stack
    b = ''
    L = [('Applicazione','RAG · agenti · tool calling · UX · valutazione (evals)','b4'),
         ('Orchestrazione e serving','API · routing · code · batching · cache dei prefissi · osservabilità','b3'),
         ('Motore di inferenza','scheduler · sampler · KV cache · kernel · gestione della memoria','b2'),
         ('Modello','pesi quantizzati · tokenizer · architettura (attenzione, MoE…)','b1'),
         ('Hardware','CPU · GPU · RAM · PCIe · disco','b0')]
    for i, (t, s, c) in enumerate(L):
        b += box(20, 10 + i * 58, 640, 48, t, c, 13, s)
    b += text(690, 34, 'ingegneria di prodotto', 11, 'end', 'sub') + text(690, 150, 'questo libro (rustico)', 11, 'end', 'sub', bold=True) + text(690, 268, 'fisica', 11, 'end', 'sub')
    F['stack'] = cap(svg(700, 300, b), 'Figura 1 — Lo stack di un sistema AI: rustico vive nei due livelli centrali, dove le prestazioni si decidono.')
    # 2. autoregressive loop
    b = box(10, 40, 110, 56, 'tokens[0..n]', 'b1', 12, 'prompt')
    b += box(170, 40, 130, 56, 'forward()', 'b2', 13, 'N layer · pesi fissi')
    b += box(350, 40, 110, 56, 'logits[V]', 'b3', 13, 'V = 248 320')
    b += box(510, 40, 110, 56, 'sample()', 'b4', 13, 'greedy / top-p')
    b += arrow(120, 68, 170, 68) + arrow(300, 68, 350, 68) + arrow(460, 68, 510, 68)
    b += arrow(565, 96, 565, 135, dash=True) + arrow(565, 135, 65, 135, dash=True) + arrow(65, 135, 65, 96, dash=True)
    b += text(315, 152, 'tokens.append(next)  — stato esterno: KV cache (evita di rifare il passato)', 11, 'middle', 'sub')
    F['loop'] = cap(svg(640, 168, b), 'Figura 2 — Un LLM è una funzione pura chiamata in un ciclo; lo stato vive fuori, nella KV cache.')
    # 3. the three levers
    b = text(330, 20, 'tok/s ≤ banda / byte per token', 13, 'middle', bold=True)
    b += box(10, 40, 200, 70, '1 · Meno byte', 'b2', 13, 'quantizzazione · MoE · sparsa')
    b += box(230, 40, 200, 70, '2 · Memorie più veloci', 'b1', 13, 'cache in VRAM · KV a livelli')
    b += box(450, 40, 200, 70, '3 · Più lavoro per byte', 'b3', 13, 'batching · speculative')
    b += text(330, 135, 'ogni ottimizzazione del progetto cade in una di queste tre famiglie', 11, 'middle', 'sub')
    F['levers'] = cap(svg(660, 150, b), 'Figura 3 — Le tre leve contro il collo di bottiglia della banda.')
    return F

HTML = '''
<section class="chapter" id="c1"><h1><span>1</span>Dal backend all'AI engineering</h1>
<p class="lead">Questo libro è per chi sviluppa software da qualche anno (backend, piattaforma, dati, sistemi) e vuole capire come funzionano davvero i modelli linguistici in produzione, senza passare dal dottorato in machine learning. Il metodo è lo stesso di un buon design review: partire da un sistema reale, piccolo abbastanza da essere letto per intero, e usarlo per ragionare su costi, colli di bottiglia e compromessi.</p>
<h2>1.1 Il sistema di studio: rustico</h2>
<p><b>rustico</b> è un motore di inferenza in Rust: carica un modello già addestrato (Qwen4-35B-A3B, 35 miliardi di parametri, MoE) e genera testo su un portatile con una GPU da 6 GB. Espone un'API compatibile OpenAI. Non addestra niente. È un buon oggetto di studio perché il vincolo (la memoria) è estremo e rende visibile ogni scelta: dove vive un byte, quanto costa leggerlo, chi lo calcola.</p>
<div class="box note"><b>Cosa serve sapere.</b> Programmazione, HTTP/API, concorrenza, cache, profiling. Non serve matematica avanzata: le formule che contano sono poche e le scriviamo per esteso. Rust aiuta ma non è obbligatorio: gli snippet del libro sono in Python o pseudo-codice, i riferimenti al codice sono indicativi.</div>
<h2>1.2 Dove si colloca l'inferenza nello stack</h2>
@@stack@@
<p>Un <b>AI engineer</b> lavora tipicamente ai livelli alti: integra un modello (spesso tramite API), costruisce RAG, agenti, valutazioni. Ma i problemi che morde il prodotto in produzione (latenza, costo per token, contesto lungo, throughput sotto carico, privacy dei dati) si decidono nei livelli bassi. Capire il motore ti permette di scegliere il modello giusto, dimensionare l'hardware, leggere un benchmark senza farti ingannare e discutere alla pari con chi gestisce l'infrastruttura.</p>
<table class="t cmp"><tr><th>Ruolo</th><th>Dove passa il tempo</th><th>Cosa porta dal software tradizionale</th></tr>
<tr><td>AI / LLM application engineer</td><td>prompt, RAG, tool, valutazioni, integrazione</td><td>API design, testing, osservabilità, UX</td></tr>
<tr><td>Inference / serving engineer</td><td>batching, cache, kernel, latenza e costo</td><td>sistemi, concorrenza, performance, profiling</td></tr>
<tr><td>ML engineer / researcher</td><td>addestramento, dati, architetture</td><td>matematica, statistica (la parte che questo libro non copre)</td></tr></table>
<h2>1.3 Come è organizzato il libro</h2>
<ul>
<li><b>Capitoli 2–4</b>: il modello come lo vede un ingegnere (funzione, costi, quantizzazione). I numeri che governano tutto il resto.</li>
<li><b>Capitoli 5–7</b>: i sistemi: memoria e cache (MoE), serving (scheduler, batching, prefix cache), speculative decoding.</li>
<li><b>Capitoli 8–9</b>: verifica e integrazione: come si prova che un motore è giusto, come lo si usa come servizio.</li>
<li><b>Capitoli 10–11</b>: il metodo di lavoro e un percorso concreto di transizione, con esercizi.</li>
<li><b>Capitolo 12</b>: glossario e formule da tenere a portata di mano.</li>
</ul>
<p>Nei riquadri: <span class="tag teoria">Concetto</span> idea generale, <span class="tag analogia">Analogia</span> parallelo con il software che già conosci, <span class="tag codice">Nel codice</span> dove guardare in rustico, <span class="tag num">Misura</span> numero preso dai benchmark in <code>docs/bench/</code>.</p>
<div class="box note"><b>Onestà dei numeri.</b> Tutte le misure vengono da una macchina di riferimento (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB di RAM, ~19 GB/s di banda RAM misurata) e, per Vulkan, da una Intel Arc Pro B60. Sono numeri di un portatile, soggetto a throttling termico: valgono come ordini di grandezza e come esempi di metodo, non come classifica.</div>
</section>

<section class="chapter" id="c2"><h1><span>2</span>Un LLM visto da un ingegnere</h1>
<h2>2.1 Una funzione pura in un ciclo</h2>
<p>Dimentica la metafora del "cervello". Per chi scrive software un modello linguistico è una <b>funzione pura e deterministica</b>: dati i token di input e i pesi (costanti), restituisce un punteggio per ogni token del vocabolario. Tutto il resto è un ciclo attorno a questa funzione.</p>
@@loop@@
<pre><code>def generate(prompt_tokens, max_new, sampler):
    tokens = list(prompt_tokens)
    kv = KVCache()                                  # stato: cresce di una riga per token
    logits = model.forward(tokens, kv)              # PREFILL: tutto il prompt in un colpo
    for _ in range(max_new):
        nxt = sampler(logits)                       # scelta del prossimo token
        if nxt == EOS: break
        tokens.append(nxt)
        logits = model.forward([nxt], kv)           # DECODE: un token alla volta
    return tokens</code></pre>
<div class="box analogia"><span class="tag analogia">Analogia</span> <code>forward</code> è una <i>pure function</i> con una cache esplicita: la KV cache è memoizzazione dei risultati intermedi dei token passati. Senza, ogni nuovo token ricalcolerebbe l'intero contesto (costo quadratico); con, si fa lavoro proporzionale al solo token nuovo.</div>
<h2>2.2 Token, vocabolario, contesto</h2>
<p>Il testo diventa una sequenza di <b>token</b> (pezzi di parola, byte-level BPE) numerati da un vocabolario fisso (qui 248 320 voci). Ogni token ha un <b>embedding</b>, un vettore di centinaia o migliaia di numeri (2048 qui). Il <b>contesto</b> è il numero massimo di token che il modello vede in una volta; ogni token oltre costa memoria (KV cache) e, nei modelli classici, tempo che cresce con la lunghezza.</p>
<div class="box note"><b>Conseguenza pratica.</b> Il costo di un'API LLM è in token, non in caratteri o richieste. Un prompt di sistema da 2 000 token ripetuto in ogni richiesta è un costo (e una latenza) enorme, a meno che il motore non riusi il prefisso (cap. 6).</div>
<h2>2.3 Dentro <code>forward</code>: una pila di blocchi</h2>
<p>La funzione è una pila di <b>layer</b> (40 in questo modello). Ogni layer ha due sotto-blocchi, entrambi dominati da moltiplicazioni di matrici:</p>
<ul><li><b>Attenzione</b>: ogni token pesa i token precedenti. In formula, con <code>Q, K, V</code> proiezioni lineari dell'input: <code>out = softmax(Q·Kᵀ / √d) · V</code>. Per generare il token <i>t</i> servono <code>K</code> e <code>V</code> di tutti i token <i>&lt; t</i>: sono ciò che la KV cache conserva.</li>
<li><b>FFN</b> (feed-forward): elabora ogni token da solo, con due o tre grandi matrici e una non linearità. In un modello <b>MoE</b> questa parte è sostituita da molti "esperti" di cui se ne attivano pochi (cap. 5).</li></ul>
<p>Alla fine una proiezione finale (<code>lm_head</code>) produce i <b>logit</b>, un punteggio non normalizzato per ognuno dei V token. Il <b>sampler</b> li trasforma in una scelta.</p>
<h2>2.4 Il sampler: la sola parte "casuale"</h2>
<pre><code>import numpy as np

def sample(logits, temperature=0.8, top_k=40, top_p=0.95, rng=np.random.default_rng()):
    if temperature == 0:                      # greedy: deterministico
        return int(np.argmax(logits))
    z = logits / temperature                  # T&lt;1 accentua, T&gt;1 appiattisce
    idx = np.argsort(z)[::-1][:top_k]         # top-k: tieni i k migliori
    p = np.exp(z[idx] - z[idx].max()); p /= p.sum()
    keep = np.cumsum(p) - p &lt; top_p           # top-p: nucleo che copre il p% di probabilità
    p = p[keep] / p[keep].sum()
    return int(rng.choice(idx[keep], p=p))</code></pre>
<div class="box teoria"><span class="tag teoria">Concetto</span> <b>Determinismo.</b> A temperatura 0 l'uscita è una funzione dell'input, <i>in teoria</i>. In pratica due esecuzioni possono divergere: la somma di numeri in virgola mobile non è associativa, quindi cambiare l'ordine delle somme (un altro batch, un'altra GPU, un esperto calcolato su CPU invece che su GPU) cambia gli ultimi bit dei logit, e in un quasi-pareggio cambia il token scelto. Lo vedremo misurato nel cap. 8.</div>
<div class="box codice"><span class="tag codice">Nel codice</span> il sampler è in <code>crates/rustico-engine/src/sampler.rs</code> (stesso ordine di operazioni di llama.cpp, verificato identico); il ciclo di generazione per più richieste è nello scheduler, <code>scheduler.rs</code>.</div>
</section>

<section class="chapter" id="c3"><h1><span>3</span>I costi: prefill, decode e la regola della banda</h1>
<h2>3.1 Due fasi con colli di bottiglia opposti</h2>
<p>Qualunque cosa tu debba ottimizzare in un servizio LLM, parti da questa distinzione.</p>
<table class="t"><tr><th></th><th>Prefill (lettura del prompt)</th><th>Decode (generazione)</th></tr>
<tr><td>Token per passata</td><td>centinaia o migliaia insieme</td><td>uno (per sequenza)</td></tr>
<tr><td>Riuso dei pesi</td><td>ogni peso letto una volta, usato N volte</td><td>ogni peso letto per un solo token</td></tr>
<tr><td>Limite</td><td><b>calcolo</b> (FLOPS)</td><td><b>banda di memoria</b> (byte/s)</td></tr>
<tr><td>Metrica utente</td><td>TTFT (time to first token)</td><td>TPOT / tok/s (velocità di scrittura)</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concetto</span> <b>Intensità aritmetica.</b> È il rapporto operazioni/byte letti. Una matrice di pesi usata per 1 token fa ~2 operazioni per peso (una moltiplicazione e una somma) a fronte di 1 peso letto: pochissimo, quindi limitata dalla memoria. Usata per 512 token, la stessa lettura frutta 512× più operazioni: ora la GPU è satura di calcolo. È il <i>roofline model</i>: la prestazione è il minimo tra il tetto di calcolo e il tetto di banda.</div>
<h2>3.2 La regola d'oro del decode</h2>
<pre><code>tok/s  ≤  banda_di_memoria / byte_letti_per_token</code></pre>
<p>Esempio con i numeri di questo progetto. Un token MoE legge, nei suoi 40 layer, circa 378 MB di pesi di esperti (misurato sul quant di riferimento). La RAM del portatile legge a ~19 GB/s:</p>
<pre><code>19 GB/s / 0.378 GB  ≈  50 tok/s   (tetto teorico con tutti gli esperti letti dalla RAM)</code></pre>
<div class="box num"><span class="tag num">Misura</span> Il kernel CPU reale arriva a 9–10 GB/s, cioè ~50% della banda: è limitato dal <i>calcolo</i> (decodificare i formati IQ costa ~25 cicli ogni 32 pesi). Da qui i 27–30 tok/s misurati per il decode "tutto su CPU", gli stessi di llama.cpp. Il tetto di banda dice quanto <i>potresti</i> fare; la misura dice dove sei davvero (<code>docs/bench/2026-12-10-cpu-experts.it.md</code>).</div>
<h2>3.3 Come si attacca il problema: tre leve</h2>
@@levers@@
<ol><li><b>Leggere meno byte</b>: quantizzare i pesi (cap. 4); non attivare ciò che non serve (MoE, attenzione sparsa).</li>
<li><b>Leggerli da memorie più veloci</b>: tenere in VRAM (314 GB/s) ciò che si usa più spesso, invece che in RAM (19 GB/s). È un problema di cache (cap. 5).</li>
<li><b>Fare più lavoro per byte letto</b>: raggruppare più token o richieste nello stesso passaggio (batching, cap. 6) e verificare più token insieme (speculative decoding, cap. 7).</li></ol>
<h2>3.4 La KV cache: la memoria che cresce</h2>
<p>La KV cache ha un costo per token che si calcola con una formula da sapere a memoria:</p>
<pre><code>byte_per_token = 2 (K e V) × n_layer_attenzione × n_kv_head × head_dim × byte_per_elemento</code></pre>
<table class="t"><tr><th>Modello</th><th>Calcolo</th><th>Per token</th><th>A 128k token</th></tr>
<tr><td>Un denso "classico" (80 layer, 8 KV head, dim 128, f16)</td><td>2 × 80 × 8 × 128 × 2 B</td><td>≈ 320 KB</td><td>≈ 40 GB</td></tr>
<tr><td>Qwen4-35B-A3B (10 layer di attenzione, 2 KV head, dim 256, f16)</td><td>2 × 10 × 2 × 256 × 2 B</td><td>≈ 20 KB (10 KB in q8_0)</td><td>≈ 2.6 GB (1.3 GB in q8_0)</td></tr></table>
<p>La differenza non è un trucco di implementazione: è architettura. Qwen4 ha solo 10 layer su 40 con attenzione "vera" (gli altri 30 sono layer a stato fisso, Gated DeltaNet), pochissimi head KV e un indexer che seleziona al massimo 2048 token su cui fare attenzione. Per questo il decode a 64k costa quasi come a 4k.</p>
<div class="box num"><span class="tag num">Misura</span> Decode a diverse profondità di contesto (GPU raffreddata): 34.3 tok/s a 4k, 38.0 a 16k, 37.8 a 32k, 37.5 a 64k; test "ago nel pagliaio" 9/9 fino a 64k (<code>docs/bench/2026-12-10-long-context.it.md</code>). Con la KV in RAM pinned si arriva a 256k a ~31 tok/s (<code>2026-12-10-kv-ram.it.md</code>).</div>
<div class="box analogia"><span class="tag analogia">Analogia</span> Dimensionare la KV cache è come dimensionare le connessioni aperte di un server: costo per connessione (token) × numero massimo concorrente (contesto × sequenze). Si decide in anticipo, e il piano di memoria del motore (<code>rustico inspect --ctx N</code>) è proprio un capacity planning.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
