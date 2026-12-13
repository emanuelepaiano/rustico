from svg import *

def figs():
    F = {}
    # speculative decoding flow
    b = box(10, 50, 120, 50, 'Drafter', 'b4', 13, 'propone k token')
    b += box(180, 50, 160, 50, 'Verifica', 'b2', 13, 'un forward di k+1 token')
    b += box(390, 50, 160, 50, 'Accetta il\nprefisso giusto', 'b3', 12)
    b += arrow(130, 75, 180, 75) + arrow(340, 75, 390, 75)
    b += box(390, 130, 160, 36, 'Rollback del resto', 'b0', 12) + arrow(470, 100, 470, 130)
    b += text(280, 24, 'tutti giusti: k+1 token al costo di (circa) un forward — se il forward costa poco più di un decode', 11, 'middle', 'sub')
    F['spec'] = cap(svg(580, 180, b), 'Figura 8 — Speculative decoding: bozza economica, verifica in un colpo solo.')
    # correctness pipeline
    b = box(10, 20, 150, 50, 'Riferimento', 'b1', 13, 'CPU f32, lento e ovvio')
    b += box(10, 100, 150, 50, 'llama.cpp', 'b3', 13, 'logit di riferimento')
    b += box(250, 60, 150, 60, 'Backend veloce', 'b2', 13, 'CPU SIMD / CUDA / Vulkan')
    b += box(480, 60, 190, 60, 'Confronto', 'b4', 13, 'errore max · top-1 · KL')
    b += arrow(160, 45, 250, 80) + arrow(160, 125, 250, 100, dash=True) + arrow(400, 90, 480, 90)
    F['golden'] = cap(svg(690, 170, b), 'Figura 9 — Golden test: ogni backend veloce si confronta con un riferimento lento e semplice.')
    # client
    b = box(10, 40, 120, 56, 'Client', 'b1', 13, 'SDK OpenAI')
    b += box(170, 40, 130, 56, 'rustico serve', 'b2', 13, '/v1/chat/completions')
    b += box(340, 40, 120, 56, 'Scheduler', 'b3', 13, 'slot · coda · cache')
    b += box(500, 40, 120, 56, 'Upstream', 'b0', 13, 'altri motori (router)')
    b += arrow(130, 68, 170, 68, both=True) + arrow(300, 68, 340, 68) + arrow(460, 68, 500, 68, dash=True)
    b += text(330, 122, '/metrics (Prometheus) · /health · /slots · dashboard su GET /', 11, 'middle', 'sub')
    F['api'] = cap(svg(640, 138, b), 'Figura 10 — Il motore come un servizio qualsiasi: API standard, code, metriche.')
    return F

HTML = '''
<section class="chapter" id="c7"><h1><span>7</span>Speculative decoding: quando conviene e quando no</h1>
<h2>7.1 L'idea</h2>
<p>Se il decode è limitato dalla banda, verificare <i>k</i> token in un unico forward costa poco più di generarne uno (i pesi si leggono una volta sola). Un <b>drafter</b> economico propone k token; il modello vero li verifica tutti insieme e tiene il prefisso corretto. In greedy il risultato è <b>identico</b> a quello senza speculazione: è un'ottimizzazione, non un'approssimazione.</p>
@@spec@@
<p>I drafter di rustico sono due: un <b>n-gram</b> (cerca nel testo già visto l'ultima sequenza e propone ciò che seguiva: ottimo su codice e testi ripetitivi) e <b>MTP</b> (un layer extra del modello, addestrato a prevedere più token avanti).</p>
<h2>7.2 Il conto che decide</h2>
<p>Con probabilità di accettazione <code>p</code> per token e <code>k</code> token proposti, i token utili per passata sono in media:</p>
<pre><code>E = (1 − p^(k+1)) / (1 − p)                 # token prodotti per passata di verifica
speedup = E · t_decode / (t_verifica(k+1) + t_bozza + costo_rollback)</code></pre>
<p>Funziona se <code>t_verifica(k+1) ≈ t_decode</code>. In un modello denso è vero (la banda è la stessa). In un MoE con esperti offloaded <b>no</b>: ogni token del batch sceglie esperti diversi, quindi verificare 2 token legge circa il doppio degli esperti.</p>
<div class="box num"><span class="tag num">Misura</span> Decode: 26 ms/token. Verifica di 2 token: 47.9 ms; di ~4 token: 149 ms; rollback 32–56 ms. Con k=1 serve un'accettazione p ≈ 0.98 solo per andare in pareggio (<code>51 + 32·(1−p) = 26·(1+p)</code>); misurata: 68–74%. Esito: nessuno speedup netto (codice −13%, prosa −33% forzando la speculazione; lista +10%). Un <b>modello di costo online</b> (misura decode, verifica, rollback, accettazione) la tiene spenta e non c'è regressione (<code>docs/bench/2026-12-11-speculative-ngram.it.md</code>).</div>
<div class="box note"><b>Perché è un buon caso di studio.</b> La tecnica è corretta e implementata bene (output greedy identico, test deterministici, MTP con accettazione al 71–74%). Il risultato negativo viene dall'<i>economia</i> del modello MoE su questo hardware. Lo si è scoperto perché si è misurato, e il progetto lo ha registrato come decisione (D-040) invece di nasconderlo. Prima di adottare un'ottimizzazione "nota" su un sistema diverso da quello in cui è nata, rifai il conto con i tuoi numeri.</div>
</section>

<section class="chapter" id="c8"><h1><span>8</span>Correttezza e valutazione</h1>
<h2>8.1 Il problema: "sembra giusto" non è un test</h2>
<p>Un errore numerico minuscolo in un layer si propaga su 40 layer e migliaia di token. Il testo può restare plausibile pur essendo sbagliato, e un bug che cambia leggermente le distribuzioni è invisibile in una demo. Serve una verifica quantitativa e ripetibile.</p>
<h2>8.2 Golden test contro un riferimento</h2>
@@golden@@
<p>Ogni blocco esiste per prima cosa come <b>riferimento CPU scalare in f32</b>: lento, leggibile, ovviamente giusto. Ogni backend veloce deve riprodurlo entro una <b>tolleranza scritta nel test</b> (non "a occhio"). A livello di modello intero si confrontano i <i>logit</i> (tutti i 248 320 punteggi, riga per riga) con quelli di llama.cpp:</p>
<table class="t"><tr><th>Matvec</th><th>top-1</th><th>KL media</th><th>KL max</th></tr>
<tr><td>rustico, attivazioni q8_1 (default)</td><td>94.5%</td><td>2.41e-2</td><td>1.54</td></tr>
<tr><td>rustico, f32</td><td>93.3%</td><td>2.37e-2</td><td>0.80</td></tr>
<tr><td>llama.cpp CUDA (riferimento)</td><td>94.7%</td><td>1.92e-2</td><td>0.72</td></tr></table>
<p>Il criterio di accettazione (D-017) è scritto prima della misura: top-1 non più di 2 punti sotto CUDA e almeno 90%, KL entro 2× quella di CUDA. Per Vulkan gli errori massimi relativi sui logit sono ≤ 2.6·10⁻⁶ su un modello troncato a 4 layer. Pattern da copiare: <b>fissa il criterio prima di guardare i risultati</b>.</p>
<pre><code># idea di un golden test (pseudo-Python)
ref = reference_logits(prompt)          # riferimento fidato (CPU f32 o altro motore)
got = fast_backend_logits(prompt)
assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) &lt; 1e-5          # tolleranza dichiarata
assert np.argmax(got, -1).tolist() == np.argmax(ref, -1).tolist()     # stesso top-1
kl = np.mean(kl_divergence(softmax(ref), softmax(got)))
assert kl &lt; budget_kl</code></pre>
<h2>8.3 Determinismo e invarianza al batch</h2>
<p>Perché a temperatura 0 due esecuzioni possono dare testi diversi? La somma in virgola mobile non è associativa: <code>(a+b)+c ≠ a+(b+c)</code> negli ultimi bit. Cambiare il batch, l'ordine delle somme parallele o il dispositivo che calcola un esperto cambia i logit di quantità minime, e in un quasi-pareggio cambia il token.</p>
<div class="box num"><span class="tag num">Misura</span> Nel motore reale lo stesso prompt greedy può divergere tra esecuzioni perché un esperto in cache gira sulla GPU (mmvq) e uno mancato sulla CPU, con arrotondamenti diversi, e il contenuto della cache dipende dai tempi degli upload asincroni (<code>docs/bench/2026-12-10-prefix-cache.it.md</code>). Lavoro correlato: dopo aver reso uniforme il numero di warp di mmvq, i logit di una sequenza in un batch da 3 risultano <b>identici bit per bit</b> a quelli della stessa sequenza da sola, fino a 16 righe per passo (<code>2026-12-10-multi-seq.it.md</code>).</div>
<div class="box teoria"><span class="tag teoria">Concetto</span> <b>Batch invariance.</b> Un sistema in cui il risultato di una richiesta dipende da quali altre richieste condividono il batch è difficile da testare e da debuggare. Misurare se il tuo stack la garantisce (e fino a che dimensione di batch) è un test di regressione utile quanto un test funzionale.</div>
<h2>8.4 Dalla correttezza dell'engine alle valutazioni di prodotto</h2>
<p>Un AI engineer ha un secondo livello di verifica: la qualità sul <i>proprio compito</i>. Gli stessi principi valgono, trasposti:</p>
<ul><li><b>Costruisci un set di valutazione</b> da casi reali (anche 50–200), con criteri di successo scritti prima. Versionalo come un test suite.</li>
<li><b>Fissa ciò che puoi</b>: temperatura 0, stesso template, stesso seed dove esiste; misura comunque la varianza ripetendo le esecuzioni.</li>
<li><b>Dichiara un margine di rumore.</b> Nel tuning di rustico due misure della stessa configurazione differivano del 7.8%: un miglioramento del 7.1% non conta (<code>docs/bench/2026-12-11-tune-coding-quick.it.md</code>). Lo stesso vale per le metriche di qualità.</li>
<li><b>Confronta alternando</b> (A/B/A/B) per cancellare le derive (cap. 10).</li>
<li><b>Usa LLM-as-judge con cautela</b>: ha bias (verbosità, posizione, auto-preferenza). Calibralo su un campione valutato da persone e tienilo come indicatore, non come verità.</li></ul>
<pre><code>def regression(cases, run_a, run_b, judge):
    wins = {"a": 0, "b": 0, "tie": 0}
    for c in cases:
        out_a, out_b = run_a(c), run_b(c)            # due quant, due prompt, due modelli
        wins[judge(c, out_a, out_b)] += 1            # esito: "a" | "b" | "tie"
    return wins                                      # poi: intervallo di confidenza, non solo la media</code></pre>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-cuda/tests/golden_gpu.rs</code> e <code>golden_full</code>, <code>crates/rustico-vulkan/tests/golden_vk.rs</code>; <code>tools/logit-dump</code> produce i logit di riferimento; <code>docs/bench/2026-12-09-golden-logits.it.md</code> spiega il protocollo.</div>
</section>

<section class="chapter" id="c9"><h1><span>9</span>Integrazione: usare il motore come un servizio</h1>
<h2>9.1 API compatibile OpenAI</h2>
@@api@@
<p><code>rustico serve</code> espone <code>/v1/chat/completions</code>, <code>/v1/completions</code>, <code>/v1/models</code> con streaming SSE, più endpoint in stile llama.cpp (<code>/tokenize</code>, <code>/health</code>, <code>/slots</code>). Qualsiasi client OpenAI funziona cambiando l'URL base.</p>
<pre><code>import time
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")   # nessuna chiave reale

t0 = time.perf_counter(); first = None; n = 0
stream = client.chat.completions.create(
    model="qwen4",  # il nome come elencato da /v1/models
    temperature=0, stream=True,
    messages=[{"role": "system", "content": STABLE_INSTRUCTIONS},      # prima il prefisso stabile…
              {"role": "user", "content": question}])                  # …poi ciò che cambia
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        n += 1
        if first is None: first = time.perf_counter() - t0             # TTFT lato client
total = time.perf_counter() - t0
print(f"TTFT {first:.2f}s · {n/(total-first):.1f} chunk/s")</code></pre>
<div class="box note"><b>Misura sempre dal lato client.</b> Il server riporta nei <i>timings</i> dell'ultimo chunk i tempi di prefill e decode e quanti token sono arrivati dalla cache; ma i numeri che importano all'utente (TTFT, jitter) li vedi solo misurando dal client, includendo rete e code.</div>
<h2>9.2 Progettare i prompt per la cache</h2>
<ul><li>Stabile prima, variabile dopo: istruzioni, esempi, documenti fissi in testa; domanda e contesto recuperato in coda.</li>
<li>Niente timestamp, ID di richiesta o contenuti che cambiano nei primi blocchi del prompt.</li>
<li>Mantieni l'ordine dei documenti stabile se riusi gli stessi (la cache riusa un prefisso, non un sottoinsieme).</li>
<li>Per conversazioni, rimanda la cronologia completa: se estende ciò che lo slot contiene già, solo i token nuovi vengono valutati.</li></ul>
<h2>9.3 Osservabilità</h2>
<table class="t"><tr><th>Cosa guardare</th><th>Dove</th><th>Perché</th></tr>
<tr><td>tok/s di prefill e decode, richieste in coda</td><td><code>/metrics</code> (Prometheus), dashboard <code>GET /</code></td><td>saturazione e regressioni di prestazioni</td></tr>
<tr><td>Hit rate delle cache (esperti, prefissi, KV)</td><td>dashboard, statistiche</td><td>spiega variazioni di latenza e throughput</td></tr>
<tr><td>Stato degli slot</td><td><code>/slots</code></td><td>quante sequenze attive, quanto contesto</td></tr>
<tr><td>Temperatura e throttling</td><td>strumenti di sistema</td><td>su hardware portatile cambia i numeri del 2×</td></tr></table>
<h2>9.4 Router e fallback</h2>
<p>Con un file <code>router.toml</code> le richieste per un altro modello vengono inoltrate a upstream (llama.cpp, vLLM, Ollama…) con priorità, fallback, health check e circuit breaker; il proxy SSE è trasparente. È lo stesso schema di un API gateway: un punto di ingresso, più backend, politiche di fallback.</p>
<h2>9.5 Locale o API a pagamento?</h2>
<p>Non c'è una risposta unica; ci sono assi da valutare con i tuoi numeri.</p>
<table class="t cmp"><tr><th>Asse</th><th>Motore locale (come rustico)</th><th>API di un provider</th></tr>
<tr><td>Privacy dei dati</td><td>i dati non lasciano la macchina</td><td>dipende da contratto e regione</td></tr>
<tr><td>Costo</td><td>hardware + energia + tempo di manutenzione; nessun costo per token</td><td>per token, scala con l'uso</td></tr>
<tr><td>Qualità massima</td><td>limitata dai modelli aperti e dall'hardware (qui un MoE da 35B a ~3 bit)</td><td>modelli di frontiera</td></tr>
<tr><td>Velocità</td><td>~40 tok/s su un portatile da 6 GB; scala con la memoria</td><td>alta, ma dipende da carico e piano</td></tr>
<tr><td>Operatività</td><td>aggiornamenti, monitoraggio, capacità a tuo carico</td><td>a carico del provider</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concetto</span> Un buon pattern è l'<b>astrazione sull'interfaccia</b>: tutto parla l'API OpenAI, quindi puoi sviluppare e provare in locale (veloce, economico, privato) e puntare a un provider per i casi che richiedono più qualità, cambiando l'URL base. Il router di rustico implementa proprio questa idea.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
