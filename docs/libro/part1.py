from svg import *

def figs():
    F = {}
    # 1. LLM pipeline
    b = ''
    xs = [10, 135, 260, 385, 510, 635]
    labs = [('Testo','"Ciao mondo"'),('Token','[ 41, 903 ]'),('Embedding','vettori da 2048'),('N blocchi','attenzione + FFN'),('Logit','un punteggio\nper parola'),('Token\nsuccessivo','campionato')]
    for i,(x,(a,s)) in enumerate(zip(xs,labs)):
        b += box(x,40,110,60,a,'b2' if i in (3,) else 'b1',13,s.split('\n')[0] if '\n' not in a else None)
        if i: b += arrow(xs[i-1]+110,70,x,70)
    b += arrow(690,100,690,140,'', dash=True) + arrow(690,140,65,140,'', dash=True) + arrow(65,140,65,100,'', dash=True)
    b += text(380,158,'il token scelto viene aggiunto e il ciclo riparte (generazione autoregressiva)',11,'middle','sub')
    F['llm'] = cap(svg(760,175,b),'Figura 1 — Il ciclo di un modello linguistico: dal testo al token successivo.')
    # 2. memory hierarchy
    b = ''
    rows = [('Registri / cache GPU','~ TB/s','pochi MB','b3'),('VRAM della GPU','~360 GB/s (RTX 3060)','6 GB','b2'),('RAM di sistema','~19 GB/s misurati','38 GB','b1'),('PCIe (RAM ↔ GPU)','~6.5 GB/s','—','b4'),('Disco NVMe','~ 3 GB/s','centinaia di GB','b5')]
    for i,(n,bw,sz,c) in enumerate(rows):
        w = 640 - i*95
        b += f'<rect x="{20+ (640-w)/2}" y="{15+i*52}" width="{w}" height="44" rx="6" class="{c}"/>'
        b += text(340,15+i*52+19,n,13,'middle',bold=True)+text(340,15+i*52+36,f'banda {bw} · capacità {sz}',11,'middle','sub')
    b += text(690,35,'più veloce',11,'end','sub')+text(690,265,'più lento, più grande',11,'end','sub')
    F['mem'] = cap(svg(700,285,b),'Figura 2 — La gerarchia di memoria della macchina di riferimento. Il progetto vive di questi rapporti.')
    # 3. crate layers
    b = ''
    L = [('Interfacce','rustico-cli  ·  rustico-server (HTTP, dashboard, router)','b4'),
         ('Motore','rustico-engine: scheduler, sampler, sessioni, speculative (rustico-spec)','b3'),
         ('Modello e memoria','rustico-model (grafo)  ·  rustico-moe (esperti)  ·  rustico-kv (cache)','b2'),
         ('Contratto','rustico-backend: il trait Backend','b5'),
         ('Calcolo','rustico-cpu  ·  rustico-cuda  ·  rustico-vulkan','b1'),
         ('Dati','rustico-gguf  ·  rustico-quant  ·  rustico-tokenizer  ·  rustico-vision','b6')]
    for i,(t,s,c) in enumerate(L):
        b += box(20,10+i*56,680,46,t,c,13,s)
        if i: b += arrow(360,10+i*56,360,10+i*56-10)
    F['layers'] = cap(svg(720,350,b),'Figura 3 — I livelli del progetto: ogni livello conosce solo quelli sotto di sé.')
    # 4. request flow
    b = ''
    steps = [('Client','POST /v1/chat/completions'),('Server','template di chat, tokenizer'),('Scheduler','slot, coda, chunked prefill'),('Modello','40 layer × blocchi'),('Backend','CPU / CUDA / Vulkan'),('Sampler','scelta del token')]
    for i,(a,s) in enumerate(steps):
        x = 10 + (i%3)*240; y = 20 + (i//3)*100
        b += box(x,y,200,60,a,'b1' if i not in (3,4) else 'b2',13,s)
    b += arrow(210,50,250,50)+arrow(450,50,490,50)+arrow(590,80,590,120)+arrow(490,150,450,150)+arrow(250,150,210,150)
    b += text(360,225,'il token sale come streaming SSE verso il client e rientra nello scheduler per il passo dopo',11,'middle','sub')
    F['flow'] = cap(svg(740,240,b),'Figura 4 — Il viaggio di una richiesta, dal client al token.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c1"><h1><span>1</span>Prima di cominciare</h1>
<p class="lead">Questo libro ti accompagna dentro <b>rustico</b>: un motore di inferenza per modelli linguistici scritto in Rust. Non serve conoscere il machine learning: ogni idea viene introdotta quando serve, con uno schema, poi si indica <i>dove</i> si trova nel codice.</p>
<h2>1.1 Che cos'è rustico, in una frase</h2>
<p>È un programma che prende un modello linguistico già addestrato (un file da decine di gigabyte) e lo <b>esegue</b> per generare testo, su un computer comune con una scheda grafica da soli 6 GB. Non addestra nulla: fa <i>inferenza</i>.</p>
<div class="box why"><b>Perché non basta usare un programma esistente?</b> Programmi come llama.cpp esistono e sono ottimi. rustico è nato per due motivi: farlo girare <i>meglio</i> su un modello specifico e molto particolare (Qwen4-35B-A3B) con memoria limitata, e <i>capire</i> ogni pezzo costruendolo. Il progetto è anche un buon libro di testo: ogni blocco è scritto due volte (una versione lenta e semplice, una veloce) e confrontato numericamente.</div>
<h2>1.2 Come usare questo libro</h2>
<ul>
<li><b>Capitoli 2–3</b>: la teoria minima (che cos'è un LLM, perché la memoria è il problema) e la mappa del progetto.</li>
<li><b>Capitoli 4–6</b>: i dati e il modello: file GGUF, quantizzazione, tokenizer, i blocchi di Qwen4.</li>
<li><b>Capitoli 7–10</b>: il contratto tra grafo e backend, i motori di calcolo (CPU, CUDA), la gestione della memoria (esperti, KV, cache).</li>
<li><b>Capitoli 11–13</b>: il livello alto: scheduler, speculative decoding, server e router.</li>
<li><b>Capitolo 14</b>: il backend Vulkan, l'ultimo lavoro svolto, raccontato nel dettaglio.</li>
<li><b>Capitoli 15–16</b>: il metodo di lavoro, i risultati, un percorso di lettura del codice e un glossario.</li>
</ul>
<p>Nei riquadri trovi tre tipi di nota: <span class="tag teoria">Teoria</span> un concetto generale, <span class="tag codice">Nel codice</span> un file o una funzione da aprire, <span class="tag num">Misura</span> un numero preso dai benchmark salvati in <code>docs/bench/</code>.</p>
<div class="box note"><b>Onestà dei numeri.</b> Tutti i numeri di prestazioni vengono dalla macchina di riferimento (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB di RAM) e da una Intel Arc Pro B60 per il backend Vulkan. Dove una cosa non è stata misurata o non è finita, il libro lo dice.</div>
</section>

<section class="chapter" id="c2"><h1><span>2</span>Teoria minima: come genera un LLM</h1>
<h2>2.1 Dal testo ai numeri</h2>
<p>Un computer non legge lettere: legge numeri. Il primo passo è spezzare il testo in <b>token</b>, pezzi di parola (a volte una parola intera, a volte tre lettere, a volte un singolo byte). Ogni token ha un numero in un <i>vocabolario</i> (Qwen4 ne ha 248 320). Poi ogni numero viene sostituito da un vettore di numeri decimali, l'<b>embedding</b> (2048 numeri per token in questo modello): è la rappresentazione "di significato" che il modello ha imparato.</p>
{F['llm']}
<h2>2.2 Strati di trasformazione</h2>
<p>Il vettore di ogni token attraversa una pila di <b>layer</b> (qui 40). Ogni layer fa due cose, entrambe somme di prodotti tra numeri:</p>
<ol><li><b>Mescola le informazioni tra token</b> (attenzione): per capire "essa" in "la mela è rossa, essa è matura" il layer guarda i token precedenti.</li>
<li><b>Elabora ogni token da solo</b> (rete feed-forward, FFN): due o tre grandi moltiplicazioni di matrici con una non linearità in mezzo.</li></ol>
<p>Alla fine un'ultima moltiplicazione (la <i>testa</i>, <code>lm_head</code>) produce un punteggio, detto <b>logit</b>, per ognuno dei 248 320 token possibili. Un passo di <b>campionamento</b> sceglie il prossimo: il più alto (<i>greedy</i>) oppure uno estratto a sorte in modo pesato (temperatura, top-k, top-p).</p>
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>Matrice per vettore.</b> Quasi tutto il tempo di un LLM è spesso in un'operazione sola: <code>y = W · x</code>, dove <code>W</code> è una matrice di pesi (milioni di numeri) e <code>x</code> un vettore. Ogni elemento di <code>y</code> è il prodotto scalare di una riga di <code>W</code> con <code>x</code>. Nel codice si chiama <b>matvec</b> (matrice-vettore) quando c'è un token solo e <b>matmul/GEMM</b> quando ce ne sono molti insieme.</div>
<h2>2.3 Prefill e decode: due modi di lavorare</h2>
<p>Quando scrivi un prompt di 500 token il modello deve prima "leggerlo": è il <b>prefill</b>. Tutti i 500 token si elaborano insieme, quindi le matrici di pesi si leggono <i>una volta</i> e si usano 500 volte: il lavoro è limitato dalla potenza di calcolo. Poi inizia il <b>decode</b>: un token alla volta. Ogni nuovo token richiede di rileggere <i>tutti</i> i pesi attivi per una sola moltiplicazione: il lavoro è limitato dalla <b>banda di memoria</b>, non dal calcolo.</p>
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>La regola d'oro del decode.</b> Velocità massima ≈ banda di memoria ÷ byte letti per token. Se per ogni token servono 1.3 GB di pesi e la memoria legge 19 GB/s, il tetto è circa 15 token al secondo, qualunque sia la potenza della CPU. Tutto il progetto è una guerra per <i>leggere meno byte</i> (quantizzazione), <i>leggerli da memorie più veloci</i> (cache in VRAM) e <i>non leggerli affatto</i> (esperti non attivati, attenzione sparsa).</div>
<h2>2.4 La cache KV</h2>
<p>Per capire il token numero 1000 l'attenzione ha bisogno di due vettori (chiave <i>K</i> e valore <i>V</i>) di tutti i 999 precedenti. Ricalcolarli ogni volta sarebbe un disastro, quindi si <b>conservano</b>: è la <b>KV cache</b>, che cresce con il contesto. Gestirla bene (capitolo 10) è ciò che permette di arrivare a 64 000 token su 6 GB.</p>
</section>

<section class="chapter" id="c3"><h1><span>3</span>Il problema e la mappa del progetto</h1>
<h2>3.1 Un modello che non entra</h2>
<p>Qwen4-35B-A3B ha 35 miliardi di parametri (più 20 miliardi di una tabella speciale, Engram, e 2 per la predizione multi-token). Anche compresso a circa 3 bit per parametro occupa decine di gigabyte, e la scheda ha 6 GB. La via d'uscita è nel nome: <b>A3B</b> = <i>3 miliardi attivi</i>. È un modello <b>Mixture of Experts</b> (MoE): ogni layer ha 256 "esperti" (piccole FFN) ma per ogni token se ne usano solo 8, scelti da un <i>router</i>. Gli altri 248 restano fermi in memoria.</p>
{F['mem']}
<p>Il piano di rustico, in sintesi: i pezzi piccoli e usati sempre (attenzione, router, KV) stanno in <b>VRAM</b>; gli esperti, enormi e usati a sprazzi, stanno in <b>RAM</b> e vengono calcolati dalla CPU, con i più popolari copiati in una <b>cache in VRAM</b>; la gigantesca tabella Engram sta su <b>disco</b> e se ne leggono poche righe per token.</p>
<h2>3.2 La struttura del repository</h2>
<table class="t"><tr><th>Cartella / crate</th><th>Ruolo</th></tr>
<tr><td><code>rustico-gguf</code></td><td>legge il file del modello (formato GGUF) via mmap</td></tr>
<tr><td><code>rustico-quant</code></td><td>i formati quantizzati (Q8_0, Q4_K, IQ3_S…) e la loro dequantizzazione di riferimento</td></tr>
<tr><td><code>rustico-tokenizer</code></td><td>BPE byte-level costruito dai metadati GGUF</td></tr>
<tr><td><code>rustico-backend</code></td><td>il <i>trait</i> <code>Backend</code>: il contratto che ogni motore di calcolo rispetta</td></tr>
<tr><td><code>rustico-cpu</code> · <code>-cuda</code> · <code>-vulkan</code></td><td>le tre implementazioni del contratto</td></tr>
<tr><td><code>rustico-model</code></td><td>il grafo di Qwen4: come i blocchi si compongono nei 40 layer</td></tr>
<tr><td><code>rustico-moe</code></td><td>pianificatore di memoria, cache degli esperti, soglie CPU/GPU</td></tr>
<tr><td><code>rustico-kv</code></td><td>cache KV a livelli (VRAM, RAM, disco), prefix cache</td></tr>
<tr><td><code>rustico-spec</code></td><td>speculative decoding (n-gram, MTP)</td></tr>
<tr><td><code>rustico-engine</code></td><td>scheduler, sampler, sessioni, metriche</td></tr>
<tr><td><code>rustico-server</code> · <code>-cli</code></td><td>API HTTP, dashboard, router · il binario <code>rustico</code></td></tr>
<tr><td><code>rustico-vision</code></td><td>input immagini (encoder del modello multimodale)</td></tr>
<tr><td><code>docs/</code>, <code>MILESTONES.md</code>, <code>PROGRESS.md</code></td><td>specifiche, decisioni (ADR), benchmark, diario di lavoro</td></tr></table>
{F['layers']}
<p>La regola che tiene in piedi tutto: <b>nessun tipo CUDA o Vulkan fuori dal rispettivo crate</b>. Il resto del codice parla solo con il trait <code>Backend</code>. Per questo lo stesso modello gira, senza cambiare una riga del grafo, su CPU, CUDA e Vulkan.</p>
<h2>3.3 Il viaggio di una richiesta</h2>
{F['flow']}
<div class="box codice"><span class="tag codice">Nel codice</span> Il server è in <code>crates/rustico-server/src/api.rs</code>; lo scheduler in <code>crates/rustico-engine/src/scheduler.rs</code>; il grafo del modello in <code>crates/rustico-model/src/qwen4exp/graph.rs</code>; il comando che mette insieme tutto è <code>crates/rustico-cli/src/serve.rs</code>.</div>
<h2>3.4 I comandi principali</h2>
<pre><code>rustico inspect --model M.gguf --ctx 65536   # metadati, tensori, piano di memoria
rustico run     --model M.gguf --prompt "..." # genera da terminale
rustico serve   --model M.gguf --port 8080    # server OpenAI-compatibile + dashboard
rustico bench   --model M.gguf --pp 512 --tg 128
rustico hw                                    # CPU, GPU CUDA e dispositivi Vulkan</code></pre>
</section>
'''
