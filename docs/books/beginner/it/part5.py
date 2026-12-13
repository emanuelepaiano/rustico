from svg import *

def figs():
    F={}
    b=''
    rows=[('llama.cpp (baseline)',30.1,'b0'),('rustico ibrido @64k (M4)',39.97,'b2'),('rustico long-ctx @64k (M5)',37.5,'b4')]
    for i,(n,v,c) in enumerate(rows):
        y=12+i*34; w=v*13
        b+=text(205,y+17,n,12,'end')+f'<rect x="215" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>'+text(222+w,y+17,f'{v} tok/s',11,'start','sub')
    F['cuda']=cap(svg(780,125,b),'Figura 21 — Decode a 64k di contesto sulla RTX 3060 (6 GB): rustico contro la baseline.')
    b=''
    steps=[('Specifica','APP.md'),('Piano','MILESTONES.md'),('Decisione','ADR-00N'),('Codice + test','golden, unit'),('Misura','docs/bench'),('Diario','PROGRESS.md')]
    for i,(a,s) in enumerate(steps):
        b+=box(10+i*118,20,108,56,a,'b1' if i%2==0 else 'b3',12,s)
        if i: b+=arrow(10+i*118-10,48,10+i*118,48)
    b+=arrow(660,76,660,100,dash=True)+arrow(660,100,60,100,dash=True)+arrow(60,100,60,76,dash=True)
    F['loop']=cap(svg(720,115,b),'Figura 22 — Il ciclo di lavoro del progetto: una voce di checklist alla volta.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c15"><h1><span>15</span>Il metodo di lavoro e i risultati</h1>
<h2>15.1 Le regole</h2>
{F['loop']}
<p>Il progetto segue regole scritte in <code>AGENTS.md</code>, che valgono per chiunque (persone o agenti) e che sono la parte più riutilizzabile di tutto:</p>
<ul><li><b>Una voce di checklist alla volta</b>, dalla milestone in corso. Se è troppo grande, la si spezza.</li>
<li><b>Corretto prima di veloce</b>: nessuna ottimizzazione senza un test di correttezza che la copra.</li>
<li><b>Misura, non indovinare</b>: ogni affermazione di prestazioni ha un benchmark salvato e datato.</li>
<li><b>Niente iperparametri nel codice</b>: tutto dai metadati.</li>
<li><b>Niente tipi CUDA/Vulkan fuori dal loro crate.</b></li>
<li><b>Non cancellare test per farli passare.</b> Se un test è sbagliato lo si spiega.</li>
<li><b>Se una specifica è sbagliata, fermarsi e annotare</b> invece di deviare in silenzio.</li>
<li><b>Ogni unsafe ha un commento <code>// SAFETY:</code></b> che spiega perché è corretto.</li></ul>
<h2>15.2 I documenti di governo</h2>
<table class="t"><tr><th>File</th><th>A che serve</th></tr>
<tr><td><code>APP.md</code></td><td>specifiche e architettura: la fonte di verità sul <i>cosa</i></td></tr>
<tr><td><code>MILESTONES.md</code></td><td>il piano a fasi M0…M15 con checklist</td></tr>
<tr><td><code>PROGRESS.md</code></td><td>stato corrente, diario di sessione (le più recenti in cima), decisioni D-0xx, problemi aperti</td></tr>
<tr><td><code>docs/adr/</code></td><td>decisioni architetturali motivate (stack, trait, DeltaNet a blocchi, secondo backend, Intel)</td></tr>
<tr><td><code>docs/bench/</code></td><td>un file per ogni misurazione, con data e configurazione</td></tr>
<tr><td><code>docs/GUIDA.it.md</code></td><td>guida pratica: installazione, avvio, tuning</td></tr>
<tr><td><code>graphify-out/</code></td><td>grafo della conoscenza del codice, interrogabile (<code>graphify query "…"</code>)</td></tr></table>
<h2>15.3 Le tappe</h2>
<table class="t"><tr><th>Milestone</th><th>Cosa ha aggiunto</th><th>Stato</th></tr>
<tr><td>M0</td><td>Setup, baseline llama.cpp, misure hardware</td><td>quasi tutto</td></tr>
<tr><td>M1</td><td>Parser GGUF, quantizzazioni, tokenizer</td><td>fatta</td></tr>
<tr><td>M2</td><td>Modello di riferimento su CPU, confronto con llama.cpp</td><td>fatta</td></tr>
<tr><td>M3</td><td>Backend CUDA (modello ridotto = CPU a 1.5·10⁻⁶)</td><td>fatta</td></tr>
<tr><td>M4</td><td>MoE offloading ibrido, cache esperti, 64k</td><td>fatta</td></tr>
<tr><td>M5</td><td>Scheduler, API, contesti lunghi, flash attention</td><td>quasi tutto</td></tr>
<tr><td>M6</td><td>Cache RAM/disco, prefix cache, n-gram</td><td>fatta</td></tr>
<tr><td>M7</td><td>Speculative decoding (nessuno speedup misurato)</td><td>parziale</td></tr>
<tr><td>M8–M9</td><td>Dashboard, playground, router</td><td>fatte</td></tr>
<tr><td>M10–M11</td><td>Docker, release, preparazione multi-backend</td><td>fatte</td></tr>
<tr><td>M12</td><td>Backend Vulkan e Intel</td><td>chiusa, residui rinviati</td></tr>
<tr><td>M13–M15</td><td>SYCL, tuning per profilo, visione</td><td>M15 sperimentale</td></tr></table>
<h2>15.4 I numeri che contano</h2>
{F['cuda']}
<table class="t"><tr><th>Cosa</th><th>Valore</th></tr>
<tr><td>Qualità del quant di riferimento (IQ3_XXS)</td><td>perplexity +1.85%, KL media 0.152, top-1 uguale 85%</td></tr>
<tr><td>Contesto lungo (6 GB di VRAM)</td><td>64k token, 5.7 GB, ago nel pagliaio 9/9</td></tr>
<tr><td>Prefix cache (7k token)</td><td>TTFT 23.0 s → 4.0 s</td></tr>
<tr><td>Cache esperti con warm-up</td><td>hit rate 56.6% → 87.5%</td></tr>
<tr><td>Vulkan B60</td><td>decode 29.7 tok/s, prefill 189 tok/s, logit entro 2.6·10⁻⁶</td></tr></table>
<h2>15.5 Cosa resta aperto</h2>
<ul><li>Confronto con llama.cpp SYCL/Vulkan sulla B60 (mancano oneAPI e <code>glslc</code> sulla macchina).</li>
<li>Matrici cooperative (XMX) e kernel IQ a 8 valori per il prefill MoE su Vulkan.</li>
<li>Speculative decoding con verifica più economica, MTP con speedup reale.</li>
<li>CI su GitHub mai eseguita; licenza dichiarata ma file <code>LICENSE</code> assente.</li></ul>
</section>

<section class="chapter" id="c16"><h1><span>16</span>Percorso di studio e glossario</h1>
<h2>16.1 In che ordine leggere il codice</h2>
<table class="t"><tr><th>#</th><th>Obiettivo</th><th>Apri</th></tr>
<tr><td>1</td><td>Capire i dati</td><td><code>rustico-gguf/src/lib.rs</code>, poi <code>rustico inspect</code> sul modello</td></tr>
<tr><td>2</td><td>Capire un formato quantizzato</td><td><code>rustico-quant/src/lib.rs</code>: <code>block_q8_0</code>, <code>block_q4_k</code></td></tr>
<tr><td>3</td><td>Il contratto</td><td><code>rustico-backend/src/backend.rs</code> e <code>blocks.rs</code>; <code>docs/adr/ADR-002</code></td></tr>
<tr><td>4</td><td>Il modello in "slow motion"</td><td><code>rustico-cpu/src/reference/</code> (un blocco per file)</td></tr>
<tr><td>5</td><td>Come si compone il modello</td><td><code>rustico-model/src/qwen4exp/graph.rs</code></td></tr>
<tr><td>6</td><td>Un kernel veloce</td><td><code>rustico-cpu/src/kernels/</code> (AVX2) oppure <code>rustico-vulkan/shaders/matvec_q8_0.comp</code></td></tr>
<tr><td>7</td><td>La gestione della memoria</td><td><code>rustico-moe/src/plan.rs</code> e <code>cache.rs</code></td></tr>
<tr><td>8</td><td>Come arrivano le richieste</td><td><code>rustico-engine/src/scheduler.rs</code>, <code>rustico-server/src/api.rs</code></td></tr>
<tr><td>9</td><td>Il backend più recente</td><td>capitolo 14 e <code>rustico-vulkan/</code></td></tr></table>
<div class="box note"><b>Esercizi consigliati.</b> (1) Lancia <code>rustico inspect</code> e ritrova nel piano i numeri della Figura 13. (2) Modifica una tolleranza in <code>golden_vk.rs</code> e osserva quando il test fallisce. (3) Confronta <code>block_q8_0</code> con <code>matvec_q8_0.comp</code>: dove sta lo stesso calcolo? (4) Con <code>RUSTICO_VK_PROFILE=batch</code> trova lo shader più costoso in un decode.</div>
<h2>16.2 Comandi utili</h2>
<pre><code>cargo build --release                         # build completa
cargo test --workspace                        # test unitari
cargo test --features golden -- --ignored     # golden (servono i modelli)
cargo clippy --workspace --all-targets -- -D warnings
graphify query "come funziona la cache esperti?"
rustico run --model M.gguf --vulkan 2 --prompt "Ciao"   # backend Vulkan, dispositivo 2</code></pre>
<h2>16.3 Glossario</h2>
<table class="t gl">
<tr><td><b>Attenzione</b></td><td>meccanismo con cui un token pesa i token precedenti.</td></tr>
<tr><td><b>Backend</b></td><td>un motore di calcolo (CPU, CUDA, Vulkan) dietro il trait comune.</td></tr>
<tr><td><b>Batch / chunk</b></td><td>gruppo di token elaborati insieme in un forward.</td></tr>
<tr><td><b>BPE</b></td><td>algoritmo del tokenizer che fonde coppie frequenti di byte.</td></tr>
<tr><td><b>Decode</b></td><td>generazione di un token alla volta; limitata dalla banda.</td></tr>
<tr><td><b>Embedding</b></td><td>vettore numerico che rappresenta un token.</td></tr>
<tr><td><b>Engram</b></td><td>tabella enorme di embedding di n-grammi consultata per lookup.</td></tr>
<tr><td><b>Esperto</b></td><td>una FFN tra le 256 di un layer MoE.</td></tr>
<tr><td><b>FFN</b></td><td>rete feed-forward: matrici e non linearità applicate a ogni token.</td></tr>
<tr><td><b>GEMM / matvec</b></td><td>moltiplicazione matrice×matrice / matrice×vettore.</td></tr>
<tr><td><b>GGUF</b></td><td>formato di file del modello.</td></tr>
<tr><td><b>Golden test</b></td><td>test che confronta un backend con un riferimento fidato.</td></tr>
<tr><td><b>KV cache</b></td><td>chiavi e valori dei token passati, conservati per l'attenzione.</td></tr>
<tr><td><b>Logit</b></td><td>punteggio non normalizzato di ogni token del vocabolario.</td></tr>
<tr><td><b>MoE</b></td><td>Mixture of Experts: solo pochi esperti attivi per token.</td></tr>
<tr><td><b>MTP</b></td><td>Multi-Token Prediction: layer che predice più token avanti.</td></tr>
<tr><td><b>Prefill</b></td><td>lettura del prompt, tutti i token insieme; limitata dal calcolo.</td></tr>
<tr><td><b>Quantizzazione</b></td><td>rappresentare i pesi con pochi bit più una scala.</td></tr>
<tr><td><b>Router</b></td><td>(MoE) sceglie gli esperti; (server) instrada richieste ad altri motori.</td></tr>
<tr><td><b>SPIR-V</b></td><td>formato binario degli shader Vulkan.</td></tr>
<tr><td><b>Subgroup / warp</b></td><td>gruppo di thread GPU (32) che eseguono in lockstep.</td></tr>
<tr><td><b>Token</b></td><td>pezzo di testo, unità del modello.</td></tr>
<tr><td><b>VRAM</b></td><td>memoria della scheda grafica.</td></tr></table>
<p class="end">Fine. Il modo migliore per studiare è lanciare i comandi, aprire il file indicato e confrontare ciò che vedi con lo schema corrispondente.</p>
</section>
'''
