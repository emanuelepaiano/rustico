from svg import *

def figs():
    F={}
    # continuous batching
    b=text(10,20,'passo',11,'start','sub')
    slots=[('slot A',['P','P','P','D','D','D','D','D'],'b2'),('slot B',['','','P','P','D','D','D','D'],'b3'),('slot C',['','','','','P','D','D','D'],'b4')]
    for r,(n,cells,c) in enumerate(slots):
        y=40+r*44
        b+=text(60,y+22,n,12,'end')
        for i,cl in enumerate(cells):
            if cl:
                b+=f'<rect x="{70+i*70}" y="{y}" width="64" height="34" rx="4" class="{"b1" if cl=="P" else c}"/>'+text(70+i*70+32,y+22,'prefill' if cl=='P' else 'decode',11,'middle')
    b+=text(380,190,'ogni passo del modello elabora in un solo forward un chunk di prefill e un token per ogni sequenza in decode',11,'middle','sub')
    F['cb']=cap(svg(700,205,b),'Figura 15 — Continuous batching: le sequenze entrano ed escono senza aspettarsi.')
    # speculative
    b=box(10,50,120,50,'Drafter','b4',13,'propone k token')+box(180,50,150,50,'Verifica','b2',13,'un solo forward di k token')+box(380,50,150,50,'Accetta il\nprefisso giusto','b3',12)
    b+=arrow(130,75,180,75)+arrow(330,75,380,75)+box(380,130,150,40,'Rollback del resto','b0',12)+arrow(455,100,455,130)
    b+=text(280,25,'se tutti i k token sono giusti: k token al costo di (circa) uno',11,'middle','sub')
    F['spec']=cap(svg(560,185,b),'Figura 16 — Speculative decoding.')
    # vulkan toolchain
    b=box(10,40,110,56,'GLSL','b1',13,'shaders/*.comp')+box(160,40,110,56,'shaderc','b5',13,'a build time')+box(310,40,110,56,'SPIR-V','b3',13,'nel binario')+box(460,40,110,56,'Pipeline','b2',13,'ash · driver')+box(610,40,90,56,'GPU','b4',13,'Intel B60')
    for x1,x2 in [(120,160),(270,310),(420,460),(570,610)]: b+=arrow(x1,68,x2,68)
    F['vk']=cap(svg(720,120,b),'Figura 17 — Dal sorgente dello shader all\'esecuzione sulla scheda.')
    # matvec workgroup
    b=text(10,22,'riga r di W (pesi quantizzati)',12,'start',bold=True)
    for i in range(32): b+=f'<rect x="{10+i*21}" y="30" width="19" height="26" class="{"b1" if i%2==0 else "b3"}"/>'
    b+=text(10,75,'lane 0 … 31 di un subgroup: ogni lane legge e decodifica la sua fetta della riga',11,'start','sub')
    for i in range(32): b+=arrow(19+i*21,56,19+i*21,92) if i%4==0 else ''
    b+=box(10,92,672,34,'prodotti parziali  p0 … p31  (uno per lane, già moltiplicati per x)','b0',12)
    b+=arrow(346,126,346,152)+box(246,152,200,34,'subgroupAdd → y[r]','b2',13)
    F['mv']=cap(svg(700,200,b),'Figura 18 — Un workgroup di 32 lane calcola una riga dell\'uscita: ogni lane un pezzo, poi una somma di gruppo.')
    # commands batching
    b=text(10,22,'prima: una sottomissione per operazione',12,'start',bold=True)
    for i in range(12): b+=f'<rect x="{10+i*50}" y="30" width="44" height="22" rx="3" class="b1"/>'+f'<line x1="{54+i*50}" y1="52" x2="{54+i*50}" y2="68" class="ln" stroke-dasharray="3 2"/>'
    b+=text(10,86,'ogni "attesa" ferma la CPU finché la GPU non finisce: ~0.8 token/s',11,'start','sub')
    b+=text(10,120,'dopo: un command buffer, un solo invio',12,'start',bold=True)
    b+=f'<rect x="10" y="128" width="600" height="22" rx="3" class="b2"/>'+text(310,144,'matmul · norma · DeltaNet · MoE · … (~1500 comandi per token)',11,'middle')
    b+=text(10,172,'si invia solo quando serve un risultato sull\'host (lettura, scrittura): circa 30 invii per token',11,'start','sub')
    F['batch']=cap(svg(660,185,b),'Figura 19 — Raggruppare i comandi: da 0.8 a 2.4 tok/s (misurati sulla GPU integrata), solo cambiando quando si invia il lavoro.')
    # results bar
    rows=[('B60 decode (tg)',29.7,'b2'),('B60 prefill (pp512)',189,'b4'),('iGPU decode',2.5,'b1'),('CPU riferimento decode',0.6,'b0')]
    b=''
    for i,(n,v,c) in enumerate(rows):
        y=12+i*34
        w=max(3,v*2.6)
        b+=text(165,y+17,n,12,'end')+f'<rect x="175" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>'+text(182+w,y+17,f'{v} tok/s',11,'start','sub')
    F['res']=cap(svg(700,160,b),'Figura 20 — Risultati del backend Vulkan (modello intero, greedy).')
    return F

def html(F):
    return f'''
<section class="chapter" id="c11"><h1><span>11</span>L'engine: scheduler e sampler</h1>
<h2>11.1 Più richieste, un solo modello</h2>
<p>Lo <b>scheduler</b> (<code>rustico-engine/src/scheduler.rs</code>) gira in un thread dedicato e fa da vigile urbano. Ha un numero fisso di <b>slot</b> (sequenze attive), ciascuno con il proprio stato (KV, stati DeltaNet). Ad ogni passo costruisce <i>un</i> forward del modello che contiene: un token di decode per ogni slot attivo, più un <b>chunk di prefill</b> (es. 128 token) per una sequenza che sta ancora leggendo il prompt. È il <b>continuous batching</b>: una richiesta nuova non aspetta che le altre finiscano.</p>
{F['cb']}
<p>Il <b>chunked prefill</b> evita che un prompt da 30 000 token blocchi tutti: viene fatto a pezzi, intercalati ai decode degli altri. Lo scheduler gestisce anche cancellazione (il client chiude la connessione → la richiesta si annulla), riuso dello stato se un prompt estende i token già presenti, e interrogazione della prefix cache.</p>
<h2>11.2 Il sampler</h2>
<p>Dopo il forward si hanno i logit. Il <b>sampler</b> (<code>sampler.rs</code>) applica, nell'ordine di llama.cpp: penalità di ripetizione, <b>top-k</b> (tieni i k migliori), <b>top-p</b> (tieni il nucleo che copre il p% della probabilità), <b>min-p</b>, <b>temperatura</b> (appiattisce o accentua la distribuzione), poi estrae. A temperatura 0 prende il massimo (greedy), ed è determinista: il test principale. Il sampler è verificato identico a quello di llama.cpp.</p>
<div class="box note"><b>Ragionamento.</b> Il modello può emettere un "pensiero" prima della risposta; <code>rustico-server/src/reasoning.rs</code> lo separa dal contenuto finale, e le opzioni di chat permettono di limitarlo.</div>
</section>

<section class="chapter" id="c12"><h1><span>12</span>Speculative decoding</h1>
<p>Se il decode è limitato dalla banda, verificare <i>k</i> token in un colpo solo costa poco più di uno solo (i pesi si leggono una volta). L'idea: un <b>drafter</b> economico propone k token, il modello vero li verifica tutti insieme e tiene il prefisso giusto.</p>
{F['spec']}
<p>Due drafter: <b>n-gram</b> (cerca nel testo già visto l'ultima sequenza e propone ciò che seguiva: ottimo su codice e testi ripetitivi) e <b>MTP</b> (il layer extra del modello). Il codice (<code>rustico-spec</code>) implementa verifica a batch, rollback della KV e degli stati DeltaNet, e un modello di costo che <i>spegne</i> la speculazione quando non conviene.</p>
<div class="box note"><b>Risultato negativo, documentato.</b> Sul modello reale, con l'offload degli esperti, la verifica di 2 token costa circa 2× un decode normale (ogni token attiva esperti diversi, quindi si leggono molti più pesi): <b>nessuno speedup</b> (verifica 149 ms contro 26 ms di decode, <code>docs/bench/2026-12-11-speculative-ngram.it.md</code>). Il progetto lo registra come decisione D-040 invece di nasconderlo. È una lezione: la tecnica funziona in teoria, ma l'architettura MoE ne cambia l'economia.</div>
</section>

<section class="chapter" id="c13"><h1><span>13</span>Server, dashboard e router</h1>
<p><code>rustico-server</code> (axum) espone API compatibili con OpenAI (<code>/v1/chat/completions</code>, <code>/v1/completions</code>, <code>/v1/models</code>, streaming SSE) e alcuni endpoint stile llama.cpp (<code>/tokenize</code>, <code>/health</code>, <code>/slots</code>). Qualsiasi client OpenAI funziona cambiando solo l'URL; è stato provato con il client ufficiale.</p>
<ul><li><b>Dashboard</b> (<code>GET /</code>): una sola pagina servita dal binario (nessun build Node): tok/s di prefill e decode, memoria VRAM/RAM, heatmap layer × esperto della cache, hit rate delle cache, storico richieste. Alimentata da <code>/api/stats/stream</code> (SSE) e <code>/metrics</code> (Prometheus).</li>
<li><b>Playground</b>: chat e completion dal browser, con parametri di sampling e probabilità dei token.</li>
<li><b>Router</b> (<code>router.rs</code>): con un file <code>router.toml</code> le richieste per un altro modello vengono inoltrate a upstream (llama.cpp, vLLM, Ollama…) con priorità, fallback, health check e circuit breaker, e il proxy SSE è trasparente.</li>
<li><b>Visione</b>: le immagini (<code>image_url</code>) passano per <code>rustico-vision</code>.</li></ul>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-server/src/{{api,router,monitor,reasoning}}.rs</code>; la pagina della dashboard in <code>crates/rustico-server/src/ui/</code>. I test d'integrazione usano server finti su porte libere (<code>router_tests.rs</code>).</div>
</section>

<section class="chapter" id="c14"><h1><span>14</span>Il backend Vulkan (M12)</h1>
<p>Questo è l'ultimo grande lavoro, ed è il capitolo da seguire passo passo. L'obiettivo: far girare lo stesso modello su una <b>Intel Arc Pro B60</b> (24 GB, nessun CUDA) e sulla GPU integrata Intel.</p>
<h2>14.1 Perché Vulkan</h2>
<p>CUDA funziona solo con NVIDIA. <b>Vulkan</b> è un'API grafica e di calcolo aperta, presente su GPU Intel, AMD e NVIDIA. Il compromesso (ADR-004): più lavoro manuale (nessuna libreria matematica pronta, i kernel si scrivono da zero), ma un solo backend per quasi ogni scheda.</p>
{F['vk']}
<p>Gli <b>shader</b> sono programmi per la GPU scritti in GLSL (<code>crates/rustico-vulkan/shaders/*.comp</code>). <code>build.rs</code> li compila con <code>shaderc</code> in <b>SPIR-V</b> e li incorpora nel binario; a runtime il crate <code>ash</code> (binding Vulkan) li carica in <i>pipeline</i>. Nessun tipo <code>ash</code> esce dal crate.</p>
<h2>14.2 Il matvec quantizzato in uno shader</h2>
{F['mv']}
<p>Un <b>workgroup</b> di 32 thread (un <i>subgroup</i>) calcola <i>una</i> riga dell'uscita. Ogni lane legge la sua parte dei blocchi quantizzati, li decodifica e moltiplica per <code>x</code>; poi <code>subgroupAdd</code> somma i 32 parziali. I token multipli (prefill) usano la seconda dimensione del dispatch. Per i formati IQ le tabelle dei codebook sono passate come buffer (<code>tables.rs</code>), perché GLSL non può includere tabelle enormi come costanti.</p>
<div class="box num"><span class="tag num">Misura</span> Sulla B60 la banda utile raggiunge ~430 GB/s; i matvec per tipo vanno da 165 a 430 GB/s (<code>docs/bench/2026-12-11-vulkan-b60-matvec-types.it.md</code>). Quattordici tipi hanno uno shader, verificato contro un riferimento f64.</div>
<h2>14.3 Tutti i blocchi del modello sulla GPU</h2>
<p><code>VulkanBackend</code> (<code>src/backend.rs</code>) implementa l'intero trait: HC (<code>hc.comp</code>), DeltaNet (4 shader), attenzione sparsa con KV su GPU (5 shader: split, pool, scores, select, attend), MoE (router + matvec con <i>indice di esperto</i> + combine), Engram. L'embedding resta sull'host: serve una riga per token. Il test golden confronta 52 righe di logit con la CPU: errore massimo relativo ≤ 2.6·10⁻⁶, anche con la selezione sparsa forzata.</p>
<h2>14.4 Lezione di prestazioni: il lavoro a lotti</h2>
<p>La prima versione funzionante era lenta, ma la causa non era nei kernel: ogni operazione veniva inviata alla GPU e attesa. Registrare tutto in un command buffer e inviarlo solo quando serve un risultato sull'host ha moltiplicato la velocità, senza toccare uno shader.</p>
{F['batch']}
<p>Lo strumento che ha reso visibile il problema è nel codice: <code>RUSTICO_VK_STATS=1</code> (invii, comandi, attesa) e <code>RUSTICO_VK_PROFILE=batch</code> (tempo GPU per ogni shader con i timestamp). <b>Misura, non indovinare</b> è una regola di AGENTS.md.</p>
<h2>14.5 Prefill: il GEMM a tile</h2>
<p>Con molti token per volta, rileggere i pesi per ogni token è uno spreco. Il <b>GEMM a tile</b> (<code>build.rs</code> lo genera da shader di dequantizzazione, per tipo) assegna a ogni workgroup un riquadro 64 righe × 64 token: i pesi del tile si decodificano <i>una volta</i> e si riusano per 64 token. Scritto in f32, senza matrici cooperative.</p>
<h2>14.6 Budget di memoria e ricaduta su CPU</h2>
<p>Un modello più grande della VRAM non deve fallire. Il backend tiene il conto dei byte caricati sul dispositivo (<code>RUSTICO_VK_BUDGET_MB</code>, default: heap − 1.5 GiB). Le matrici che non entrano restano sull'host e passano per il <code>CpuBackend</code>; i layer MoE che non entrano girano interi su CPU. Verificato con 8 GB: output identico, più lento (1.5 tok/s).</p>
<h2>14.7 Risultati e un errore istruttivo</h2>
{F['res']}
<div class="box note"><b>L'errore di metodo.</b> I primi numeri (0.8–2.6 tok/s) erano misurati sulla GPU integrata invece che sulla B60: l'indice del dispositivo 0 è l'iGPU, la B60 è la 2. Si è scoperto solo quando le prestazioni "non tornavano" rispetto ai microbenchmark. Lezione: quando i numeri sono incoerenti, controllare prima <i>cosa si sta misurando</i>.</div>
<h2>14.8 Un esperimento scartato</h2>
<p>Per accelerare il prefill MoE si è provato a raggruppare i token per esperto (ordinamento + GEMM per esperto): corretto, ma non più veloce (177–182 contro 188 tok/s). Il collo di bottiglia è il costo di decodificare i formati IQ elemento per elemento, non la rilettura dei pesi. Il codice è stato rimosso e il risultato negativo annotato in <code>docs/bench/2026-12-11-vulkan-model-b60.it.md</code>.</p>
<div class="box codice"><span class="tag codice">Per seguirlo nel codice</span> Leggi nell'ordine: <code>shaders/matvec_q8_0.comp</code> (il più semplice) → <code>shaders/mv_main.glsl</code> → <code>src/pipeline.rs</code> → <code>src/device.rs</code> (batching) → <code>src/backend.rs</code> (<code>matmul_raw</code>, <code>moe_ffn</code>) → <code>tests/hw.rs</code> (come si verifica uno shader).</div>
</section>
'''
