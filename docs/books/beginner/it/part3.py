from svg import *

def figs():
    F = {}
    # backend trait
    b = box(220,10,260,50,'Grafo del modello (rustico-model)','b3',13,'uguale per tutti: chiama i blocchi')
    b += box(200,90,300,50,'trait Backend','b5',14,'hc_mix · delta_net · sparse_attention · moe_ffn · engram · matmul')
    b += arrow(350,60,350,90)
    for i,(n,s,c) in enumerate([('CpuBackend','riferimento + AVX2/AVX-512','b1'),('CudaBackend','kernel .cu, stream, pool','b2'),('VulkanBackend','shader GLSL → SPIR-V','b4')]):
        x=20+i*235
        b += box(x,190,200,56,n,c,13,s)+arrow(350,140,x+100,190)
    F['trait']=cap(svg(700,265,b),'Figura 10 — Un contratto, tre motori: il grafo non sa quale backend sta usando.')
    # golden test
    b = box(10,40,150,50,'Riferimento CPU','b1',13,'lento, scalare f32')+box(10,120,150,50,'llama.cpp','b3',13,'logit di riferimento')
    b += box(260,70,160,60,'Backend nuovo','b2',13,'CUDA / Vulkan')
    b += box(520,70,170,60,'Confronto','b4',13,'errore max relativo\ntop-1 uguale?')
    b += arrow(160,65,260,90)+arrow(420,100,520,100)+arrow(160,145,520,115,dash=True)+arrow(160,65,520,85,dash=True)
    F['golden']=cap(svg(700,190,b),'Figura 11 — La tecnica che tiene il progetto onesto: ogni backend si confronta con un riferimento lento e semplice.')
    # hybrid MoE decode
    b = box(10,60,110,50,'Router\n(GPU)','b4',12)
    b += box(190,10,180,50,'Esperti in cache VRAM','b2',12,'calcolati sulla GPU')+box(190,110,180,50,'Esperti freddi in RAM','b1',12,'calcolati dalla CPU (AVX2)')
    b += arrow(120,85,190,35)+arrow(120,85,190,135)
    b += box(430,60,110,50,'Somma\npesata','b3',12)+arrow(370,35,430,80)+arrow(370,135,430,95)
    b += text(280,190,'le due strade lavorano in parallelo; poi il risultato rientra sulla GPU',11,'middle','sub')
    F['hyb']=cap(svg(560,205,b),'Figura 12 — Decode MoE ibrido: metà del lavoro sulla GPU, metà sulla CPU, nello stesso istante.')
    # budget
    parts=[('Esperti in RAM','11.3 GiB','b1',11.3),('Engram su disco','20.3 GiB','b5',20.3),('Pesi in VRAM','~1.9 GB','b2',1.9),('KV 64k (q8_0)','0.65 GB','b4',0.65),('Cache esperti','~2.3 GB','b3',2.3)]
    b=''
    for i,(n,v,c,val) in enumerate(parts):
        y=10+i*34
        b+=text(130,y+17,n,12,'end')+f'<rect x="140" y="{y}" width="{val*18}" height="24" rx="3" class="{c}"/>'+text(148+val*18,y+17,v,11,'start','sub')
    F['budget']=cap(svg(620,185,b),'Figura 13 — Dove vive ogni cosa (budget reale a 64k di contesto, GSQ-RCO-IQ3_XXS).')
    # KV tiers
    b=''
    tiers=[('L0 · VRAM','blocchi KV attivi','b2'),('L1 · RAM','blocchi evitti, indicizzati per hash del prefisso','b1'),('L2 · disco','un file per blocco, validato','b5')]
    for i,(n,s,c) in enumerate(tiers):
        b+=box(20+i*230,20,210,70,n,c,13,s.replace('evitti','espulsi'))
        if i: b+=arrow(20+i*230-20,55,20+i*230,55,both=True)
    b+=text(350,115,'prefisso comune tra richieste → si riusa invece di ricalcolare (TTFT su 7k token: 23 s → 4 s)',11,'middle','sub')
    F['kv']=cap(svg(700,130,b),'Figura 14 — La cache dei prefissi a tre livelli.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c7"><h1><span>7</span>Il trait Backend e come si verifica</h1>
<h2>7.1 Tre cose separate</h2>
<p>La decisione architetturale più importante (ADR-002) è separare tre cose che di solito si mescolano:</p>
<ol><li><b>Dove sono i pesi</b> (nomi dei tensori, forme): <code>rustico-model</code> li cerca per nome nel GGUF e controlla le forme.</li>
<li><b>Come si calcola un blocco</b>: dipende dal backend (riferimento f32, kernel SIMD, kernel CUDA fusi, shader Vulkan).</li>
<li><b>In che ordine si compongono i blocchi</b> (il grafo): uguale per tutti.</li></ol>
{F['trait']}
<p>Il trait espone operazioni <b>a granularità di blocco</b> (<code>hc_mix</code>, <code>delta_net</code>, <code>sparse_attention</code>, <code>moe_ffn</code>, <code>engram</code>) e non singoli kernel elementari. Così un backend è libero di <i>fondere</i> più passi in un solo lancio GPU, il che conta moltissimo: lanciare un kernel costa decine di microsecondi, e un modello a 40 layer ne farebbe migliaia.</p>
<pre><code>// idea semplificata di crates/rustico-backend/src/backend.rs
trait Backend {{
    type Buf; type Matrix; type Moe; type DeltaNet; ...    // tipi del backend
    fn prepare_matrix(&amp;self, t: &amp;QTensor) -> Self::Matrix;   // carica/riordina i pesi
    fn matmul(&amp;self, w: &amp;Self::Matrix, x: &amp;Self::Buf, y: &amp;mut Self::Buf, n: usize);
    fn moe_ffn(&amp;self, dims, w: &amp;Self::Moe, x, y, n);
    fn delta_net(&amp;self, ...); fn sparse_attention(&amp;self, ...);
}}</code></pre>
<h2>7.2 Correttezza prima della velocità</h2>
<p>Ogni blocco esiste prima come <b>riferimento CPU</b> scalare in f32: lento, leggibile, ovviamente giusto. Ogni backend veloce deve riprodurlo entro una tolleranza scritta nel test.</p>
{F['golden']}
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>Perché non basta "il testo viene bene"?</b> Un errore numerico minuscolo in un layer si accumula su 40 layer e migliaia di token, e il testo può sembrare sensato pur essendo sbagliato. Confrontare i <i>logit</i> (i 248 320 punteggi) riga per riga con un riferimento rivela errori che il testo nasconde. Il progetto misura l'<i>errore massimo relativo</i> (per Vulkan ≤ 2.6·10⁻⁶) e la concordanza del top-1 con llama.cpp.</div>
<div class="box codice"><span class="tag codice">Nel codice</span> test golden: <code>crates/rustico-cuda/tests/golden_gpu.rs</code>, <code>crates/rustico-vulkan/tests/golden_vk.rs</code>. Usano il modello vero troncato a 4 layer. Si lanciano con <code>cargo test --features golden -- --ignored</code> (richiedono i modelli in <code>$RUSTICO_MODELS</code>).</div>
</section>

<section class="chapter" id="c8"><h1><span>8</span>I motori di calcolo: CPU e CUDA</h1>
<h2>8.1 Il kernel che conta: matvec quantizzato</h2>
<p>Un kernel che calcola <code>y = W·x</code> con <code>W</code> quantizzata <b>non dequantizza prima</b>: legge i blocchi compressi e li usa al volo. Su CPU i valori <code>x</code> vengono prima quantizzati in Q8_K, poi il prodotto è fatto con istruzioni intere SIMD (AVX2: 32 byte per istruzione; AVX-512 dove c'è). Su CUDA lo stesso schema usa l'istruzione <code>dp4a</code> (4 prodotti interi in uno) ed è un porting del kernel <code>mmvq</code> di ggml.</p>
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>SIMD e warp.</b> Un core CPU può applicare una stessa istruzione a 8–16 numeri per volta (SIMD). Una GPU lancia migliaia di thread raggruppati in <i>warp</i> da 32 che eseguono insieme. In entrambi i casi la velocità viene dal fare molte moltiplicazioni identiche in parallelo, ma solo se i dati sono letti in modo contiguo.</div>
<h2>8.2 CPU</h2>
<p><code>rustico-cpu</code> ha due anime: il <b>riferimento</b> (<code>reference/</code>, scalare) e i <b>kernel ottimizzati</b> (<code>kernels/</code>) con dispatch a runtime (<code>is_x86_feature_detected!</code>). Un thread pool pinnato sui core fisici calcola gli esperti freddi: misurato, 7–8 core fisici saturano la banda e gli hyperthread peggiorano. Risultato onesto: circa il 50% della banda RAM teorica (9–10 GB/s), limitato dal calcolo, come llama.cpp.</p>
<h2>8.3 CUDA</h2>
<p><code>rustico-cuda</code> usa <code>cudarc</code>; i kernel sono file <code>.cu</code> compilati da <code>build.rs</code> (con <code>nvcc</code>, oppure a runtime con NVRTC). Elementi principali:</p>
<ul><li><b>Pool di memoria</b> con budget: niente allocazioni "a occhio", ogni byte passa dal pianificatore.</li>
<li><b>Stream ed eventi</b>: copie e calcolo si sovrappongono (il prossimo gruppo di esperti viaggia sul PCIe mentre quello attuale si calcola).</li>
<li><b>Memoria pinned</b> (bloccata in RAM) per trasferimenti DMA veloci.</li>
<li><b>Kernel fusi</b>: hyper-connections + RMSNorm + residuo in un lancio solo.</li>
<li><b>MMQ</b> per il prefill (GEMM quantizzato su tensor core), <b>flash attention</b> a tile, DeltaNet chunked.</li></ul>
<div class="box num"><span class="tag num">Misura</span> Con il kernel mmvq il decode è passato da 18.8 a 34.2 tok/s (<code>docs/bench/2026-12-10-mmvq.it.md</code>). Il baseline di llama.cpp sullo stesso hardware era 30.1 tok/s a 64k.</div>
</section>

<section class="chapter" id="c9"><h1><span>9</span>MoE offloading ibrido</h1>
<p>È il cuore del progetto: far girare un modello più grande della VRAM <i>senza</i> pagare ogni volta il trasferimento dei pesi.</p>
<h2>9.1 Il pianificatore di memoria</h2>
<p>All'avvio <code>rustico_moe::plan</code> riceve un budget (<code>--vram-budget</code>) e decide: quali pesi sono <b>residenti</b> in VRAM, quanta VRAM dare alla <b>cache degli esperti</b>, quanta alla <b>KV</b>. Il risultato si vede con <code>rustico inspect</code>.</p>
{F['budget']}
<h2>9.2 Decode: dividere il lavoro</h2>
<p>Per ogni layer MoE: la GPU calcola il router e sceglie 8 esperti. Quelli già <b>in cache VRAM</b> si calcolano sulla GPU; gli altri si calcolano sulla <b>CPU</b> leggendo direttamente dalla RAM. Le due parti vanno in parallelo e si sommano.</p>
{F['hyb']}
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>Perché non copiare l'esperto sulla GPU?</b> Un esperto pesa circa 1.9 MB; il PCIe del portatile fa ~6.5 GB/s, quindi ~0.3 ms solo di trasferimento. La CPU legge dalla RAM a ~19 GB/s e lo calcola nello stesso tempo. Per un token solo, calcolare dove i dati già si trovano batte spostarli.</div>
<h2>9.3 La cache degli esperti</h2>
<p>Gli esperti non sono usati in modo uniforme: alcuni sono "popolari". La cache in VRAM (<code>rustico-moe/src/cache.rs</code>) tiene i più frequenti con una politica <b>LFU con decadimento</b> (conta gli accessi, e i conteggi vecchi si smorzano). Le frequenze si salvano su disco e al riavvio si ricarica una cache "calda": hit rate misurato 56.6% a freddo → 87.5% con warm-up.</p>
<h2>9.4 Prefill: lo streaming</h2>
<p>Con centinaia di token in un colpo quasi tutti gli esperti servono, quindi conviene portarli sulla GPU a gruppi (16 alla volta) con <i>double buffering</i>: mentre si calcola il gruppo L, il gruppo L+1 viaggia sul PCIe. Una <b>soglia auto-calibrata</b> (<code>prefill_gpu_min_tokens</code>, 43 token sulla macchina di riferimento) decide se un batch è abbastanza grande da giustificare lo streaming.</p>
<div class="box num"><span class="tag num">Misura</span> Risultato complessivo di M4: <b>39.97 tok/s a 64k di contesto</b> con 5.7 GB di VRAM (1.37× llama.cpp), senza throttling termico.</div>
</section>

<section class="chapter" id="c10"><h1><span>10</span>KV cache, contesti lunghi e cache dei prefissi</h1>
<h2>10.1 Quanto costa la memoria del contesto</h2>
<p>Grazie ai layer DeltaNet (stato fisso) e all'attenzione con soli 2 head KV, il costo per token è di circa 20 KB in f16 (10 KB in q8_0): 64 000 token ≈ 0.65 GB. La cache può essere <b>quantizzata</b> (f16, q8_0, q4_0) con <code>--cache-type-k/-v</code> e <b>paginata</b> in blocchi da 4 token, allineati ai blocchi dell'indexer.</p>
<div class="box num"><span class="tag num">Misura</span> Decode stabile a lunghi contesti: 34.3 tok/s @4k, 38.0 @16k, 37.8 @32k, <b>37.5 @64k</b>; test "ago nel pagliaio" 9/9 a 16k, 32k, 64k (<code>docs/bench/2026-12-10-long-context.it.md</code>).</div>
<h2>10.2 Prefix cache a livelli</h2>
<p>Se due richieste iniziano con lo stesso testo (un system prompt, un documento), il lavoro del prefill si può riusare. Il crate <code>rustico-kv</code> indicizza i blocchi di token con una <b>catena di hash</b>; trovato il prefisso più lungo già calcolato si salta quella parte.</p>
{F['kv']}
<p>Per i layer ricorrenti c'è una sottigliezza: lo stato DeltaNet non si può "tagliare" a metà come la KV, quindi si salva un <b>checkpoint</b> dello stato a ogni confine di blocco, e il riuso è possibile solo lì.</p>
<h2>10.3 Il caso Engram</h2>
<p>Le righe Engram più usate finiscono in una cache LRU in RAM; le statistiche si salvano per scaldarla al riavvio. Gli indici sono noti appena il token è scelto, quindi in linea di principio la lettura da disco può partire in anticipo e sovrapporsi al calcolo dei primi layer (è l'idea di progetto; il guadagno reale va guardato nei benchmark di M6).</p>
</section>
'''
