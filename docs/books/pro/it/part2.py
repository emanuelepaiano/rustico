from svg import *

def figs():
    F = {}
    # quant: bits per weight bars
    data = [('BF16 / F16', 16), ('Q8_0', 8.5), ('Q6_K', 6.56), ('Q4_K', 4.5), ('IQ3_S', 3.44), ('IQ3_XXS', 3.06), ('IQ2_S', 2.5), ('IQ1_M', 1.75)]
    b = ''
    for i, (n, v) in enumerate(data):
        y = 8 + i * 26
        b += text(95, y + 15, n, 12, 'end') + f'<rect x="105" y="{y}" width="{v*20}" height="20" rx="3" class="b2"/>' + text(112 + v * 20, y + 15, f'{v} bit/peso', 11, 'start', 'sub')
    F['bpw'] = cap(svg(700, 222, b), 'Figura 4 — Bit per peso dei formati più usati: la memoria letta per token scala con questo numero.')
    # memory tiers for experts
    b = ''
    T = [('VRAM', 'cache degli esperti caldi', '314 GB/s · 6 GB', 'b2'), ('RAM', 'tutti gli esperti (mmap)', '~19 GB/s · 38 GB', 'b1'), ('PCIe', 'ponte RAM ↔ GPU', '~6.3 GB/s', 'b4'), ('Disco NVMe', 'tabella Engram (lookup)', '~3 GB/s · centinaia di GB', 'b5')]
    for i, (n, s, bw, c) in enumerate(T):
        x = 10 + i * 172
        b += box(x, 30, 160, 76, n, c, 13, s) + text(x + 80, 126, bw, 10.5, 'middle', 'sub')
    b += arrow(170, 68, 182, 68, both=True) + arrow(342, 68, 354, 68, both=True) + arrow(514, 68, 526, 68, both=True)
    b += text(350, 150, 'il calcolo va dove stanno già i dati: esperti freddi sulla CPU, esperti caldi sulla GPU', 11, 'middle', 'sub')
    F['tiers'] = cap(svg(700, 165, b), 'Figura 5 — La gerarchia di memoria vista come una cache a livelli.')
    # hybrid decode per layer
    b = box(10, 56, 110, 50, 'Router\n(GPU)', 'b4', 12)
    b += box(190, 8, 190, 46, 'hit: esperti in VRAM', 'b2', 12, 'calcolati sulla GPU')
    b += box(190, 108, 190, 46, 'miss: esperti in RAM', 'b1', 12, 'calcolati sulla CPU (SIMD)')
    b += arrow(120, 81, 190, 31) + arrow(120, 81, 190, 131)
    b += box(440, 56, 130, 50, 'Somma pesata', 'b3', 12) + arrow(380, 31, 440, 70) + arrow(380, 131, 440, 92)
    F['hyb'] = cap(svg(600, 165, b), 'Figura 6 — MoE ibrido: per ogni layer, hit sulla GPU e miss sulla CPU lavorano in parallelo.')
    # request timeline
    b = text(10, 16, 'sequenza A', 12, 'start', bold=True)
    b += f'<rect x="10" y="24" width="190" height="26" rx="4" class="b1"/>' + text(105, 42, 'prefill (TTFT)', 11, 'middle')
    for i in range(10):
        b += f'<rect x="{204+i*38}" y="24" width="34" height="26" rx="4" class="b2"/>' + text(221 + i * 38, 42, 'd', 11, 'middle')
    b += text(10, 80, 'sequenza B', 12, 'start', bold=True)
    b += f'<rect x="120" y="88" width="120" height="26" rx="4" class="b1"/>' + text(180, 106, 'prefill (chunk)', 11, 'middle')
    for i in range(8):
        b += f'<rect x="{244+i*38}" y="88" width="34" height="26" rx="4" class="b3"/>' + text(261 + i * 38, 106, 'd', 11, 'middle')
    b += text(10, 142, 'ogni passo del modello = un forward con un token per sequenza in decode + un pezzo di prefill', 11, 'start', 'sub')
    F['tl'] = cap(svg(620, 155, b), 'Figura 7 — Continuous batching: le sequenze entrano e escono dallo stesso ciclo senza aspettarsi.')
    return F

HTML = '''
<section class="chapter" id="c4"><h1><span>4</span>Quantizzazione: precisione in cambio di byte</h1>
<h2>4.1 L'idea</h2>
<p>I pesi nascono in 16 o 32 bit. Poiché il decode è limitato dalla banda (§3.2), ridurre i bit per peso accelera quasi linearmente. La <b>quantizzazione</b> rappresenta i pesi con interi piccoli (8, 6, 4, 3, 2 bit) più una <i>scala</i> condivisa da un blocco di pesi vicini. Si ricostruisce al volo: <code>w ≈ scala × q</code>.</p>
@@bpw@@
<div class="box analogia"><span class="tag analogia">Analogia</span> È una compressione con perdita, come JPEG o il bitrate di un video: scegli il punto di lavoro tra dimensione e qualità. E come per l'audio, non tutte le parti si comprimono ugualmente: nei formati <i>misti</i> ogni tensore ha il suo tipo (qui gli esperti a 1.75–3.4 bit, le parti sensibili in Q8_0 o BF16).</div>
<h2>4.2 Le famiglie</h2>
<table class="t"><tr><th>Famiglia</th><th>Come funziona</th><th>Costo di calcolo</th></tr>
<tr><td>Q8_0</td><td>blocchi da 32, una scala f16, interi a 8 bit</td><td>bassissimo, quasi senza perdita</td></tr>
<tr><td>K-quants (Q4_K…Q6_K)</td><td>super-blocchi da 256 con sotto-blocchi che hanno scala e minimo, a loro volta quantizzati</td><td>basso</td></tr>
<tr><td>IQ (IQ4_XS…IQ1_M)</td><td>codebook: si memorizza l'indice di un gruppo di 4–8 valori in una tabella fissa, più i segni</td><td>più alto (lookup, gather), ma i formati più compatti</td></tr></table>
<h2>4.3 Come si misura la qualità (e perché non basta una demo)</h2>
<p>Guardare se "il testo sembra buono" non è una misura. Le metriche usate qui, tutte calcolate contro il modello poco compresso:</p>
<ul><li><b>Perplexity</b>: quanto il modello è "sorpreso" da un testo vero. Più bassa è meglio; si confronta la variazione tra quant.</li>
<li><b>KL divergence</b> media tra le distribuzioni dei token del modello compresso e di quello di riferimento: misura quanto cambia l'<i>intera distribuzione</i>, non solo il token scelto.</li>
<li><b>Accordo top-1</b>: in quanti punti i due modelli scelgono lo stesso token.</li></ul>
<div class="box num"><span class="tag num">Misura</span> Quant di riferimento IQ3_XXS (misto): perplexity +1.85% rispetto alla versione quasi non compressa, KL media 0.152, top-1 uguale nell'85% dei casi (<code>docs/bench/2026-12-09-quant-quality.it.md</code>).</div>
<div class="box note"><b>Attenzione.</b> Queste metriche misurano la <i>fedeltà</i> al modello originale, non la qualità su un tuo compito. Un quant con KL bassa può comunque rompere il tuo caso d'uso (codice, un'altra lingua, formati rigidi). Per decidere un quant per un prodotto serve una valutazione sul tuo task (cap. 8).</div>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-quant/src/lib.rs</code>: dequantizzazione scalare di riferimento; il layout dei blocchi è identico a GGUF (nessun riordino nascosto). I kernel veloci si confrontano con questo riferimento.</div>
</section>

<section class="chapter" id="c5"><h1><span>5</span>MoE e memoria: un problema di cache</h1>
<h2>5.1 Perché il modello "non entra" e perché non importa</h2>
<p>Un <b>Mixture of Experts</b> sostituisce la FFN di ogni layer con 256 FFN più piccole (gli <i>esperti</i>) e un <b>router</b> che, per ogni token, ne sceglie 8. Il modello ha 35 miliardi di parametri totali ma ne usa ~3 miliardi per token ("A3B"). Costo di calcolo di un piccolo modello, conoscenza di uno grande. Il prezzo: bisogna tenere in memoria <i>tutti</i> gli esperti, anche se per ogni token ne lavorano pochi.</p>
<div class="box analogia"><span class="tag analogia">Analogia</span> È un database con un enorme dataset ma query che toccano poche righe: il <i>working set</i> istantaneo è piccolo, il dataset non entra in RAM veloce. La soluzione classica è una cache, ed è esattamente quella di rustico.</div>
<h2>5.2 La gerarchia e la strategia</h2>
@@tiers@@
<p>Le regole di piazzamento: la parte densa e sempre usata (attenzione, router, KV) in <b>VRAM</b>; gli esperti, enormi e usati a sprazzi, in <b>RAM</b>; i più frequenti copiati in una <b>cache in VRAM</b>; la tabella Engram (lookup, poche righe per token) su <b>disco</b>. Un <b>pianificatore di memoria</b> decide all'avvio quanta VRAM dare a pesi, cache e KV rispettando un budget.</p>
<h2>5.3 Calcolare dove stanno i dati</h2>
<p>Quando un esperto non è in cache, due strade: copiarlo sulla GPU (≈1.9 MB; sul PCIe del portatile ~0.3 ms) o calcolarlo sulla CPU, dove il dato già si trova. Per un token solo la seconda strada vince: il PCIe è più lento della RAM. Per questo il decode è <b>ibrido</b>: hit sulla GPU, miss sulla CPU, nello stesso istante.</p>
@@hyb@@
<p>Per il prefill (centinaia di token insieme) quasi tutti gli esperti servono, quindi conviene lo <i>streaming</i> sulla GPU a gruppi con double buffering. Una soglia <b>auto-calibrata</b> all'avvio (43 token sulla macchina di riferimento) decide quale strada prendere.</p>
<h2>5.4 La politica di eviction: LFU con decadimento</h2>
<p>Quale esperto tenere? Il router non è uniforme: alcuni esperti sono molto più usati. Il progetto ha simulato le politiche su tracce reali del router (116 774 token, tre corpus). Risultati con 2.3 GiB di cache (circa il 20% dei byte degli esperti):</p>
<table class="t"><tr><th>Politica</th><th>Hit rate in byte</th><th>Upload per token</th></tr>
<tr><td>Statica (statistiche di altre sessioni)</td><td>47–56%</td><td>—</td></tr>
<tr><td>LRU</td><td>81–84%</td><td><b>62–71 MB</b> (≈10 ms di PCIe)</td></tr>
<tr><td>LFU con decadimento (emivita 256 token) + ammissione selettiva</td><td>78–84%</td><td><b>6–7.5 MB</b> (≈1 ms, asincrono)</td></tr></table>
<p>LRU ottiene un hit rate simile ma sposta dieci volte più dati: ogni miss viene caricato, anche se un esperto usato una volta sola sfratta uno caldo. L'<b>LFU con decadimento</b> conta la frequenza degli accessi, smorza i conteggi vecchi (per seguire i cambi di argomento) e ammette un nuovo esperto solo se il suo punteggio supera quello di chi sfratterebbe.</p>
<div class="box num"><span class="tag num">Misura</span> Sul motore reale l'hit rate in byte passa dal 56.6% (cache fredda) all'87.5% (con warm-up da statistiche persistite) e arriva al 92–95% in altre configurazioni (<code>docs/bench/2026-12-10-hybrid-moe.it.md</code>, <code>kv-64k.it.md</code>, <code>kv-ram.it.md</code>). La simulazione e la misura sono due fonti diverse: non vanno mescolate.</div>
<div class="box note"><b>Limiti noti.</b> Le tracce vengono da testo tecnico elaborato in prefill, il contesto è azzerato ogni 1 024 token, l'emivita non è ottimizzata. Con più sequenze concorrenti la località tra token consecutivi cala e le sequenze si contendono la cache: il throughput totale resta circa quello di una sola sequenza (28.8 tok/s con 1, 29.2 con 2, 27.8 con 4). Un benchmark di carico misto <i>sulla cache</i> non è ancora stato fatto.</div>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-moe/src/plan.rs</code> (pianificatore), <code>cache.rs</code> (politica), <code>tools/expert-sim</code> (simulatore), <code>docs/bench/expert-access.it.md</code> (metodo e tabelle complete).</div>
</section>

<section class="chapter" id="c6"><h1><span>6</span>Serving: scheduler, batching e prefix cache</h1>
<h2>6.1 Le metriche che contano</h2>
<table class="t"><tr><th>Sigla</th><th>Significato</th><th>Cosa la domina</th></tr>
<tr><td>TTFT</td><td>time to first token: dalla richiesta al primo token</td><td>prefill, coda, cache dei prefissi</td></tr>
<tr><td>TPOT / tok/s</td><td>tempo tra token (velocità di "scrittura")</td><td>decode, banda di memoria</td></tr>
<tr><td>Throughput</td><td>token/s totali su tutte le richieste</td><td>batching, utilizzo della GPU</td></tr>
<tr><td>Occupazione</td><td>quante sequenze simultanee entrano</td><td>KV cache, memoria</td></tr></table>
<p>Throughput e latenza sono in tensione: raggruppare più richieste aumenta il throughput ma può allungare il TPOT di ciascuna. È lo stesso trade-off di qualsiasi sistema a code.</p>
<h2>6.2 Continuous batching</h2>
<p>Un server naive esegue una richiesta alla volta, o aspetta che un batch finisca prima di iniziarne un altro. Il <b>continuous batching</b> costruisce, a ogni passo del modello, <i>un forward</i> con: un token di decode per ogni sequenza attiva più un <b>chunk di prefill</b> (es. 128 token) per chi sta ancora leggendo il prompt. Le richieste entrano e escono dal ciclo senza aspettarsi.</p>
@@tl@@
<div class="box analogia"><span class="tag analogia">Analogia</span> È un event loop con un budget di lavoro per tick. Il <i>chunked prefill</i> è il time slicing: un prompt da 30 000 token non può bloccare tutti gli altri, quindi viene lavorato a pezzi intercalati ai decode.</div>
<p>Lo scheduler gestisce anche priorità (a parità, FIFO), limite della coda (oltre, risponde subito <code>429</code>: backpressure), cancellazione (client che chiude la connessione → la richiesta si annulla e libera lo slot) e il riuso di stato quando un prompt estende ciò che lo slot contiene già.</p>
<div class="box num"><span class="tag num">Misura</span> Il batching di sequenze diverse non regala throughput in questo regime: il totale resta ~29 tok/s (1 sequenza 28.8, 2 sequenze 29.2, 4 sequenze 27.8) perché ogni sequenza porta con sé i suoi esperti e la CPU lavora in proporzione alle coppie token-esperto. Il guadagno è nella lettura condivisa dei pesi densi. Un motore su GPU grande con tutti i pesi in VRAM avrebbe un altro profilo (<code>docs/bench/2026-12-10-multi-seq.it.md</code>).</div>
<h2>6.3 La cache dei prefissi</h2>
<p>Se due richieste iniziano con lo stesso testo (system prompt, istruzioni, un documento) il lavoro di prefill è identico. Il motore indicizza i blocchi di token con una <b>catena di hash</b> (come un Merkle path: l'hash di un blocco include quello del precedente), salva la KV di ogni blocco e riusa il prefisso più lungo già calcolato.</p>
<table class="t"><tr><th>Scenario (prefisso comune di ~7 100 token)</th><th>Senza cache</th><th>Con cache</th></tr>
<tr><td>Altra coda, stesso prefisso</td><td>23.0 s</td><td><b>4.0 s</b> (6 144 token dalla cache)</td></tr>
<tr><td>Dopo il riavvio, con cache su disco compressa</td><td>26.9 s (primo avvio, cache vuota)</td><td>7.0 s</td></tr>
<tr><td>Slot salvato e ripristinato (2 740 token)</td><td>11.65 s</td><td>1.04 s (salvataggio 0.51 s, ripristino 0.31 s)</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concetto</span> <b>Perché conta nel design dell'applicazione.</b> La cache riusa un <i>prefisso</i>, non un frammento a metà. Nel prompt metti prima ciò che è stabile (istruzioni, esempi, documenti), poi ciò che cambia (la domanda dell'utente). Un RAG che inserisce il documento recuperato <i>prima</i> delle istruzioni, o una data/timestamp all'inizio del prompt, invalida la cache a ogni richiesta.</div>
<p>I layer ricorrenti (DeltaNet) hanno una sottigliezza: il loro stato non si può "tagliare" a metà come la KV, quindi si salva un <i>checkpoint</i> ai confini dei blocchi e il riuso è possibile solo lì. Per questo i blocchi hanno una granularità (qui 1 024 token).</p>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-engine/src/scheduler.rs</code> (batching, priorità, coda), <code>crates/rustico-kv/</code> (cache dei prefissi a tre livelli: VRAM, RAM, disco), <code>docs/bench/2026-12-10-scheduler.it.md</code> e <code>prefix-cache.it.md</code>.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
