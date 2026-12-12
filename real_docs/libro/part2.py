from svg import *

def figs():
    F = {}
    b = ''
    segs = [('Header','"GGUF" · versione\nn° tensori · n° chiavi',150,'b3'),('Metadati (chiave → valore)','architettura, n° layer, dimensioni,\nvocabolario, merge BPE, template',230,'b2'),('Indice dei tensori','nome · forme · tipo\nquantizzato · offset',170,'b1'),('Dati dei tensori','byte dei pesi, allineati (mmap)',150,'b4')]
    x = 10
    for n,s,w,c in segs:
        b += box(x,30,w-6,70,n,c,12,None) if '\n' not in s else box(x,30,w-6,70,n+'\n'+s.split('\n')[0],c,11)+text(x+(w-6)/2,100-8,s.split('\n')[1],10,'middle','sub')
        x += w
    b += text(380,130,'un file solo, letto con mmap: il sistema operativo carica le pagine solo quando servono',11,'middle','sub')
    F['gguf'] = cap(svg(720,145,b),'Figura 5 — Struttura di un file GGUF.')
    # Q8_0 block
    b = box(10,30,90,50,'scala d','b3',13,'f16 · 2 B')
    for i in range(8):
        b += box(100+i*68,30,66,50,f'q{i*4}…q{i*4+3}','b1',11,'4 × int8')
    b += text(100,100,'32 valori da 1 byte → 32 B',11,'start','sub')
    b += text(360,125,'valore ricostruito = d × q   →   34 byte per 32 pesi = 8.5 bit per peso',12,'middle')
    F['q8'] = cap(svg(660,145,b),'Figura 6 — Un blocco Q8_0: una scala condivisa e 32 interi a 8 bit.')
    # bits per weight bars
    data = [('F32',32),('BF16 / F16',16),('Q8_0',8.5),('Q6_K',6.56),('Q4_K',4.5),('IQ4_XS',4.25),('IQ3_S',3.44),('IQ3_XXS',3.06),('IQ2_S',2.5),('IQ1_M',1.75)]
    b = ''
    for i,(n,v) in enumerate(data):
        y = 10+i*26
        b += text(95,y+15,n,12,'end')+f'<rect x="105" y="{y}" width="{v*17}" height="20" rx="3" class="b2"/>'+text(112+v*17,y+15,f'{v} bit/peso',11,'start','sub')
    F['bpw'] = cap(svg(700,280,b),'Figura 7 — Quanto occupa un peso nei formati usati dal modello (bit per peso).')
    # model layout
    b = ''
    for g in range(10):
        x = 10 + g*69
        b += f'<rect x="{x}" y="30" width="64" height="150" rx="5" class="b6"/>'
        for j in range(3):
            b += f'<rect x="{x+4}" y="{34+j*30}" width="56" height="26" rx="4" class="b1"/>'+text(x+32,{0:51,1:81,2:111}[j],'DeltaNet',9.5,'middle')
        b += f'<rect x="{x+4}" y="124" width="56" height="26" rx="4" class="b4"/>'+text(x+32,141,'Sparse Attn',9.5,'middle')
        b += text(x+32,168,'+ MoE',9,'middle','sub')
    b += text(350,20,'10 gruppi × (3 × Gated DeltaNet → MoE, poi 1 × Sparse Attention → MoE) = 40 layer',12,'middle',bold=True)
    b += text(350,200,'Engram si inserisce al layer 2 · ogni layer usa hyper-connections (4 rami residui)',11,'middle','sub')
    F['layers40'] = cap(svg(700,215,b),'Figura 8 — Come sono impilati i 40 layer di Qwen4-35B-A3B.')
    # MoE routing
    b = box(10,80,90,50,'Token','b3',13)+box(140,80,100,50,'Router','b4',13,'256 punteggi')+arrow(100,105,140,105)
    for i in range(8):
        b += box(300,10+i*0+ (i*20),0,0,'','b1') if False else ''
    ex = [('E17',True),('E42',False),('E103',True),('E200',False),('E7',True),('E250',False),('E64',True),('E9',True)]
    for i,(n,on) in enumerate(ex):
        y=10+i*30
        b += f'<rect x="320" y="{y}" width="70" height="24" rx="4" class="{"b2" if on else "b0"}"/>'+text(355,y+16,n,11,'middle')
        if on: b += arrow(240,105,320,y+12)
    b += text(355,260,'… 256 esperti, ne lavorano 8',11,'middle','sub')
    b += box(430,80,90,50,'Somma\npesata','b3',12)+arrow(390,105,430,105)+box(560,80,100,50,'Esperto\ncondiviso','b2',12)+arrow(520,105,560,105,'+',dash=True)
    F['moe'] = cap(svg(680,275,b),'Figura 9 — Mixture of Experts: il router sceglie 8 esperti su 256 per ogni token (più uno condiviso sempre attivo).')
    return F

def html(F):
    return f'''
<section class="chapter" id="c4"><h1><span>4</span>GGUF e quantizzazione</h1>
<h2>4.1 Il file del modello</h2>
<p>Il modello è distribuito come file <b>GGUF</b>, il formato di llama.cpp. È un contenitore autosufficiente: dentro ci sono sia i numeri (i pesi) sia tutto ciò che serve per interpretarli (numero di layer, vocabolario, regole del tokenizer, template di chat).</p>
{F['gguf']}
<p>Il crate <code>rustico-gguf</code> legge l'header e l'indice e poi <b>mappa il file in memoria</b> (<code>mmap</code>): non copia nulla, il kernel del sistema operativo porta in RAM le pagine solo quando qualcuno le tocca. È ciò che permette di aprire un file da 35 GB con 32 GB di RAM.</p>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-gguf/src/</code> (parser, valori tipizzati, gestione dei file spezzati in più parti). Il modello di riferimento è diviso in due file: il primo (15.5 GB) contiene i pesi, il secondo (21.7 GB) solo la tabella Engram.</div>
<p><b>Regola importante:</b> nessun iperparametro è scritto a mano nel codice. Numero di layer, di esperti, dimensioni, tutto si legge dai metadati (<code>ModelConfig</code>). Cambiando file, il motore si adatta.</p>
<h2>4.2 Perché quantizzare</h2>
<p>Un peso in precisione piena occupa 32 bit. Ma dato che il decode è limitato dalla banda (§2.3), ridurre i byte letti accelera direttamente. La <b>quantizzazione</b> sostituisce i numeri decimali con interi piccoli più una <i>scala</i> condivisa da un piccolo gruppo di pesi. Si perde un po' di precisione, spesso di pochissimo effetto sul risultato.</p>
{F['q8']}
{F['bpw']}
<div class="box teoria"><span class="tag teoria">Teoria</span> <b>Famiglie di formati.</b> <b>Q8_0</b>: il più semplice (blocchi da 32). <b>K-quants</b> (Q4_K, Q5_K, Q6_K): super-blocchi da 256 pesi con sotto-blocchi che hanno ciascuno scala e minimo, a loro volta quantizzati. <b>IQ</b> (IQ4_XS, IQ3_S, IQ2_XXS, IQ1_M…): usano <i>codebook</i>: invece di memorizzare i valori, memorizzano l'indice di un gruppo di 4 o 8 valori in una tabella fissa, più i segni. Sono i più compatti ma richiedono tabelle di lookup durante il calcolo.</div>
<p>Il quant di riferimento, <b>GSQ-RCO-IQ3_XXS</b>, è <i>misto</i>: ogni tensore ha il suo tipo (esperti in IQ1_M…IQ3_S, parti sensibili in Q8_0 o BF16). Costo misurato in qualità: +1.85% di perplexity contro la versione quasi non compressa.</p>
<div class="box codice"><span class="tag codice">Nel codice</span> <code>crates/rustico-quant/src/lib.rs</code> contiene la dequantizzazione scalare di riferimento, portata da ggml. È la "verità" contro cui si confrontano i kernel veloci di CPU, CUDA e Vulkan. Il <b>layout dei blocchi è identico a GGUF</b>: nessun riordino nascosto.</div>

</section>

<section class="chapter" id="c5"><h1><span>5</span>Il tokenizer</h1>
<p>Prima del modello c'è il <b>tokenizer</b> (<code>rustico-tokenizer</code>). Usa <b>BPE byte-level</b> (Byte Pair Encoding): parte dai singoli byte del testo e fonde ripetutamente le coppie più frequenti secondo una lista ordinata di regole (<i>merges</i>) letta dal GGUF. Così ogni testo, anche emoji o lingue rare, è rappresentabile, e le parole comuni diventano un solo token.</p>
<table class="t"><tr><th>Passo</th><th>Esempio</th></tr>
<tr><td>1. Taglia i token speciali</td><td><code>&lt;|im_start|&gt;</code> resta intero</td></tr>
<tr><td>2. Pre-tokenizza in parole</td><td>"Ciao mondo" → "Ciao", " mondo"</td></tr>
<tr><td>3. Byte → caratteri stampabili</td><td>mappatura GPT-2</td></tr>
<tr><td>4. Fusioni per rango</td><td>"C","i","a","o" → "Ciao"</td></tr></table>
<p>Sopra il tokenizer c'è il <b>template di chat</b> (<code>minijinja</code>): trasforma una conversazione in testo con i marcatori che il modello ha visto in addestramento (<code>&lt;|im_start|&gt;user …</code>). Il template è anch'esso nel GGUF.</p>
</section>

<section class="chapter" id="c6"><h1><span>6</span>Il modello Qwen4: i blocchi</h1>
<p>Qwen4-35B-A3B non è un trasformatore "classico": combina cinque idee. Capirle è il cuore del libro, perché il codice ha un modulo per ciascuna.</p>
{F['layers40']}
<h2>6.1 Gated DeltaNet: attenzione con memoria fissa (30 layer)</h2>
<p>L'attenzione standard guarda tutti i token passati: costo e memoria crescono col contesto. <b>DeltaNet</b> è una <i>attenzione lineare</i>: invece di conservare tutte le chiavi e i valori, mantiene una <b>matrice di stato</b> <code>S</code> di dimensione fissa (qui 128×128 per ogni head, in f32) che "riassume" il passato. A ogni token la matrice si aggiorna:</p>
<pre><code>S ← α · S  +  β · (v − S·k) · kᵀ        # regola del delta: correggi ciò che S prevede male
o  = S · q                              # l'uscita legge lo stato con la query</code></pre>
<p>Sono operazioni piccole e sequenziali (token dopo token), ma con costo costante. In più c'è una piccola <i>convoluzione</i> causale (kernel di 4 token) davanti. Nel prefill, ADR-003 descrive una versione <b>a blocchi</b> (chunked) che elabora molti token insieme.</p>
<div class="box codice"><span class="tag codice">Nel codice</span> riferimento: <code>crates/rustico-cpu/src/reference/</code> (DeltaNet scalare); CUDA: <code>crates/rustico-cuda/kernels/</code>; Vulkan: shader <code>dn_conv, dn_l2, dn_delta, dn_gate</code> in <code>crates/rustico-vulkan/shaders/</code>.</div>
<h2>6.2 Sparse Attention con indexer (10 layer)</h2>
<p>Ogni quarto layer usa l'attenzione vera, ma <b>sparsa</b>: un piccolo <i>indexer</i> tiene versioni compresse delle chiavi (1 ogni 4 token), assegna un punteggio ai blocchi di 4 token e ne seleziona al massimo 2048 token. L'attenzione piena si calcola solo su quelli. Conseguenza fondamentale: <b>il costo di un decode non cresce con il contesto</b>; con 64 000 token si legge quasi quanto con 4 000. Il problema dei contesti lunghi diventa solo dove tenere la KV (capitolo 10). In più la KV è minuscola: 2 head di chiavi/valori da 256, circa 20 KB per token.</p>
<h2>6.3 Mixture of Experts</h2>
{F['moe']}
<p>Ogni esperto è una FFN "SwiGLU": <code>down( silu(gate·x) × (up·x) )</code>, con matrici 2048→512→2048. Il <b>router</b> calcola 256 punteggi, applica softmax, prende i migliori 8 e ne normalizza i pesi; l'uscita è la somma pesata più quella dell'esperto condiviso (che lavora per ogni token, con un cancello sigmoide). Dato che 8 su 256 sono pochi, ogni token legge solo ~3% degli esperti: ecco perché un modello da 35B costa come uno da 3B.</p>
<h2>6.4 Hyper-connections</h2>
<p>Nei trasformatori normali ogni layer <i>aggiunge</i> il proprio risultato a un unico flusso (connessione residua). Qui i flussi sono <b>4</b>: prima di ogni blocco, una piccola rete a basso rango (bottleneck 256) combina i 4 rami in un ingresso; dopo, ridistribuisce l'uscita sui 4 rami con pesi appresi. Le attivazioni sono quindi ×4, con piccole matrici in più.</p>
<h2>6.5 Engram: una memoria di n-grammi</h2>
<p>Al layer 2 il modello consulta una <b>tabella enorme</b> (20 miliardi di parametri, 10 milioni di righe): si calcola un <i>hash</i> degli ultimi 2 e 3 token, si leggono le righe corrispondenti (8 "head" per n-gramma) e il risultato, filtrato da un cancello e da una convoluzione, si somma al flusso. È un <i>lookup</i>, non un calcolo: servono poche righe per token, quindi la tabella può stare su disco.</p>
<h2>6.6 MTP</h2>
<p>Un layer extra (full attention + MoE) addestrato a predire <i>più di un</i> token in avanti. Serve come "bozza" per il speculative decoding (capitolo 12).</p>
<div class="box note"><b>Riepilogo del layer.</b> hyper-connections (mix) → norma → [DeltaNet o Sparse Attention] → hyper-connections (combina) → norma → MoE. Engram si inserisce una volta sola. Il grafo di produzione è in <code>crates/rustico-model/src/qwen4exp/graph.rs</code>: chiama blocchi, non singoli kernel.</div>
</section>
'''
