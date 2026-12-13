from svg import *

def figs():
    F = {}
    b = ''
    segs = [('Header','"GGUF" · version\n# tensors · # keys',150,'b3'),('Metadata (key → value)','architecture, # layers, sizes,\nvocabulary, BPE merges, template',230,'b2'),('Tensor index','name · shapes · quantized\ntype · offset',170,'b1'),('Tensor data','weight bytes, aligned (mmap)',150,'b4')]
    x = 10
    for n,s,w,c in segs:
        b += box(x,30,w-6,70,n,c,12,None) if '\n' not in s else box(x,30,w-6,70,n+'\n'+s.split('\n')[0],c,11)+text(x+(w-6)/2,100-8,s.split('\n')[1],10,'middle','sub')
        x += w
    b += text(380,130,'a single file, read with mmap: the operating system loads pages only when they are needed',11,'middle','sub')
    F['gguf'] = cap(svg(720,145,b),'Figure 5 — Structure of a GGUF file.')
    # Q8_0 block
    b = box(10,30,90,50,'scale d','b3',13,'f16 · 2 B')
    for i in range(8):
        b += box(100+i*68,30,66,50,f'q{i*4}…q{i*4+3}','b1',11,'4 × int8')
    b += text(100,100,'32 values of 1 byte → 32 B',11,'start','sub')
    b += text(360,125,'reconstructed value = d × q   →   34 bytes for 32 weights = 8.5 bits per weight',12,'middle')
    F['q8'] = cap(svg(660,145,b),'Figure 6 — A Q8_0 block: one shared scale and 32 8-bit integers.')
    # bits per weight bars
    data = [('F32',32),('BF16 / F16',16),('Q8_0',8.5),('Q6_K',6.56),('Q4_K',4.5),('IQ4_XS',4.25),('IQ3_S',3.44),('IQ3_XXS',3.06),('IQ2_S',2.5),('IQ1_M',1.75)]
    b = ''
    for i,(n,v) in enumerate(data):
        y = 10+i*26
        b += text(95,y+15,n,12,'end')+f'<rect x="105" y="{y}" width="{v*17}" height="20" rx="3" class="b2"/>'+text(112+v*17,y+15,f'{v} bit/weight',11,'start','sub')
    F['bpw'] = cap(svg(700,280,b),'Figure 7 — How much one weight takes in the formats used by the model (bits per weight).')
    # model layout
    b = ''
    for g in range(10):
        x = 10 + g*69
        b += f'<rect x="{x}" y="30" width="64" height="150" rx="5" class="b6"/>'
        for j in range(3):
            b += f'<rect x="{x+4}" y="{34+j*30}" width="56" height="26" rx="4" class="b1"/>'+text(x+32,{0:51,1:81,2:111}[j],'DeltaNet',9.5,'middle')
        b += f'<rect x="{x+4}" y="124" width="56" height="26" rx="4" class="b4"/>'+text(x+32,141,'Sparse Attn',9.5,'middle')
        b += text(x+32,168,'+ MoE',9,'middle','sub')
    b += text(350,20,'10 groups × (3 × Gated DeltaNet → MoE, then 1 × Sparse Attention → MoE) = 40 layers',12,'middle',bold=True)
    b += text(350,200,'Engram is inserted at layer 2 · every layer uses hyper-connections (4 residual streams)',11,'middle','sub')
    F['layers40'] = cap(svg(700,215,b),'Figure 8 — How the 40 layers of Qwen4-35B-A3B are stacked.')
    # MoE routing
    b = box(10,80,90,50,'Token','b3',13)+box(140,80,100,50,'Router','b4',13,'256 scores')+arrow(100,105,140,105)
    ex = [('E17',True),('E42',False),('E103',True),('E200',False),('E7',True),('E250',False),('E64',True),('E9',True)]
    for i,(n,on) in enumerate(ex):
        y=10+i*30
        b += f'<rect x="320" y="{y}" width="70" height="24" rx="4" class="{"b2" if on else "b0"}"/>'+text(355,y+16,n,11,'middle')
        if on: b += arrow(240,105,320,y+12)
    b += text(355,260,'… 256 experts, 8 of them work',11,'middle','sub')
    b += box(430,80,90,50,'Weighted\nsum','b3',12)+arrow(390,105,430,105)+box(560,80,100,50,'Shared\nexpert','b2',12)+arrow(520,105,560,105,'+',dash=True)
    F['moe'] = cap(svg(680,275,b),'Figure 9 — Mixture of Experts: the router picks 8 experts out of 256 for each token (plus one shared, always active).')
    return F

def html(F):
    return f'''
<section class="chapter" id="c4"><h1><span>4</span>GGUF and quantization</h1>
<h2>4.1 The model file</h2>
<p>The model is distributed as a <b>GGUF</b> file, llama.cpp's format. It is a self-contained container: inside are both the numbers (the weights) and everything needed to interpret them (number of layers, vocabulary, tokenizer rules, chat template).</p>
{F['gguf']}
<p>The <code>rustico-gguf</code> crate reads the header and the index and then <b>maps the file into memory</b> (<code>mmap</code>): it copies nothing, the operating system's kernel brings pages into RAM only when someone touches them. This is what makes it possible to open a 35 GB file with 32 GB of RAM.</p>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-gguf/src/</code> (parser, typed values, handling of files split into several parts). The reference model is split into two files: the first (15.5 GB) holds the weights, the second (21.7 GB) only the Engram table.</div>
<p><b>Important rule:</b> no hyperparameter is hard-coded. Number of layers, of experts, sizes, everything is read from the metadata (<code>ModelConfig</code>). Change the file and the engine adapts.</p>
<h2>4.2 Why quantize</h2>
<p>A full-precision weight takes 32 bits. But since decode is bandwidth-bound (§2.3), reducing the bytes read speeds things up directly. <b>Quantization</b> replaces decimal numbers with small integers plus a <i>scale</i> shared by a small group of weights. A little precision is lost, often with very little effect on the result.</p>
{F['q8']}
{F['bpw']}
<div class="box teoria"><span class="tag teoria">Theory</span> <b>Format families.</b> <b>Q8_0</b>: the simplest (blocks of 32). <b>K-quants</b> (Q4_K, Q5_K, Q6_K): super-blocks of 256 weights with sub-blocks that each have a scale and a minimum, themselves quantized. <b>IQ</b> (IQ4_XS, IQ3_S, IQ2_XXS, IQ1_M…): they use <i>codebooks</i>: instead of storing the values, they store the index of a group of 4 or 8 values in a fixed table, plus the signs. They are the most compact but need lookup tables during computation.</div>
<p>The reference quant, <b>GSQ-RCO-IQ3_XXS</b>, is <i>mixed</i>: each tensor has its own type (experts in IQ1_M…IQ3_S, sensitive parts in Q8_0 or BF16). Measured cost in quality: +1.85% perplexity against the nearly uncompressed version.</p>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-quant/src/lib.rs</code> contains the scalar reference dequantization, ported from ggml. It is the "truth" against which the fast CPU, CUDA and Vulkan kernels are compared. The <b>block layout is identical to GGUF</b>: no hidden reordering.</div>

</section>

<section class="chapter" id="c5"><h1><span>5</span>The tokenizer</h1>
<p>Before the model there is the <b>tokenizer</b> (<code>rustico-tokenizer</code>). It uses <b>byte-level BPE</b> (Byte Pair Encoding): it starts from the individual bytes of the text and repeatedly merges the most frequent pairs according to an ordered list of rules (<i>merges</i>) read from the GGUF. This way any text, even emoji or rare languages, can be represented, and common words become a single token.</p>
<table class="t"><tr><th>Step</th><th>Example</th></tr>
<tr><td>1. Cut out special tokens</td><td><code>&lt;|im_start|&gt;</code> stays whole</td></tr>
<tr><td>2. Pre-tokenize into words</td><td>"Hello world" → "Hello", " world"</td></tr>
<tr><td>3. Bytes → printable characters</td><td>GPT-2 mapping</td></tr>
<tr><td>4. Merges by rank</td><td>"H","e","l","l","o" → "Hello"</td></tr></table>
<p>On top of the tokenizer sits the <b>chat template</b> (<code>minijinja</code>): it turns a conversation into text with the markers the model saw during training (<code>&lt;|im_start|&gt;user …</code>). The template is also in the GGUF.</p>
</section>

<section class="chapter" id="c6"><h1><span>6</span>The Qwen4 model: the blocks</h1>
<p>Qwen4-35B-A3B is not a "classic" transformer: it combines five ideas. Understanding them is the heart of the book, because the code has a module for each.</p>
{F['layers40']}
<h2>6.1 Gated DeltaNet: attention with fixed memory (30 layers)</h2>
<p>Standard attention looks at all past tokens: cost and memory grow with the context. <b>DeltaNet</b> is a <i>linear attention</i>: instead of keeping all keys and values, it maintains a <b>state matrix</b> <code>S</code> of fixed size (here 128×128 per head, in f32) that "summarizes" the past. At each token the matrix is updated:</p>
<pre><code>S ← α · S  +  β · (v − S·k) · kᵀ        # delta rule: correct what S predicts badly
o  = S · q                              # the output reads the state with the query</code></pre>
<p>These are small, sequential operations (token after token), but with constant cost. In front there is also a small causal <i>convolution</i> (kernel of 4 tokens). In prefill, ADR-003 describes a <b>chunked</b> version that processes many tokens together.</p>
<div class="box codice"><span class="tag codice">In the code</span> reference: <code>crates/rustico-cpu/src/reference/</code> (scalar DeltaNet); CUDA: <code>crates/rustico-cuda/kernels/</code>; Vulkan: shaders <code>dn_conv, dn_l2, dn_delta, dn_gate</code> in <code>crates/rustico-vulkan/shaders/</code>.</div>
<h2>6.2 Sparse Attention with an indexer (10 layers)</h2>
<p>Every fourth layer uses real attention, but <b>sparse</b>: a small <i>indexer</i> keeps compressed versions of the keys (1 every 4 tokens), assigns a score to blocks of 4 tokens and selects at most 2048 tokens. Full attention is computed only on those. Crucial consequence: <b>the cost of a decode does not grow with the context</b>; with 64,000 tokens you read almost as much as with 4,000. The long-context problem becomes just where to keep the KV (chapter 10). On top of that the KV is tiny: 2 heads of keys/values of 256, about 20 KB per token.</p>
<h2>6.3 Mixture of Experts</h2>
{F['moe']}
<p>Each expert is a "SwiGLU" FFN: <code>down( silu(gate·x) × (up·x) )</code>, with 2048→512→2048 matrices. The <b>router</b> computes 256 scores, applies softmax, takes the best 8 and normalizes their weights; the output is the weighted sum plus that of the shared expert (which works for every token, with a sigmoid gate). Since 8 out of 256 is few, each token reads only ~3% of the experts: that is why a 35B model costs as much as a 3B one.</p>
<h2>6.4 Hyper-connections</h2>
<p>In normal transformers each layer <i>adds</i> its result to a single stream (residual connection). Here the streams are <b>4</b>: before each block, a small low-rank network (bottleneck 256) combines the 4 branches into an input; afterwards, it redistributes the output over the 4 branches with learned weights. The activations are therefore ×4, with small extra matrices.</p>
<h2>6.5 Engram: an n-gram memory</h2>
<p>At layer 2 the model consults a <b>huge table</b> (20 billion parameters, 10 million rows): a <i>hash</i> of the last 2 and 3 tokens is computed, the corresponding rows are read (8 "heads" per n-gram) and the result, filtered by a gate and a convolution, is added to the stream. It is a <i>lookup</i>, not a computation: only a few rows are needed per token, so the table can live on disk.</p>
<h2>6.6 MTP</h2>
<p>An extra layer (full attention + MoE) trained to predict <i>more than one</i> token ahead. It serves as a "draft" for speculative decoding (chapter 12).</p>
<div class="box note"><b>Layer summary.</b> hyper-connections (mix) → norm → [DeltaNet or Sparse Attention] → hyper-connections (combine) → norm → MoE. Engram is inserted just once. The production graph is in <code>crates/rustico-model/src/qwen4exp/graph.rs</code>: it calls blocks, not individual kernels.</div>
</section>
'''
