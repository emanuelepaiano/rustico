from svg import *

def figs():
    F = {}
    # 1. LLM pipeline
    b = ''
    xs = [10, 135, 260, 385, 510, 635]
    labs = [('Text','"Hello world"'),('Tokens','[ 41, 903 ]'),('Embedding','2048-wide vectors'),('N blocks','attention + FFN'),('Logits','one score\nper word'),('Next\ntoken','sampled')]
    for i,(x,(a,s)) in enumerate(zip(xs,labs)):
        b += box(x,40,110,60,a,'b2' if i in (3,) else 'b1',13,s.split('\n')[0] if '\n' not in a else None)
        if i: b += arrow(xs[i-1]+110,70,x,70)
    b += arrow(690,100,690,140,'', dash=True) + arrow(690,140,65,140,'', dash=True) + arrow(65,140,65,100,'', dash=True)
    b += text(380,158,'the chosen token is appended and the loop restarts (autoregressive generation)',11,'middle','sub')
    F['llm'] = cap(svg(760,175,b),'Figure 1 — The loop of a language model: from text to the next token.')
    # 2. memory hierarchy
    b = ''
    rows = [('Registers / GPU cache','~ TB/s','a few MB','b3'),('GPU VRAM','~360 GB/s (RTX 3060)','6 GB','b2'),('System RAM','~19 GB/s measured','38 GB','b1'),('PCIe (RAM ↔ GPU)','~6.5 GB/s','—','b4'),('NVMe disk','~ 3 GB/s','hundreds of GB','b5')]
    for i,(n,bw,sz,c) in enumerate(rows):
        w = 640 - i*95
        b += f'<rect x="{20+ (640-w)/2}" y="{15+i*52}" width="{w}" height="44" rx="6" class="{c}"/>'
        b += text(340,15+i*52+19,n,13,'middle',bold=True)+text(340,15+i*52+36,f'bandwidth {bw} · capacity {sz}',11,'middle','sub')
    b += text(690,35,'faster',11,'end','sub')+text(690,265,'slower, bigger',11,'end','sub')
    F['mem'] = cap(svg(700,285,b),'Figure 2 — The memory hierarchy of the reference machine. The whole project lives on these ratios.')
    # 3. crate layers
    b = ''
    L = [('Interfaces','rustico-cli  ·  rustico-server (HTTP, dashboard, router)','b4'),
         ('Engine','rustico-engine: scheduler, sampler, sessions, speculative (rustico-spec)','b3'),
         ('Model and memory','rustico-model (graph)  ·  rustico-moe (experts)  ·  rustico-kv (cache)','b2'),
         ('Contract','rustico-backend: the Backend trait','b5'),
         ('Compute','rustico-cpu  ·  rustico-cuda  ·  rustico-vulkan','b1'),
         ('Data','rustico-gguf  ·  rustico-quant  ·  rustico-tokenizer  ·  rustico-vision','b6')]
    for i,(t,s,c) in enumerate(L):
        b += box(20,10+i*56,680,46,t,c,13,s)
        if i: b += arrow(360,10+i*56,360,10+i*56-10)
    F['layers'] = cap(svg(720,350,b),'Figure 3 — The project layers: each layer only knows the ones below it.')
    # 4. request flow
    b = ''
    steps = [('Client','POST /v1/chat/completions'),('Server','chat template, tokenizer'),('Scheduler','slots, queue, chunked prefill'),('Model','40 layers × blocks'),('Backend','CPU / CUDA / Vulkan'),('Sampler','token choice')]
    for i,(a,s) in enumerate(steps):
        x = 10 + (i%3)*240; y = 20 + (i//3)*100
        b += box(x,y,200,60,a,'b1' if i not in (3,4) else 'b2',13,s)
    b += arrow(210,50,250,50)+arrow(450,50,490,50)+arrow(590,80,590,120)+arrow(490,150,450,150)+arrow(250,150,210,150)
    b += text(360,225,'the token goes back to the client as an SSE stream and re-enters the scheduler for the next step',11,'middle','sub')
    F['flow'] = cap(svg(740,240,b),'Figure 4 — The journey of a request, from the client to the token.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c1"><h1><span>1</span>Before we start</h1>
<p class="lead">This book walks you through <b>rustico</b>: an inference engine for language models written in Rust. You do not need to know machine learning: every idea is introduced when it is needed, with a diagram, and then we point to <i>where</i> it lives in the code.</p>
<h2>1.1 What rustico is, in one sentence</h2>
<p>It is a program that takes an already trained language model (a file of tens of gigabytes) and <b>runs</b> it to generate text, on an ordinary computer with a graphics card of only 6 GB. It trains nothing: it does <i>inference</i>.</p>
<div class="box why"><b>Why not just use an existing program?</b> Programs like llama.cpp exist and are excellent. rustico was born for two reasons: to run <i>better</i> a very specific and unusual model (Qwen4-35B-A3B) with limited memory, and to <i>understand</i> every piece by building it. The project is also a good textbook: every block is written twice (a slow, simple version and a fast one) and compared numerically.</div>
<h2>1.2 How to use this book</h2>
<ul>
<li><b>Chapters 2–3</b>: the minimal theory (what an LLM is, why memory is the problem) and the project map.</li>
<li><b>Chapters 4–6</b>: the data and the model: GGUF files, quantization, the tokenizer, the Qwen4 blocks.</li>
<li><b>Chapters 7–10</b>: the contract between graph and backend, the compute engines (CPU, CUDA), memory management (experts, KV, caches).</li>
<li><b>Chapters 11–13</b>: the high level: scheduler, speculative decoding, server and router.</li>
<li><b>Chapter 14</b>: the Vulkan backend, the most recent work, told in detail.</li>
<li><b>Chapters 15–16</b>: the working method, the results, a reading path through the code and a glossary.</li>
</ul>
<p>In the boxes you will find three kinds of notes: <span class="tag teoria">Theory</span> a general concept, <span class="tag codice">In the code</span> a file or function to open, <span class="tag num">Measurement</span> a number taken from the benchmarks saved in <code>docs/bench/</code>.</p>
<div class="box note"><b>Honesty about numbers.</b> All performance numbers come from the reference machine (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB of RAM) and from an Intel Arc Pro B60 for the Vulkan backend. Where something was not measured or is not finished, the book says so.</div>
</section>

<section class="chapter" id="c2"><h1><span>2</span>Minimal theory: how an LLM generates text</h1>
<h2>2.1 From text to numbers</h2>
<p>A computer does not read letters: it reads numbers. The first step is to split the text into <b>tokens</b>, word pieces (sometimes a whole word, sometimes three letters, sometimes a single byte). Each token has a number in a <i>vocabulary</i> (Qwen4 has 248,320 of them). Then each number is replaced by a vector of decimal numbers, the <b>embedding</b> (2048 numbers per token in this model): it is the "meaning" representation the model has learned.</p>
{F['llm']}
<h2>2.2 Layers of transformation</h2>
<p>Each token's vector goes through a stack of <b>layers</b> (40 here). Each layer does two things, both sums of products between numbers:</p>
<ol><li><b>Mixes information between tokens</b> (attention): to understand "it" in "the apple is red, it is ripe", the layer looks at the previous tokens.</li>
<li><b>Processes each token on its own</b> (feed-forward network, FFN): two or three large matrix multiplications with a non-linearity in between.</li></ol>
<p>At the end one last multiplication (the <i>head</i>, <code>lm_head</code>) produces a score, called a <b>logit</b>, for each of the 248,320 possible tokens. A <b>sampling</b> step chooses the next one: the highest (<i>greedy</i>) or one drawn at random in a weighted way (temperature, top-k, top-p).</p>
<div class="box teoria"><span class="tag teoria">Theory</span> <b>Matrix times vector.</b> Almost all of an LLM's time often goes into a single operation: <code>y = W · x</code>, where <code>W</code> is a matrix of weights (millions of numbers) and <code>x</code> a vector. Each element of <code>y</code> is the dot product of a row of <code>W</code> with <code>x</code>. In the code it is called <b>matvec</b> (matrix-vector) when there is a single token and <b>matmul/GEMM</b> when there are many together.</div>
<h2>2.3 Prefill and decode: two ways of working</h2>
<p>When you write a 500-token prompt the model must first "read" it: this is the <b>prefill</b>. All 500 tokens are processed together, so the weight matrices are read <i>once</i> and used 500 times: the work is limited by compute power. Then the <b>decode</b> begins: one token at a time. Each new token requires re-reading <i>all</i> the active weights for a single multiplication: the work is limited by <b>memory bandwidth</b>, not by compute.</p>
<div class="box teoria"><span class="tag teoria">Theory</span> <b>The golden rule of decode.</b> Maximum speed ≈ memory bandwidth ÷ bytes read per token. If each token needs 1.3 GB of weights and memory reads 19 GB/s, the ceiling is about 15 tokens per second, whatever the CPU's power. The whole project is a war to <i>read fewer bytes</i> (quantization), <i>read them from faster memories</i> (VRAM cache) and <i>not read them at all</i> (inactive experts, sparse attention).</div>
<h2>2.4 The KV cache</h2>
<p>To understand token number 1000, attention needs two vectors (key <i>K</i> and value <i>V</i>) from all 999 previous ones. Recomputing them every time would be a disaster, so they are <b>stored</b>: this is the <b>KV cache</b>, which grows with the context. Managing it well (chapter 10) is what makes it possible to reach 64,000 tokens on 6 GB.</p>
</section>

<section class="chapter" id="c3"><h1><span>3</span>The problem and the project map</h1>
<h2>3.1 A model that does not fit</h2>
<p>Qwen4-35B-A3B has 35 billion parameters (plus 20 billion in a special table, Engram, and 2 for multi-token prediction). Even compressed to about 3 bits per parameter it takes tens of gigabytes, and the card has 6 GB. The way out is in the name: <b>A3B</b> = <i>3 billion active</i>. It is a <b>Mixture of Experts</b> (MoE) model: each layer has 256 "experts" (small FFNs) but for each token only 8 are used, chosen by a <i>router</i>. The other 248 stay idle in memory.</p>
{F['mem']}
<p>rustico's plan, in short: the small, always-used pieces (attention, router, KV) live in <b>VRAM</b>; the experts, huge and used sporadically, live in <b>RAM</b> and are computed by the CPU, with the most popular ones copied into a <b>VRAM cache</b>; the gigantic Engram table lives on <b>disk</b> and only a few rows are read per token.</p>
<h2>3.2 The repository structure</h2>
<table class="t"><tr><th>Folder / crate</th><th>Role</th></tr>
<tr><td><code>rustico-gguf</code></td><td>reads the model file (GGUF format) via mmap</td></tr>
<tr><td><code>rustico-quant</code></td><td>the quantized formats (Q8_0, Q4_K, IQ3_S…) and their reference dequantization</td></tr>
<tr><td><code>rustico-tokenizer</code></td><td>byte-level BPE built from the GGUF metadata</td></tr>
<tr><td><code>rustico-backend</code></td><td>the <code>Backend</code> <i>trait</i>: the contract every compute engine respects</td></tr>
<tr><td><code>rustico-cpu</code> · <code>-cuda</code> · <code>-vulkan</code></td><td>the three implementations of the contract</td></tr>
<tr><td><code>rustico-model</code></td><td>the Qwen4 graph: how the blocks compose into the 40 layers</td></tr>
<tr><td><code>rustico-moe</code></td><td>memory planner, expert cache, CPU/GPU thresholds</td></tr>
<tr><td><code>rustico-kv</code></td><td>tiered KV cache (VRAM, RAM, disk), prefix cache</td></tr>
<tr><td><code>rustico-spec</code></td><td>speculative decoding (n-gram, MTP)</td></tr>
<tr><td><code>rustico-engine</code></td><td>scheduler, sampler, sessions, metrics</td></tr>
<tr><td><code>rustico-server</code> · <code>-cli</code></td><td>HTTP API, dashboard, router · the <code>rustico</code> binary</td></tr>
<tr><td><code>rustico-vision</code></td><td>image input (the multimodal model's encoder)</td></tr>
<tr><td><code>docs/</code>, <code>MILESTONES.md</code>, <code>PROGRESS.md</code></td><td>specifications, decisions (ADR), benchmarks, work diary</td></tr></table>
{F['layers']}
<p>The rule that holds everything together: <b>no CUDA or Vulkan type outside its own crate</b>. The rest of the code only talks to the <code>Backend</code> trait. That is why the same model runs, without changing a line of the graph, on CPU, CUDA and Vulkan.</p>
<h2>3.3 The journey of a request</h2>
{F['flow']}
<div class="box codice"><span class="tag codice">In the code</span> The server is in <code>crates/rustico-server/src/api.rs</code>; the scheduler in <code>crates/rustico-engine/src/scheduler.rs</code>; the model graph in <code>crates/rustico-model/src/qwen4exp/graph.rs</code>; the command that ties it all together is <code>crates/rustico-cli/src/serve.rs</code>.</div>
<h2>3.4 The main commands</h2>
<pre><code>rustico inspect --model M.gguf --ctx 65536   # metadata, tensors, memory plan
rustico run     --model M.gguf --prompt "..." # generate from the terminal
rustico serve   --model M.gguf --port 8080    # OpenAI-compatible server + dashboard
rustico bench   --model M.gguf --pp 512 --tg 128
rustico hw                                    # CPU, CUDA GPUs and Vulkan devices</code></pre>
</section>
'''
