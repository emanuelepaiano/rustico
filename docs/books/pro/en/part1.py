from svg import *

def figs():
    F = {}
    # 1. AI engineering stack
    b = ''
    L = [('Application','RAG · agents · tool calling · UX · evaluation (evals)','b4'),
         ('Orchestration and serving','API · routing · queues · batching · prefix cache · observability','b3'),
         ('Inference engine','scheduler · sampler · KV cache · kernels · memory management','b2'),
         ('Model','quantized weights · tokenizer · architecture (attention, MoE…)','b1'),
         ('Hardware','CPU · GPU · RAM · PCIe · disk','b0')]
    for i, (t, s, c) in enumerate(L):
        b += box(20, 10 + i * 58, 640, 48, t, c, 13, s)
    b += text(690, 34, 'product engineering', 11, 'end', 'sub') + text(690, 150, 'this book (rustico)', 11, 'end', 'sub', bold=True) + text(690, 268, 'physics', 11, 'end', 'sub')
    F['stack'] = cap(svg(700, 300, b), 'Figure 1 — The stack of an AI system: rustico lives in the two middle layers, where performance is decided.')
    # 2. autoregressive loop
    b = box(10, 40, 110, 56, 'tokens[0..n]', 'b1', 12, 'prompt')
    b += box(170, 40, 130, 56, 'forward()', 'b2', 13, 'N layers · fixed weights')
    b += box(350, 40, 110, 56, 'logits[V]', 'b3', 13, 'V = 248,320')
    b += box(510, 40, 110, 56, 'sample()', 'b4', 13, 'greedy / top-p')
    b += arrow(120, 68, 170, 68) + arrow(300, 68, 350, 68) + arrow(460, 68, 510, 68)
    b += arrow(565, 96, 565, 135, dash=True) + arrow(565, 135, 65, 135, dash=True) + arrow(65, 135, 65, 96, dash=True)
    b += text(315, 152, 'tokens.append(next)  — external state: KV cache (avoids redoing the past)', 11, 'middle', 'sub')
    F['loop'] = cap(svg(640, 168, b), 'Figure 2 — An LLM is a pure function called in a loop; the state lives outside, in the KV cache.')
    # 3. the three levers
    b = text(330, 20, 'tok/s ≤ bandwidth / bytes per token', 13, 'middle', bold=True)
    b += box(10, 40, 200, 70, '1 · Fewer bytes', 'b2', 13, 'quantization · MoE · sparse')
    b += box(230, 40, 200, 70, '2 · Faster memories', 'b1', 13, 'VRAM cache · tiered KV')
    b += box(450, 40, 200, 70, '3 · More work per byte', 'b3', 13, 'batching · speculative')
    b += text(330, 135, 'every optimization in the project falls into one of these three families', 11, 'middle', 'sub')
    F['levers'] = cap(svg(660, 150, b), 'Figure 3 — The three levers against the bandwidth bottleneck.')
    return F

HTML = '''
<section class="chapter" id="c1"><h1><span>1</span>From backend to AI engineering</h1>
<p class="lead">This book is for people who have been developing software for a few years (backend, platform, data, systems) and want to understand how language models really work in production, without going through a PhD in machine learning. The method is the same as a good design review: start from a real system, small enough to be read in full, and use it to reason about costs, bottlenecks and trade-offs.</p>
<h2>1.1 The study system: rustico</h2>
<p><b>rustico</b> is an inference engine in Rust: it loads an already trained model (Qwen4-35B-A3B, 35 billion parameters, MoE) and generates text on a laptop with a 6 GB GPU. It exposes an OpenAI-compatible API. It trains nothing. It is a good object of study because the constraint (memory) is extreme and makes every choice visible: where a byte lives, how much it costs to read, who computes it.</p>
<div class="box note"><b>What you need to know.</b> Programming, HTTP/APIs, concurrency, caching, profiling. You do not need advanced math: the few formulas that matter are written out in full. Rust helps but is not required: the book's snippets are in Python or pseudo-code, and the code references are indicative.</div>
<h2>1.2 Where inference sits in the stack</h2>
@@stack@@
<p>An <b>AI engineer</b> typically works in the upper layers: integrates a model (often through an API), builds RAG, agents, evaluations. But the problems that bite a product in production (latency, cost per token, long context, throughput under load, data privacy) are decided in the lower layers. Understanding the engine lets you pick the right model, size the hardware, read a benchmark without being fooled and talk on equal terms with whoever runs the infrastructure.</p>
<table class="t cmp"><tr><th>Role</th><th>Where the time goes</th><th>What it brings from traditional software</th></tr>
<tr><td>AI / LLM application engineer</td><td>prompts, RAG, tools, evaluations, integration</td><td>API design, testing, observability, UX</td></tr>
<tr><td>Inference / serving engineer</td><td>batching, cache, kernels, latency and cost</td><td>systems, concurrency, performance, profiling</td></tr>
<tr><td>ML engineer / researcher</td><td>training, data, architectures</td><td>math, statistics (the part this book does not cover)</td></tr></table>
<h2>1.3 How the book is organized</h2>
<ul>
<li><b>Chapters 2–4</b>: the model as an engineer sees it (function, costs, quantization). The numbers that govern everything else.</li>
<li><b>Chapters 5–7</b>: the systems: memory and cache (MoE), serving (scheduler, batching, prefix cache), speculative decoding.</li>
<li><b>Chapters 8–9</b>: verification and integration: how to prove an engine is right, how to use it as a service.</li>
<li><b>Chapters 10–11</b>: the working method and a concrete transition path, with exercises.</li>
<li><b>Chapter 12</b>: glossary and formulas to keep at hand.</li>
</ul>
<p>In the boxes: <span class="tag teoria">Concept</span> general idea, <span class="tag analogia">Analogy</span> parallel with software you already know, <span class="tag codice">In the code</span> where to look in rustico, <span class="tag num">Measurement</span> a number taken from the benchmarks in <code>docs/bench/</code>.</p>
<div class="box note"><b>Honesty about numbers.</b> All measurements come from a reference machine (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB of RAM, ~19 GB/s of measured RAM bandwidth) and, for Vulkan, from an Intel Arc Pro B60. They are laptop numbers, subject to thermal throttling: they count as orders of magnitude and as examples of method, not as a ranking.</div>
</section>

<section class="chapter" id="c2"><h1><span>2</span>An LLM seen by an engineer</h1>
<h2>2.1 A pure function in a loop</h2>
<p>Forget the "brain" metaphor. For someone who writes software, a language model is a <b>pure, deterministic function</b>: given the input tokens and the weights (constants), it returns a score for every token in the vocabulary. Everything else is a loop around this function.</p>
@@loop@@
<pre><code>def generate(prompt_tokens, max_new, sampler):
    tokens = list(prompt_tokens)
    kv = KVCache()                                  # state: grows by one row per token
    logits = model.forward(tokens, kv)              # PREFILL: the whole prompt in one go
    for _ in range(max_new):
        nxt = sampler(logits)                       # choose the next token
        if nxt == EOS: break
        tokens.append(nxt)
        logits = model.forward([nxt], kv)           # DECODE: one token at a time
    return tokens</code></pre>
<div class="box analogia"><span class="tag analogia">Analogy</span> <code>forward</code> is a <i>pure function</i> with an explicit cache: the KV cache is memoization of the intermediate results of past tokens. Without it, every new token would recompute the whole context (quadratic cost); with it, the work is proportional to the new token alone.</div>
<h2>2.2 Tokens, vocabulary, context</h2>
<p>Text becomes a sequence of <b>tokens</b> (word pieces, byte-level BPE) numbered from a fixed vocabulary (248,320 entries here). Each token has an <b>embedding</b>, a vector of hundreds or thousands of numbers (2048 here). The <b>context</b> is the maximum number of tokens the model sees at once; each extra token costs memory (KV cache) and, in classic models, time that grows with length.</p>
<div class="box note"><b>Practical consequence.</b> The cost of an LLM API is in tokens, not in characters or requests. A 2,000-token system prompt repeated in every request is an enormous cost (and latency), unless the engine reuses the prefix (ch. 6).</div>
<h2>2.3 Inside <code>forward</code>: a stack of blocks</h2>
<p>The function is a stack of <b>layers</b> (40 in this model). Each layer has two sub-blocks, both dominated by matrix multiplications:</p>
<ul><li><b>Attention</b>: each token weighs the previous tokens. As a formula, with <code>Q, K, V</code> linear projections of the input: <code>out = softmax(Q·Kᵀ / √d) · V</code>. To generate token <i>t</i> you need <code>K</code> and <code>V</code> of all tokens <i>&lt; t</i>: they are what the KV cache stores.</li>
<li><b>FFN</b> (feed-forward): processes each token on its own, with two or three large matrices and a non-linearity. In a <b>MoE</b> model this part is replaced by many "experts" of which only a few are activated (ch. 5).</li></ul>
<p>At the end a final projection (<code>lm_head</code>) produces the <b>logits</b>, an unnormalized score for each of the V tokens. The <b>sampler</b> turns them into a choice.</p>
<h2>2.4 The sampler: the only "random" part</h2>
<pre><code>import numpy as np

def sample(logits, temperature=0.8, top_k=40, top_p=0.95, rng=np.random.default_rng()):
    if temperature == 0:                      # greedy: deterministic
        return int(np.argmax(logits))
    z = logits / temperature                  # T&lt;1 sharpens, T&gt;1 flattens
    idx = np.argsort(z)[::-1][:top_k]         # top-k: keep the k best
    p = np.exp(z[idx] - z[idx].max()); p /= p.sum()
    keep = np.cumsum(p) - p &lt; top_p           # top-p: nucleus covering p% of the probability
    p = p[keep] / p[keep].sum()
    return int(rng.choice(idx[keep], p=p))</code></pre>
<div class="box teoria"><span class="tag teoria">Concept</span> <b>Determinism.</b> At temperature 0 the output is a function of the input, <i>in theory</i>. In practice two runs can diverge: floating-point addition is not associative, so changing the order of the sums (another batch, another GPU, an expert computed on the CPU instead of the GPU) changes the last bits of the logits, and in a near-tie it changes the chosen token. We will see it measured in ch. 8.</div>
<div class="box codice"><span class="tag codice">In the code</span> the sampler is in <code>crates/rustico-engine/src/sampler.rs</code> (same order of operations as llama.cpp, verified identical); the generation loop for multiple requests is in the scheduler, <code>scheduler.rs</code>.</div>
</section>

<section class="chapter" id="c3"><h1><span>3</span>Costs: prefill, decode and the bandwidth rule</h1>
<h2>3.1 Two phases with opposite bottlenecks</h2>
<p>Whatever you need to optimize in an LLM service, start from this distinction.</p>
<table class="t"><tr><th></th><th>Prefill (reading the prompt)</th><th>Decode (generation)</th></tr>
<tr><td>Tokens per pass</td><td>hundreds or thousands together</td><td>one (per sequence)</td></tr>
<tr><td>Weight reuse</td><td>each weight read once, used N times</td><td>each weight read for a single token</td></tr>
<tr><td>Limit</td><td><b>compute</b> (FLOPS)</td><td><b>memory bandwidth</b> (bytes/s)</td></tr>
<tr><td>User metric</td><td>TTFT (time to first token)</td><td>TPOT / tok/s (writing speed)</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concept</span> <b>Arithmetic intensity.</b> It is the ratio of operations to bytes read. A weight matrix used for 1 token does ~2 operations per weight (a multiplication and an addition) for 1 weight read: very little, hence memory-bound. Used for 512 tokens, the same read yields 512× more operations: now the GPU is saturated with compute. This is the <i>roofline model</i>: performance is the minimum of the compute ceiling and the bandwidth ceiling.</div>
<h2>3.2 The golden rule of decode</h2>
<pre><code>tok/s  ≤  memory_bandwidth / bytes_read_per_token</code></pre>
<p>An example with this project's numbers. A MoE token reads, across its 40 layers, about 378 MB of expert weights (measured on the reference quant). The laptop's RAM reads at ~19 GB/s:</p>
<pre><code>19 GB/s / 0.378 GB  ≈  50 tok/s   (theoretical ceiling with all experts read from RAM)</code></pre>
<div class="box num"><span class="tag num">Measurement</span> The real CPU kernel reaches 9–10 GB/s, i.e. ~50% of the bandwidth: it is limited by <i>compute</i> (decoding the IQ formats costs ~25 cycles per 32 weights). Hence the 27–30 tok/s measured for "all on CPU" decode, the same as llama.cpp. The bandwidth ceiling says how much you <i>could</i> do; the measurement says where you really are (<code>docs/bench/2026-12-10-cpu-experts.md</code>).</div>
<h2>3.3 How to attack the problem: three levers</h2>
@@levers@@
<ol><li><b>Read fewer bytes</b>: quantize the weights (ch. 4); do not activate what is not needed (MoE, sparse attention).</li>
<li><b>Read them from faster memories</b>: keep in VRAM (314 GB/s) what is used most often, instead of in RAM (19 GB/s). It is a cache problem (ch. 5).</li>
<li><b>Do more work per byte read</b>: group more tokens or requests in the same pass (batching, ch. 6) and verify more tokens together (speculative decoding, ch. 7).</li></ol>
<h2>3.4 The KV cache: the memory that grows</h2>
<p>The KV cache has a cost per token that is computed with a formula worth knowing by heart:</p>
<pre><code>bytes_per_token = 2 (K and V) × n_attention_layers × n_kv_heads × head_dim × bytes_per_element</code></pre>
<table class="t"><tr><th>Model</th><th>Computation</th><th>Per token</th><th>At 128k tokens</th></tr>
<tr><td>A "classic" dense one (80 layers, 8 KV heads, dim 128, f16)</td><td>2 × 80 × 8 × 128 × 2 B</td><td>≈ 320 KB</td><td>≈ 40 GB</td></tr>
<tr><td>Qwen4-35B-A3B (10 attention layers, 2 KV heads, dim 256, f16)</td><td>2 × 10 × 2 × 256 × 2 B</td><td>≈ 20 KB (10 KB in q8_0)</td><td>≈ 2.6 GB (1.3 GB in q8_0)</td></tr></table>
<p>The difference is not an implementation trick: it is architecture. Qwen4 has only 10 layers out of 40 with "real" attention (the other 30 are fixed-state layers, Gated DeltaNet), very few KV heads and an indexer that selects at most 2048 tokens to attend to. That is why decode at 64k costs almost as much as at 4k.</p>
<div class="box num"><span class="tag num">Measurement</span> Decode at different context depths (cooled GPU): 34.3 tok/s at 4k, 38.0 at 16k, 37.8 at 32k, 37.5 at 64k; "needle in a haystack" test 9/9 up to 64k (<code>docs/bench/2026-12-10-long-context.md</code>). With the KV in pinned RAM you reach 256k at ~31 tok/s (<code>2026-12-10-kv-ram.md</code>).</div>
<div class="box analogia"><span class="tag analogia">Analogy</span> Sizing the KV cache is like sizing a server's open connections: cost per connection (token) × maximum concurrent number (context × sequences). It is decided in advance, and the engine's memory plan (<code>rustico inspect --ctx N</code>) is precisely a capacity planning.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
