from svg import *

def figs():
    F = {}
    # quant: bits per weight bars
    data = [('BF16 / F16', 16), ('Q8_0', 8.5), ('Q6_K', 6.56), ('Q4_K', 4.5), ('IQ3_S', 3.44), ('IQ3_XXS', 3.06), ('IQ2_S', 2.5), ('IQ1_M', 1.75)]
    b = ''
    for i, (n, v) in enumerate(data):
        y = 8 + i * 26
        b += text(95, y + 15, n, 12, 'end') + f'<rect x="105" y="{y}" width="{v*20}" height="20" rx="3" class="b2"/>' + text(112 + v * 20, y + 15, f'{v} bit/weight', 11, 'start', 'sub')
    F['bpw'] = cap(svg(700, 222, b), 'Figure 4 — Bits per weight of the most used formats: the memory read per token scales with this number.')
    # memory tiers for experts
    b = ''
    T = [('VRAM', 'cache of hot experts', '314 GB/s · 6 GB', 'b2'), ('RAM', 'all the experts (mmap)', '~19 GB/s · 38 GB', 'b1'), ('PCIe', 'RAM ↔ GPU bridge', '~6.3 GB/s', 'b4'), ('NVMe disk', 'Engram table (lookup)', '~3 GB/s · hundreds of GB', 'b5')]
    for i, (n, s, bw, c) in enumerate(T):
        x = 10 + i * 172
        b += box(x, 30, 160, 76, n, c, 13, s) + text(x + 80, 126, bw, 10.5, 'middle', 'sub')
    b += arrow(170, 68, 182, 68, both=True) + arrow(342, 68, 354, 68, both=True) + arrow(514, 68, 526, 68, both=True)
    b += text(350, 150, 'compute goes where the data already is: cold experts on the CPU, hot experts on the GPU', 11, 'middle', 'sub')
    F['tiers'] = cap(svg(700, 165, b), 'Figure 5 — The memory hierarchy seen as a tiered cache.')
    # hybrid decode per layer
    b = box(10, 56, 110, 50, 'Router\n(GPU)', 'b4', 12)
    b += box(190, 8, 190, 46, 'hit: experts in VRAM', 'b2', 12, 'computed on the GPU')
    b += box(190, 108, 190, 46, 'miss: experts in RAM', 'b1', 12, 'computed on the CPU (SIMD)')
    b += arrow(120, 81, 190, 31) + arrow(120, 81, 190, 131)
    b += box(440, 56, 130, 50, 'Weighted sum', 'b3', 12) + arrow(380, 31, 440, 70) + arrow(380, 131, 440, 92)
    F['hyb'] = cap(svg(600, 165, b), 'Figure 6 — Hybrid MoE: for each layer, hits on the GPU and misses on the CPU work in parallel.')
    # request timeline
    b = text(10, 16, 'sequence A', 12, 'start', bold=True)
    b += f'<rect x="10" y="24" width="190" height="26" rx="4" class="b1"/>' + text(105, 42, 'prefill (TTFT)', 11, 'middle')
    for i in range(10):
        b += f'<rect x="{204+i*38}" y="24" width="34" height="26" rx="4" class="b2"/>' + text(221 + i * 38, 42, 'd', 11, 'middle')
    b += text(10, 80, 'sequence B', 12, 'start', bold=True)
    b += f'<rect x="120" y="88" width="120" height="26" rx="4" class="b1"/>' + text(180, 106, 'prefill (chunk)', 11, 'middle')
    for i in range(8):
        b += f'<rect x="{244+i*38}" y="88" width="34" height="26" rx="4" class="b3"/>' + text(261 + i * 38, 106, 'd', 11, 'middle')
    b += text(10, 142, 'each model step = one forward with one token per decoding sequence + a piece of prefill', 11, 'start', 'sub')
    F['tl'] = cap(svg(620, 155, b), 'Figure 7 — Continuous batching: sequences come and go from the same loop without waiting for each other.')
    return F

HTML = '''
<section class="chapter" id="c4"><h1><span>4</span>Quantization: precision in exchange for bytes</h1>
<h2>4.1 The idea</h2>
<p>Weights are born in 16 or 32 bits. Since decode is bandwidth-bound (§3.2), reducing the bits per weight speeds things up almost linearly. <b>Quantization</b> represents weights with small integers (8, 6, 4, 3, 2 bits) plus a <i>scale</i> shared by a block of neighboring weights. It is reconstructed on the fly: <code>w ≈ scale × q</code>.</p>
@@bpw@@
<div class="box analogia"><span class="tag analogia">Analogy</span> It is lossy compression, like JPEG or a video's bitrate: you choose the operating point between size and quality. And as with audio, not all parts compress equally well: in <i>mixed</i> formats each tensor has its own type (here the experts at 1.75–3.4 bits, the sensitive parts in Q8_0 or BF16).</div>
<h2>4.2 The families</h2>
<table class="t"><tr><th>Family</th><th>How it works</th><th>Compute cost</th></tr>
<tr><td>Q8_0</td><td>blocks of 32, one f16 scale, 8-bit integers</td><td>very low, almost lossless</td></tr>
<tr><td>K-quants (Q4_K…Q6_K)</td><td>super-blocks of 256 with sub-blocks that have a scale and a minimum, themselves quantized</td><td>low</td></tr>
<tr><td>IQ (IQ4_XS…IQ1_M)</td><td>codebook: store the index of a group of 4–8 values in a fixed table, plus the signs</td><td>higher (lookups, gathers), but the most compact formats</td></tr></table>
<h2>4.3 How quality is measured (and why a demo is not enough)</h2>
<p>Looking at whether "the text seems good" is not a measurement. The metrics used here, all computed against the lightly compressed model:</p>
<ul><li><b>Perplexity</b>: how "surprised" the model is by real text. Lower is better; what is compared is the change between quants.</li>
<li><b>Mean KL divergence</b> between the token distributions of the compressed model and of the reference one: it measures how much the <i>whole distribution</i> changes, not just the chosen token.</li>
<li><b>Top-1 agreement</b>: at how many points the two models choose the same token.</li></ul>
<div class="box num"><span class="tag num">Measurement</span> Reference quant IQ3_XXS (mixed): perplexity +1.85% compared with the nearly uncompressed version, mean KL 0.152, same top-1 in 85% of cases (<code>docs/bench/2026-12-09-quant-quality.md</code>).</div>
<div class="box note"><b>Careful.</b> These metrics measure <i>fidelity</i> to the original model, not quality on your task. A quant with low KL can still break your use case (code, another language, rigid formats). To choose a quant for a product you need an evaluation on your task (ch. 8).</div>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-quant/src/lib.rs</code>: scalar reference dequantization; the block layout is identical to GGUF (no hidden reordering). The fast kernels are compared against this reference.</div>
</section>

<section class="chapter" id="c5"><h1><span>5</span>MoE and memory: a cache problem</h1>
<h2>5.1 Why the model "does not fit" and why it does not matter</h2>
<p>A <b>Mixture of Experts</b> replaces each layer's FFN with 256 smaller FFNs (the <i>experts</i>) and a <b>router</b> that, for each token, chooses 8. The model has 35 billion parameters in total but uses ~3 billion per token ("A3B"). The compute cost of a small model, the knowledge of a large one. The price: you must keep <i>all</i> the experts in memory, even if only a few work for each token.</p>
<div class="box analogia"><span class="tag analogia">Analogy</span> It is a database with an enormous dataset but queries that touch few rows: the instantaneous <i>working set</i> is small, while the dataset does not fit in fast RAM. The classic solution is a cache, and it is exactly rustico's.</div>
<h2>5.2 The hierarchy and the strategy</h2>
@@tiers@@
<p>The placement rules: the dense, always-used part (attention, router, KV) in <b>VRAM</b>; the experts, huge and used sporadically, in <b>RAM</b>; the most frequent ones copied into a <b>VRAM cache</b>; the Engram table (lookup, few rows per token) on <b>disk</b>. A <b>memory planner</b> decides at startup how much VRAM to give to weights, cache and KV while respecting a budget.</p>
<h2>5.3 Computing where the data is</h2>
<p>When an expert is not in the cache, there are two paths: copy it to the GPU (≈1.9 MB; over the laptop's PCIe ~0.3 ms) or compute it on the CPU, where the data already is. For a single token the second path wins: PCIe is slower than RAM. That is why decode is <b>hybrid</b>: hits on the GPU, misses on the CPU, at the same time.</p>
@@hyb@@
<p>For prefill (hundreds of tokens together) almost all the experts are needed, so <i>streaming</i> to the GPU in groups with double buffering pays off. A <b>self-calibrated</b> threshold at startup (43 tokens on the reference machine) decides which path to take.</p>
<h2>5.4 The eviction policy: LFU with decay</h2>
<p>Which expert to keep? The router is not uniform: some experts are used much more. The project simulated the policies on real router traces (116,774 tokens, three corpora). Results with 2.3 GiB of cache (about 20% of the experts' bytes):</p>
<table class="t"><tr><th>Policy</th><th>Byte hit rate</th><th>Upload per token</th></tr>
<tr><td>Static (statistics from other sessions)</td><td>47–56%</td><td>—</td></tr>
<tr><td>LRU</td><td>81–84%</td><td><b>62–71 MB</b> (≈10 ms of PCIe)</td></tr>
<tr><td>LFU with decay (256-token half-life) + selective admission</td><td>78–84%</td><td><b>6–7.5 MB</b> (≈1 ms, asynchronous)</td></tr></table>
<p>LRU gets a similar hit rate but moves ten times more data: every miss is loaded, even if an expert used only once evicts a hot one. <b>LFU with decay</b> counts access frequency, fades old counts (to follow topic changes) and admits a new expert only if its score exceeds that of the one it would evict.</p>
<div class="box num"><span class="tag num">Measurement</span> On the real engine the byte hit rate goes from 56.6% (cold cache) to 87.5% (with warm-up from persisted statistics) and reaches 92–95% in other configurations (<code>docs/bench/2026-12-10-hybrid-moe.md</code>, <code>kv-64k.md</code>, <code>kv-ram.md</code>). The simulation and the measurement are two different sources: they must not be mixed.</div>
<div class="box note"><b>Known limits.</b> The traces come from technical text processed in prefill, the context is reset every 1,024 tokens, the half-life is not optimized. With several concurrent sequences, locality between consecutive tokens drops and the sequences compete for the cache: total throughput stays about that of a single sequence (28.8 tok/s with 1, 29.2 with 2, 27.8 with 4). A mixed-load benchmark <i>of the cache</i> has not been done yet.</div>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-moe/src/plan.rs</code> (planner), <code>cache.rs</code> (policy), <code>tools/expert-sim</code> (simulator), <code>docs/bench/expert-access.md</code> (method and full tables).</div>
</section>

<section class="chapter" id="c6"><h1><span>6</span>Serving: scheduler, batching and prefix cache</h1>
<h2>6.1 The metrics that matter</h2>
<table class="t"><tr><th>Acronym</th><th>Meaning</th><th>What dominates it</th></tr>
<tr><td>TTFT</td><td>time to first token: from the request to the first token</td><td>prefill, queue, prefix cache</td></tr>
<tr><td>TPOT / tok/s</td><td>time between tokens (the "writing" speed)</td><td>decode, memory bandwidth</td></tr>
<tr><td>Throughput</td><td>total tokens/s across all requests</td><td>batching, GPU utilization</td></tr>
<tr><td>Occupancy</td><td>how many simultaneous sequences fit</td><td>KV cache, memory</td></tr></table>
<p>Throughput and latency are in tension: grouping more requests raises throughput but can lengthen each one's TPOT. It is the same trade-off as in any queueing system.</p>
<h2>6.2 Continuous batching</h2>
<p>A naive server runs one request at a time, or waits for a batch to finish before starting another. <b>Continuous batching</b> builds, at each model step, <i>one forward</i> with: one decode token for every active sequence plus one <b>prefill chunk</b> (e.g. 128 tokens) for whoever is still reading the prompt. Requests come and go from the loop without waiting for each other.</p>
@@tl@@
<div class="box analogia"><span class="tag analogia">Analogy</span> It is an event loop with a work budget per tick. <i>Chunked prefill</i> is time slicing: a 30,000-token prompt cannot block all the others, so it is worked in pieces interleaved with the decodes.</div>
<p>The scheduler also handles priorities (FIFO on ties), the queue limit (beyond it, it immediately answers <code>429</code>: backpressure), cancellation (a client that closes the connection → the request is cancelled and frees the slot) and state reuse when a prompt extends what the slot already contains.</p>
<div class="box num"><span class="tag num">Measurement</span> Batching different sequences does not give extra throughput in this regime: the total stays ~29 tok/s (1 sequence 28.8, 2 sequences 29.2, 4 sequences 27.8) because each sequence brings its own experts and the CPU works in proportion to token-expert pairs. The gain is in the shared reading of the dense weights. An engine on a large GPU with all weights in VRAM would have a different profile (<code>docs/bench/2026-12-10-multi-seq.md</code>).</div>
<h2>6.3 The prefix cache</h2>
<p>If two requests start with the same text (system prompt, instructions, a document) the prefill work is identical. The engine indexes token blocks with a <b>hash chain</b> (like a Merkle path: a block's hash includes the previous one's), saves each block's KV and reuses the longest already-computed prefix.</p>
<table class="t"><tr><th>Scenario (common prefix of ~7,100 tokens)</th><th>Without cache</th><th>With cache</th></tr>
<tr><td>Other tail, same prefix</td><td>23.0 s</td><td><b>4.0 s</b> (6,144 tokens from cache)</td></tr>
<tr><td>After restart, with compressed disk cache</td><td>26.9 s (first start, empty cache)</td><td>7.0 s</td></tr>
<tr><td>Saved and restored slot (2,740 tokens)</td><td>11.65 s</td><td>1.04 s (save 0.51 s, restore 0.31 s)</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concept</span> <b>Why it matters for application design.</b> The cache reuses a <i>prefix</i>, not a fragment in the middle. In the prompt put what is stable first (instructions, examples, documents), then what changes (the user's question). A RAG that inserts the retrieved document <i>before</i> the instructions, or a date/timestamp at the start of the prompt, invalidates the cache on every request.</div>
<p>Recurrent layers (DeltaNet) have a subtlety: their state cannot be "cut" in the middle like the KV, so a <i>checkpoint</i> is saved at block boundaries and reuse is only possible there. That is why blocks have a granularity (1,024 tokens here).</p>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-engine/src/scheduler.rs</code> (batching, priorities, queue), <code>crates/rustico-kv/</code> (three-level prefix cache: VRAM, RAM, disk), <code>docs/bench/2026-12-10-scheduler.md</code> and <code>prefix-cache.md</code>.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
