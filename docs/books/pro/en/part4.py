from svg import *

def figs():
    F = {}
    rows = [('Hybrid MoE, f32 matvec', 18.8, 'b0'), ('+ mmvq (q8_1 activations, dp4a)', 27.5, 'b1'), ('+ grouped experts, single upload', 30.4, 'b3'), ('+ no cudarc event per use', 34.2, 'b2')]
    b = ''
    for i, (n, v, c) in enumerate(rows):
        y = 10 + i * 34
        w = v * 11
        b += text(250, y + 17, n, 12, 'end') + f'<rect x="260" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>' + text(268 + w, y + 17, f'{v} tok/s', 11, 'start', 'sub')
    F['ladder'] = cap(svg(720, 150, b), 'Figure 11 — Decode on the whole model: each step is a measurement, a cause found, a fix (same machine, ctx 4096).')
    b = box(10, 30, 110, 56, 'Hypothesis', 'b1', 13, 'what you think weighs')
    b += box(150, 30, 110, 56, 'Measure', 'b3', 13, 'profile, counters')
    b += box(290, 30, 110, 56, 'Change', 'b2', 13, 'one thing at a time')
    b += box(430, 30, 110, 56, 'Verify', 'b4', 13, 'correctness + A/B')
    b += box(570, 30, 110, 56, 'Record', 'b5', 13, 'even if negative')
    for x1, x2 in [(120, 150), (260, 290), (400, 430), (540, 570)]:
        b += arrow(x1, 58, x2, 58)
    b += arrow(625, 86, 625, 112, dash=True) + arrow(625, 112, 65, 112, dash=True) + arrow(65, 112, 65, 86, dash=True)
    F['cycle'] = cap(svg(700, 128, b), 'Figure 12 — The work cycle: measurement comes first, and a negative result gets written down.')
    return F

HTML = '''
<section class="chapter" id="c10"><h1><span>10</span>The working method</h1>
<p class="lead">The most reusable part of rustico is not a kernel: it is the discipline with which the work is done. If you already do quality software, many rules will sound familiar; the difference is that here the bottlenecks are physical (bytes, cycles, watts, degrees), so getting a hypothesis wrong costs much more.</p>
<h2>10.1 The rules</h2>
@@cycle@@
<ul><li><b>Correct before fast.</b> No optimization without a correctness test that covers it (ch. 8).</li>
<li><b>Measure, don't guess.</b> Every performance claim has a saved, dated benchmark (<code>docs/bench/</code>), with configuration and hardware.</li>
<li><b>One checklist item at a time</b>; if it is too big, split it.</li>
<li><b>No hyperparameters in the code</b>: everything from the model's metadata.</li>
<li><b>Isolation of hardware-specific code</b>: no CUDA/Vulkan type outside its crate; the rest talks to a trait.</li>
<li><b>Do not delete tests to make them pass.</b> If a test is wrong, explain it.</li>
<li><b>If a specification is wrong, stop and note it</b> instead of silently deviating.</li>
<li><b>Every <code>unsafe</code> has a <code>// SAFETY:</code> comment</b> with the invariant.</li>
<li><b>Decisions recorded</b> as ADRs (<code>docs/adr/</code>) and as D-0xx entries in <code>PROGRESS.md</code>.</li></ul>
<h2>10.2 A protocol for measuring on real hardware</h2>
<p>On a laptop, thermal throttling can halve performance. The project's protocol:</p>
<ol><li><i>Performance</i> power profile, fans at maximum, mains power.</li>
<li>180 s of cooling before every measurement; temperature recorded.</li>
<li>Configurations <b>alternated</b> (A B A B) instead of one after the other.</li>
<li>Repetitions and a declared noise margin.</li>
<li>One variable at a time.</li></ol>
<div class="box num"><span class="tag num">Measurement</span> Same llama.cpp configuration: 30.5 tok/s with a cold CPU, 22.9 right after other runs, 13.6 after ~30 minutes of consecutive benchmarks (85 °C). A "first pass" without protocol had found a 52% drop with context; with the protocol the real drop is 12% (<code>docs/bench/baseline-llamacpp.md</code>). The bug was in the method, not in the software.</div>
<h2>10.3 Four debugging stories</h2>
<table class="t"><tr><th>Symptom</th><th>Cause</th><th>What it teaches</th></tr>
<tr><td>2 prompts in parallel: 7.4 tok/s and 0% cache hit</td><td>The calibration measured the disk with a cold page cache, the CPU cost came out enormous and the GPU threshold dropped to 1 token: every decode loaded experts over PCIe without a cache</td><td>Calibrating without warming up measures noise. Fix: a warm-up repetition with the same experts and a minimum threshold of 2</td></tr>
<tr><td>Vulkan numbers of 0.8–2.6 tok/s "do not add up" against the microbenchmarks</td><td>Wrong device index: the integrated GPU was being measured, not the B60</td><td>When numbers are inconsistent, check <i>what you are measuring</i> before the code</td></tr>
<tr><td>Slow GPU decode with fast kernels</td><td>~9,000 driver calls per token (one event wait/record for every kernel argument): ~8 ms of CPU</td><td>The bottleneck was orchestration overhead, not the kernels. Fix: turn off the tracking and order by hand: +12% (30.4 → 34.2 tok/s)</td></tr>
<tr><td>Different greedy output between two runs</td><td>Experts on the GPU or on the CPU depending on the dynamic cache: different rounding</td><td>Bit-for-bit determinism is not free; define what you guarantee and test it</td></tr></table>
@@ladder@@
<h2>10.4 Negative results are results</h2>
<p>The project carefully keeps what did <i>not</i> work: speculative decoding with no speedup (ch. 7), CUDA graphs postponed (the non-overlapped part of the launch overhead is ~4.8 ms/token, but it would require rewriting buffer management), per-expert grouped GEMM on Vulkan (correct, but 177–182 against 188 tok/s), software prefetch of the next row (no gain distinguishable from noise). Each one is in a dated file with the numbers. The advantage for whoever comes after is enormous: they do not repeat the experiment.</p>
<div class="box analogia"><span class="tag analogia">Analogy</span> They are blameless postmortems applied to experiments: the value is in the knowledge that remains, not in the outcome.</div>
</section>

<section class="chapter" id="c11"><h1><span>11</span>A concrete transition path</h1>
<h2>11.1 From the skills you have to the ones you need</h2>
<table class="t cmp"><tr><th>If you know…</th><th>…in LLM inference you meet</th></tr>
<tr><td>Caching and memoization</td><td>KV cache, prefix cache, expert cache (eviction policies)</td></tr>
<tr><td>Capacity planning</td><td>memory plan: weights + KV (tokens × sequences) + buffers</td></tr>
<tr><td>Event loops and schedulers</td><td>continuous batching, chunked prefill, priorities</td></tr>
<tr><td>Backpressure and rate limiting</td><td>queue limit, 429 response, cancellation</td></tr>
<tr><td>Testing with an oracle, property testing</td><td>golden tests, declared tolerances, KL and top-1</td></tr>
<tr><td>Profiling (flamegraphs, tracing)</td><td>GPU timeline (nsys, per-dispatch timestamps), sync counters</td></tr>
<tr><td>Lossy compression</td><td>quantization and fidelity metrics</td></tr>
<tr><td>Databases and working sets</td><td>MoE: huge dataset, accesses concentrated on a few experts</td></tr>
<tr><td>API gateways, fallback</td><td>router between engines, circuit breaker</td></tr>
<tr><td>Concurrency and shared memory</td><td>GPU streams, async copies, pinned memory, hazards between streams</td></tr></table>
<h2>11.2 What is not covered (and where to go)</h2>
<ul><li><b>Training and fine-tuning</b>: data, optimizers, LoRA. It needs more math and another stack.</li>
<li><b>Applications on top of the engine</b>: RAG, agents, tool calling, prompt security. The engine is the layer below: here you saw what it costs and how the cache is reused.</li>
<li><b>Serving at scale</b>: parallelism across GPUs, batching on clusters, autoscaling. rustico is a single node with small hardware.</li></ul>
<h2>11.3 A 12-week plan (indicative)</h2>
<table class="t"><tr><th>Weeks</th><th>Goal</th><th>What to do</th></tr>
<tr><td>1–2</td><td>Run and measure</td><td>Install, run <code>rustico inspect</code> and <code>rustico bench</code>; find in the memory plan the numbers of ch. 3; compute the bandwidth ceiling by hand and compare it with the measurement</td></tr>
<tr><td>3–4</td><td>Understand the loop</td><td>Read <code>sampler.rs</code> and <code>scheduler.rs</code>; rewrite the sampler in Python (ch. 2) and compare with the server's answer at temperature 0</td></tr>
<tr><td>5–6</td><td>Client and user-side performance</td><td>Write a client that measures TTFT/TPOT; verify the effect of the prefix cache by changing the prompt order (ch. 9)</td></tr>
<tr><td>7–8</td><td>Evaluation</td><td>Build a set of 50–100 cases in your domain; compare two quants or two prompts with a noise margin (ch. 8)</td></tr>
<tr><td>9–10</td><td>Reading a kernel</td><td>Compare <code>block_q8_0</code> in <code>rustico-quant</code> with the CPU kernel or a matvec shader; read the comparison test</td></tr>
<tr><td>11–12</td><td>Contribute or replicate</td><td>Reproduce a benchmark from the <code>docs/bench/</code> folder on your hardware and write the result in the same format (even if different)</td></tr></table>
<div class="box note"><b>Quick exercises.</b> (1) With the formula in §3.4 compute the KV per token of a model you know. (2) Measure how long the prefill of a long prompt takes with and without the prefix in cache. (3) For <code>tok/s ≤ bandwidth / bytes</code>: if a machine has 400 GB/s and the model reads 4 GB per token, what is the ceiling? And with a quant at half the bits? (4) In §7.2 derive the value of <code>p</code> at which break-even moves if the rollback cost 10 ms instead of 32.</div>
<h2>11.4 Recommended reading (search by title)</h2>
<ul><li>Vaswani et al., <i>Attention Is All You Need</i> (2017): the base architecture.</li>
<li>Williams et al., <i>Roofline: An Insightful Visual Performance Model</i> (2009): the mental model of ch. 3.</li>
<li>Shazeer et al., <i>Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</i> (2017): MoE.</li>
<li>Dao et al., <i>FlashAttention</i> (2022): attention and the memory hierarchy.</li>
<li>Kwon et al., <i>Efficient Memory Management for LLM Serving with PagedAttention</i> (2023): KV cache and batching.</li>
<li>Leviathan et al., <i>Fast Inference from Transformers via Speculative Decoding</i> (2022): ch. 7.</li>
<li>The llama.cpp documentation and code (GGUF format, K and IQ quantizations): the reference rustico is compared with.</li></ul>
</section>

<section class="chapter" id="c12"><h1><span>12</span>Glossary and formulas</h1>
<h2>12.1 Formulas to keep at hand</h2>
<table class="t"><tr><th>What</th><th>Formula</th></tr>
<tr><td>Decode ceiling</td><td><code>tok/s ≤ memory_bandwidth / bytes_read_per_token</code></td></tr>
<tr><td>KV bytes per token</td><td><code>2 × n_attn_layers × n_kv_heads × head_dim × bytes_per_element</code></td></tr>
<tr><td>Model size</td><td><code>n_parameters × bits_per_weight / 8</code></td></tr>
<tr><td>Attention</td><td><code>softmax(Q·Kᵀ / √d) · V</code></td></tr>
<tr><td>Average tokens per speculative pass</td><td><code>E = (1 − p^(k+1)) / (1 − p)</code></td></tr>
<tr><td>Byte hit rate</td><td><code>bytes_found_in_cache / bytes_requested</code></td></tr></table>
<h2>12.2 Glossary</h2>
<table class="t gl">
<tr><td><b>Attention</b></td><td>mechanism by which a token weighs the previous tokens.</td></tr>
<tr><td><b>Backend</b></td><td>a compute engine (CPU, CUDA, Vulkan) behind a common interface.</td></tr>
<tr><td><b>Batch / chunk</b></td><td>group of tokens processed together in a forward.</td></tr>
<tr><td><b>Continuous batching</b></td><td>dynamic composition of the batch at every step: sequences coming and going.</td></tr>
<tr><td><b>Decode</b></td><td>generating one token at a time; bandwidth-bound.</td></tr>
<tr><td><b>Embedding</b></td><td>vector representing a token.</td></tr>
<tr><td><b>Expert (MoE)</b></td><td>one of a layer's alternative FFNs; only a few work per token.</td></tr>
<tr><td><b>GGUF</b></td><td>model file format (weights and metadata).</td></tr>
<tr><td><b>Golden test</b></td><td>test that compares an implementation with a trusted reference.</td></tr>
<tr><td><b>KL divergence</b></td><td>distance between two probability distributions (here, over tokens).</td></tr>
<tr><td><b>KV cache</b></td><td>keys and values of past tokens, kept for attention.</td></tr>
<tr><td><b>Logit</b></td><td>unnormalized score of each vocabulary token.</td></tr>
<tr><td><b>MTP</b></td><td>Multi-Token Prediction: layer that predicts several tokens ahead; usable as a drafter.</td></tr>
<tr><td><b>Perplexity</b></td><td>measure of how "surprised" a model is by a text; lower is better.</td></tr>
<tr><td><b>Prefill</b></td><td>reading the prompt, all tokens together; compute-bound.</td></tr>
<tr><td><b>Prefix cache</b></td><td>reuse of the KV of an already computed prefix.</td></tr>
<tr><td><b>Quantization</b></td><td>representing weights with few bits plus a scale.</td></tr>
<tr><td><b>Roofline</b></td><td>model: performance = min(compute ceiling, bandwidth × arithmetic intensity).</td></tr>
<tr><td><b>Sampler</b></td><td>turns logits into the choice of the next token (temperature, top-k, top-p).</td></tr>
<tr><td><b>Speculative decoding</b></td><td>a draft of k tokens verified in a single forward.</td></tr>
<tr><td><b>TTFT / TPOT</b></td><td>time to first token / time per output token.</td></tr>
<tr><td><b>VRAM</b></td><td>the graphics card's memory.</td></tr></table>
<p class="end">The best way to absorb this book is to run the commands, open the indicated files and redo the calculations with your own numbers.</p>
</section>
'''

def html(F):
    return fill(HTML, F)
