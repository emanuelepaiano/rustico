from svg import *

def figs():
    F = {}
    # speculative decoding flow
    b = box(10, 50, 120, 50, 'Drafter', 'b4', 13, 'proposes k tokens')
    b += box(180, 50, 160, 50, 'Verification', 'b2', 13, 'one forward of k+1 tokens')
    b += box(390, 50, 160, 50, 'Accept the\ncorrect prefix', 'b3', 12)
    b += arrow(130, 75, 180, 75) + arrow(340, 75, 390, 75)
    b += box(390, 130, 160, 36, 'Roll back the rest', 'b0', 12) + arrow(470, 100, 470, 130)
    b += text(280, 24, 'all correct: k+1 tokens for the cost of (about) one forward — if the forward costs little more than a decode', 11, 'middle', 'sub')
    F['spec'] = cap(svg(580, 180, b), 'Figure 8 — Speculative decoding: a cheap draft, verified in one shot.')
    # correctness pipeline
    b = box(10, 20, 150, 50, 'Reference', 'b1', 13, 'CPU f32, slow and obvious')
    b += box(10, 100, 150, 50, 'llama.cpp', 'b3', 13, 'reference logits')
    b += box(250, 60, 150, 60, 'Fast backend', 'b2', 13, 'CPU SIMD / CUDA / Vulkan')
    b += box(480, 60, 190, 60, 'Comparison', 'b4', 13, 'max error · top-1 · KL')
    b += arrow(160, 45, 250, 80) + arrow(160, 125, 250, 100, dash=True) + arrow(400, 90, 480, 90)
    F['golden'] = cap(svg(690, 170, b), 'Figure 9 — Golden test: every fast backend is compared against a slow, simple reference.')
    # client
    b = box(10, 40, 120, 56, 'Client', 'b1', 13, 'OpenAI SDK')
    b += box(170, 40, 130, 56, 'rustico serve', 'b2', 13, '/v1/chat/completions')
    b += box(340, 40, 120, 56, 'Scheduler', 'b3', 13, 'slots · queue · cache')
    b += box(500, 40, 120, 56, 'Upstream', 'b0', 13, 'other engines (router)')
    b += arrow(130, 68, 170, 68, both=True) + arrow(300, 68, 340, 68) + arrow(460, 68, 500, 68, dash=True)
    b += text(330, 122, '/metrics (Prometheus) · /health · /slots · dashboard on GET /', 11, 'middle', 'sub')
    F['api'] = cap(svg(640, 138, b), 'Figure 10 — The engine as any other service: standard API, queues, metrics.')
    return F

HTML = '''
<section class="chapter" id="c7"><h1><span>7</span>Speculative decoding: when it pays off and when it does not</h1>
<h2>7.1 The idea</h2>
<p>If decode is bandwidth-bound, verifying <i>k</i> tokens in a single forward costs little more than generating one (the weights are read just once). A cheap <b>drafter</b> proposes k tokens; the real model verifies them all together and keeps the correct prefix. In greedy mode the result is <b>identical</b> to the one without speculation: it is an optimization, not an approximation.</p>
@@spec@@
<p>rustico has two drafters: an <b>n-gram</b> one (looks in the text already seen for the last sequence and proposes what followed: great on code and repetitive text) and <b>MTP</b> (an extra layer of the model, trained to predict several tokens ahead).</p>
<h2>7.2 The calculation that decides</h2>
<p>With acceptance probability <code>p</code> per token and <code>k</code> proposed tokens, the useful tokens per pass are on average:</p>
<pre><code>E = (1 − p^(k+1)) / (1 − p)                 # tokens produced per verification pass
speedup = E · t_decode / (t_verify(k+1) + t_draft + rollback_cost)</code></pre>
<p>It works if <code>t_verify(k+1) ≈ t_decode</code>. In a dense model that is true (the bandwidth is the same). In a MoE with offloaded experts it is <b>not</b>: each token in the batch chooses different experts, so verifying 2 tokens reads about twice the experts.</p>
<div class="box num"><span class="tag num">Measurement</span> Decode: 26 ms/token. Verification of 2 tokens: 47.9 ms; of ~4 tokens: 149 ms; rollback 32–56 ms. With k=1 you need an acceptance of p ≈ 0.98 just to break even (<code>51 + 32·(1−p) = 26·(1+p)</code>); measured: 68–74%. Outcome: no net speedup (code −13%, prose −33% when forcing speculation; list +10%). An <b>online cost model</b> (measures decode, verification, rollback, acceptance) keeps it off and there is no regression (<code>docs/bench/2026-12-11-speculative-ngram.md</code>).</div>
<div class="box note"><b>Why it is a good case study.</b> The technique is correct and well implemented (identical greedy output, deterministic tests, MTP with 71–74% acceptance). The negative result comes from the <i>economics</i> of the MoE model on this hardware. It was discovered because it was measured, and the project recorded it as a decision (D-040) instead of hiding it. Before adopting a "known" optimization on a system different from the one it was born in, redo the calculation with your own numbers.</div>
</section>

<section class="chapter" id="c8"><h1><span>8</span>Correctness and evaluation</h1>
<h2>8.1 The problem: "looks right" is not a test</h2>
<p>A tiny numerical error in one layer propagates over 40 layers and thousands of tokens. The text can stay plausible while being wrong, and a bug that slightly changes the distributions is invisible in a demo. You need a quantitative, repeatable check.</p>
<h2>8.2 Golden tests against a reference</h2>
@@golden@@
<p>Every block first exists as a <b>scalar f32 CPU reference</b>: slow, readable, obviously right. Every fast backend must reproduce it within a <b>tolerance written in the test</b> (not "by eye"). At the whole-model level the <i>logits</i> (all 248,320 scores, row by row) are compared with llama.cpp's:</p>
<table class="t"><tr><th>Matvec</th><th>top-1</th><th>mean KL</th><th>max KL</th></tr>
<tr><td>rustico, q8_1 activations (default)</td><td>94.5%</td><td>2.41e-2</td><td>1.54</td></tr>
<tr><td>rustico, f32</td><td>93.3%</td><td>2.37e-2</td><td>0.80</td></tr>
<tr><td>llama.cpp CUDA (reference)</td><td>94.7%</td><td>1.92e-2</td><td>0.72</td></tr></table>
<p>The acceptance criterion (D-017) is written before the measurement: top-1 no more than 2 points below CUDA and at least 90%, KL within 2× CUDA's. For Vulkan the maximum relative errors on the logits are ≤ 2.6·10⁻⁶ on a model truncated to 4 layers. Pattern to copy: <b>fix the criterion before looking at the results</b>.</p>
<pre><code># idea of a golden test (pseudo-Python)
ref = reference_logits(prompt)          # trusted reference (CPU f32 or another engine)
got = fast_backend_logits(prompt)
assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) &lt; 1e-5          # declared tolerance
assert np.argmax(got, -1).tolist() == np.argmax(ref, -1).tolist()     # same top-1
kl = np.mean(kl_divergence(softmax(ref), softmax(got)))
assert kl &lt; budget_kl</code></pre>
<h2>8.3 Determinism and batch invariance</h2>
<p>Why can two runs give different texts at temperature 0? Floating-point addition is not associative: <code>(a+b)+c ≠ a+(b+c)</code> in the last bits. Changing the batch, the order of parallel sums or the device that computes an expert changes the logits by tiny amounts, and in a near-tie it changes the token.</p>
<div class="box num"><span class="tag num">Measurement</span> In the real engine the same greedy prompt can diverge between runs because an expert in the cache runs on the GPU (mmvq) and a missed one on the CPU, with different rounding, and the cache contents depend on the timing of asynchronous uploads (<code>docs/bench/2026-12-10-prefix-cache.md</code>). Related work: after making mmvq's warp count uniform, the logits of a sequence in a batch of 3 turn out <b>bit-for-bit identical</b> to those of the same sequence alone, up to 16 rows per pass (<code>2026-12-10-multi-seq.md</code>).</div>
<div class="box teoria"><span class="tag teoria">Concept</span> <b>Batch invariance.</b> A system in which a request's result depends on which other requests share the batch is hard to test and to debug. Measuring whether your stack guarantees it (and up to what batch size) is a regression test as useful as a functional one.</div>
<h2>8.4 From engine correctness to product evaluations</h2>
<p>An AI engineer has a second level of verification: quality on <i>their own task</i>. The same principles apply, transposed:</p>
<ul><li><b>Build an evaluation set</b> from real cases (even 50–200), with success criteria written beforehand. Version it like a test suite.</li>
<li><b>Fix what you can</b>: temperature 0, same template, same seed where it exists; still measure the variance by repeating runs.</li>
<li><b>Declare a noise margin.</b> In rustico's tuning two measurements of the same configuration differed by 7.8%: a 7.1% improvement does not count (<code>docs/bench/2026-12-11-tune-coding-quick.md</code>). The same goes for quality metrics.</li>
<li><b>Compare by alternating</b> (A/B/A/B) to cancel drifts (ch. 10).</li>
<li><b>Use LLM-as-judge with caution</b>: it has biases (verbosity, position, self-preference). Calibrate it on a sample rated by people and keep it as an indicator, not as truth.</li></ul>
<pre><code>def regression(cases, run_a, run_b, judge):
    wins = {"a": 0, "b": 0, "tie": 0}
    for c in cases:
        out_a, out_b = run_a(c), run_b(c)            # two quants, two prompts, two models
        wins[judge(c, out_a, out_b)] += 1            # outcome: "a" | "b" | "tie"
    return wins                                      # then: confidence interval, not just the mean</code></pre>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-cuda/tests/golden_gpu.rs</code> and <code>golden_full</code>, <code>crates/rustico-vulkan/tests/golden_vk.rs</code>; <code>tools/logit-dump</code> produces the reference logits; <code>docs/bench/2026-12-09-golden-logits.md</code> explains the protocol.</div>
</section>

<section class="chapter" id="c9"><h1><span>9</span>Integration: using the engine as a service</h1>
<h2>9.1 OpenAI-compatible API</h2>
@@api@@
<p><code>rustico serve</code> exposes <code>/v1/chat/completions</code>, <code>/v1/completions</code>, <code>/v1/models</code> with SSE streaming, plus llama.cpp-style endpoints (<code>/tokenize</code>, <code>/health</code>, <code>/slots</code>). Any OpenAI client works by changing the base URL.</p>
<pre><code>import time
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")   # no real key

t0 = time.perf_counter(); first = None; n = 0
stream = client.chat.completions.create(
    model="qwen4",  # the name as listed by /v1/models
    temperature=0, stream=True,
    messages=[{"role": "system", "content": STABLE_INSTRUCTIONS},      # stable prefix first…
              {"role": "user", "content": question}])                  # …then what changes
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        n += 1
        if first is None: first = time.perf_counter() - t0             # client-side TTFT
total = time.perf_counter() - t0
print(f"TTFT {first:.2f}s · {n/(total-first):.1f} chunk/s")</code></pre>
<div class="box note"><b>Always measure from the client side.</b> In the last chunk's <i>timings</i> the server reports prefill and decode times and how many tokens came from the cache; but the numbers that matter to the user (TTFT, jitter) you only see by measuring from the client, including network and queues.</div>
<h2>9.2 Designing prompts for the cache</h2>
<ul><li>Stable first, variable after: fixed instructions, examples and documents at the head; question and retrieved context at the tail.</li>
<li>No timestamps, request IDs or changing content in the first blocks of the prompt.</li>
<li>Keep the order of documents stable if you reuse the same ones (the cache reuses a prefix, not a subset).</li>
<li>For conversations, resend the full history: if it extends what the slot already contains, only the new tokens are evaluated.</li></ul>
<h2>9.3 Observability</h2>
<table class="t"><tr><th>What to watch</th><th>Where</th><th>Why</th></tr>
<tr><td>Prefill and decode tok/s, queued requests</td><td><code>/metrics</code> (Prometheus), dashboard <code>GET /</code></td><td>saturation and performance regressions</td></tr>
<tr><td>Cache hit rates (experts, prefixes, KV)</td><td>dashboard, statistics</td><td>explains latency and throughput variations</td></tr>
<tr><td>Slot state</td><td><code>/slots</code></td><td>how many active sequences, how much context</td></tr>
<tr><td>Temperature and throttling</td><td>system tools</td><td>on laptop hardware it changes the numbers by 2×</td></tr></table>
<h2>9.4 Router and fallback</h2>
<p>With a <code>router.toml</code> file, requests for another model are forwarded to upstreams (llama.cpp, vLLM, Ollama…) with priorities, fallback, health checks and circuit breaker; the SSE proxy is transparent. It is the same scheme as an API gateway: one entry point, several backends, fallback policies.</p>
<h2>9.5 Local or paid API?</h2>
<p>There is no single answer; there are axes to evaluate with your own numbers.</p>
<table class="t cmp"><tr><th>Axis</th><th>Local engine (like rustico)</th><th>A provider's API</th></tr>
<tr><td>Data privacy</td><td>data does not leave the machine</td><td>depends on contract and region</td></tr>
<tr><td>Cost</td><td>hardware + energy + maintenance time; no per-token cost</td><td>per token, scales with usage</td></tr>
<tr><td>Maximum quality</td><td>limited by open models and hardware (here a 35B MoE at ~3 bits)</td><td>frontier models</td></tr>
<tr><td>Speed</td><td>~40 tok/s on a 6 GB laptop; scales with memory</td><td>high, but depends on load and plan</td></tr>
<tr><td>Operations</td><td>updates, monitoring, capacity are on you</td><td>on the provider</td></tr></table>
<div class="box teoria"><span class="tag teoria">Concept</span> A good pattern is <b>abstraction on the interface</b>: everything speaks the OpenAI API, so you can develop and test locally (fast, cheap, private) and point to a provider for the cases that need more quality, by changing the base URL. rustico's router implements exactly this idea.</div>
</section>
'''

def html(F):
    return fill(HTML, F)
