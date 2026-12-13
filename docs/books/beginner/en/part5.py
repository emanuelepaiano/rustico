from svg import *

def figs():
    F={}
    b=''
    rows=[('llama.cpp (baseline)',30.1,'b0'),('rustico hybrid @64k (M4)',39.97,'b2'),('rustico long-ctx @64k (M5)',37.5,'b4')]
    for i,(n,v,c) in enumerate(rows):
        y=12+i*34; w=v*13
        b+=text(205,y+17,n,12,'end')+f'<rect x="215" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>'+text(222+w,y+17,f'{v} tok/s',11,'start','sub')
    F['cuda']=cap(svg(780,125,b),'Figure 21 — Decode at 64k context on the RTX 3060 (6 GB): rustico against the baseline.')
    b=''
    steps=[('Spec','APP.md'),('Plan','MILESTONES.md'),('Decision','ADR-00N'),('Code + tests','golden, unit'),('Measure','docs/bench'),('Diary','PROGRESS.md')]
    for i,(a,s) in enumerate(steps):
        b+=box(10+i*118,20,108,56,a,'b1' if i%2==0 else 'b3',12,s)
        if i: b+=arrow(10+i*118-10,48,10+i*118,48)
    b+=arrow(660,76,660,100,dash=True)+arrow(660,100,60,100,dash=True)+arrow(60,100,60,76,dash=True)
    F['loop']=cap(svg(720,115,b),'Figure 22 — The project\'s work cycle: one checklist item at a time.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c15"><h1><span>15</span>The working method and the results</h1>
<h2>15.1 The rules</h2>
{F['loop']}
<p>The project follows rules written in <code>AGENTS.md</code>, which apply to everyone (people or agents) and are the most reusable part of it all:</p>
<ul><li><b>One checklist item at a time</b>, from the current milestone. If it is too big, split it.</li>
<li><b>Correct before fast</b>: no optimization without a correctness test that covers it.</li>
<li><b>Measure, don't guess</b>: every performance claim has a saved, dated benchmark.</li>
<li><b>No hyperparameters in the code</b>: everything from the metadata.</li>
<li><b>No CUDA/Vulkan types outside their crate.</b></li>
<li><b>Do not delete tests to make them pass.</b> If a test is wrong, explain it.</li>
<li><b>If a specification is wrong, stop and note it</b> instead of silently deviating.</li>
<li><b>Every unsafe has a <code>// SAFETY:</code> comment</b> explaining why it is correct.</li></ul>
<h2>15.2 The governing documents</h2>
<table class="t"><tr><th>File</th><th>What it is for</th></tr>
<tr><td><code>APP.md</code></td><td>specifications and architecture: the source of truth on the <i>what</i></td></tr>
<tr><td><code>MILESTONES.md</code></td><td>the phased plan M0…M15 with checklists</td></tr>
<tr><td><code>PROGRESS.md</code></td><td>current state, session diary (most recent on top), D-0xx decisions, open problems</td></tr>
<tr><td><code>docs/adr/</code></td><td>reasoned architectural decisions (stack, trait, chunked DeltaNet, second backend, Intel)</td></tr>
<tr><td><code>docs/bench/</code></td><td>one file per measurement, with date and configuration</td></tr>
<tr><td><code>docs/GUIDA.md</code></td><td>practical guide: installation, startup, tuning</td></tr>
<tr><td><code>graphify-out/</code></td><td>knowledge graph of the code, queryable (<code>graphify query "…"</code>)</td></tr></table>
<h2>15.3 The milestones</h2>
<table class="t"><tr><th>Milestone</th><th>What it added</th><th>Status</th></tr>
<tr><td>M0</td><td>Setup, llama.cpp baseline, hardware measurements</td><td>almost all</td></tr>
<tr><td>M1</td><td>GGUF parser, quantizations, tokenizer</td><td>done</td></tr>
<tr><td>M2</td><td>Reference model on CPU, comparison with llama.cpp</td><td>done</td></tr>
<tr><td>M3</td><td>CUDA backend (reduced model = CPU to 1.5·10⁻⁶)</td><td>done</td></tr>
<tr><td>M4</td><td>Hybrid MoE offloading, expert cache, 64k</td><td>done</td></tr>
<tr><td>M5</td><td>Scheduler, API, long contexts, flash attention</td><td>almost all</td></tr>
<tr><td>M6</td><td>RAM/disk cache, prefix cache, n-gram</td><td>done</td></tr>
<tr><td>M7</td><td>Speculative decoding (no speedup measured)</td><td>partial</td></tr>
<tr><td>M8–M9</td><td>Dashboard, playground, router</td><td>done</td></tr>
<tr><td>M10–M11</td><td>Docker, release, multi-backend preparation</td><td>done</td></tr>
<tr><td>M12</td><td>Vulkan and Intel backend</td><td>closed, leftovers postponed</td></tr>
<tr><td>M13–M15</td><td>SYCL, per-profile tuning, vision</td><td>M15 experimental</td></tr></table>
<h2>15.4 The numbers that matter</h2>
{F['cuda']}
<table class="t"><tr><th>What</th><th>Value</th></tr>
<tr><td>Quality of the reference quant (IQ3_XXS)</td><td>perplexity +1.85%, mean KL 0.152, top-1 match 85%</td></tr>
<tr><td>Long context (6 GB of VRAM)</td><td>64k tokens, 5.7 GB, needle in a haystack 9/9</td></tr>
<tr><td>Prefix cache (7k tokens)</td><td>TTFT 23.0 s → 4.0 s</td></tr>
<tr><td>Expert cache with warm-up</td><td>hit rate 56.6% → 87.5%</td></tr>
<tr><td>Vulkan B60</td><td>decode 29.7 tok/s, prefill 189 tok/s, logits within 2.6·10⁻⁶</td></tr></table>
<h2>15.5 What remains open</h2>
<ul><li>Comparison with llama.cpp SYCL/Vulkan on the B60 (oneAPI and <code>glslc</code> are missing on the machine).</li>
<li>Cooperative matrices (XMX) and 8-value IQ kernels for MoE prefill on Vulkan.</li>
<li>Speculative decoding with cheaper verification, MTP with a real speedup.</li>
<li>GitHub CI never run; license declared but <code>LICENSE</code> file missing.</li></ul>
</section>

<section class="chapter" id="c16"><h1><span>16</span>Study path and glossary</h1>
<h2>16.1 In what order to read the code</h2>
<table class="t"><tr><th>#</th><th>Goal</th><th>Open</th></tr>
<tr><td>1</td><td>Understand the data</td><td><code>rustico-gguf/src/lib.rs</code>, then <code>rustico inspect</code> on the model</td></tr>
<tr><td>2</td><td>Understand a quantized format</td><td><code>rustico-quant/src/lib.rs</code>: <code>block_q8_0</code>, <code>block_q4_k</code></td></tr>
<tr><td>3</td><td>The contract</td><td><code>rustico-backend/src/backend.rs</code> and <code>blocks.rs</code>; <code>docs/adr/ADR-002</code></td></tr>
<tr><td>4</td><td>The model in "slow motion"</td><td><code>rustico-cpu/src/reference/</code> (one block per file)</td></tr>
<tr><td>5</td><td>How the model is composed</td><td><code>rustico-model/src/qwen4exp/graph.rs</code></td></tr>
<tr><td>6</td><td>A fast kernel</td><td><code>rustico-cpu/src/kernels/</code> (AVX2) or <code>rustico-vulkan/shaders/matvec_q8_0.comp</code></td></tr>
<tr><td>7</td><td>Memory management</td><td><code>rustico-moe/src/plan.rs</code> and <code>cache.rs</code></td></tr>
<tr><td>8</td><td>How requests arrive</td><td><code>rustico-engine/src/scheduler.rs</code>, <code>rustico-server/src/api.rs</code></td></tr>
<tr><td>9</td><td>The most recent backend</td><td>chapter 14 and <code>rustico-vulkan/</code></td></tr></table>
<div class="box note"><b>Suggested exercises.</b> (1) Run <code>rustico inspect</code> and find in the plan the numbers of Figure 13. (2) Change a tolerance in <code>golden_vk.rs</code> and see when the test fails. (3) Compare <code>block_q8_0</code> with <code>matvec_q8_0.comp</code>: where is the same computation? (4) With <code>RUSTICO_VK_PROFILE=batch</code> find the most expensive shader in a decode.</div>
<h2>16.2 Useful commands</h2>
<pre><code>cargo build --release                         # full build
cargo test --workspace                        # unit tests
cargo test --features golden -- --ignored     # golden (models required)
cargo clippy --workspace --all-targets -- -D warnings
graphify query "how does the expert cache work?"
rustico run --model M.gguf --vulkan 2 --prompt "Hello"   # Vulkan backend, device 2</code></pre>
<h2>16.3 Glossary</h2>
<table class="t gl">
<tr><td><b>Attention</b></td><td>mechanism by which a token weighs the previous tokens.</td></tr>
<tr><td><b>Backend</b></td><td>a compute engine (CPU, CUDA, Vulkan) behind the common trait.</td></tr>
<tr><td><b>Batch / chunk</b></td><td>group of tokens processed together in a forward.</td></tr>
<tr><td><b>BPE</b></td><td>tokenizer algorithm that merges frequent byte pairs.</td></tr>
<tr><td><b>Decode</b></td><td>generating one token at a time; bandwidth-bound.</td></tr>
<tr><td><b>Embedding</b></td><td>numeric vector representing a token.</td></tr>
<tr><td><b>Engram</b></td><td>huge table of n-gram embeddings consulted by lookup.</td></tr>
<tr><td><b>Expert</b></td><td>one of the 256 FFNs of an MoE layer.</td></tr>
<tr><td><b>FFN</b></td><td>feed-forward network: matrices and non-linearities applied to each token.</td></tr>
<tr><td><b>GEMM / matvec</b></td><td>matrix×matrix / matrix×vector multiplication.</td></tr>
<tr><td><b>GGUF</b></td><td>model file format.</td></tr>
<tr><td><b>Golden test</b></td><td>test that compares a backend with a trusted reference.</td></tr>
<tr><td><b>KV cache</b></td><td>keys and values of past tokens, kept for attention.</td></tr>
<tr><td><b>Logit</b></td><td>unnormalized score of each vocabulary token.</td></tr>
<tr><td><b>MoE</b></td><td>Mixture of Experts: only a few experts active per token.</td></tr>
<tr><td><b>MTP</b></td><td>Multi-Token Prediction: layer that predicts several tokens ahead.</td></tr>
<tr><td><b>Prefill</b></td><td>reading the prompt, all tokens together; compute-bound.</td></tr>
<tr><td><b>Quantization</b></td><td>representing weights with few bits plus a scale.</td></tr>
<tr><td><b>Router</b></td><td>(MoE) chooses the experts; (server) routes requests to other engines.</td></tr>
<tr><td><b>SPIR-V</b></td><td>binary format of Vulkan shaders.</td></tr>
<tr><td><b>Subgroup / warp</b></td><td>group of GPU threads (32) executing in lockstep.</td></tr>
<tr><td><b>Token</b></td><td>piece of text, the model's unit.</td></tr>
<tr><td><b>VRAM</b></td><td>the graphics card's memory.</td></tr></table>
<p class="end">The end. The best way to study is to run the commands, open the indicated file and compare what you see with the matching diagram.</p>
</section>
'''
