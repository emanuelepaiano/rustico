from svg import *

def figs():
    F={}
    # continuous batching
    b=text(10,20,'step',11,'start','sub')
    slots=[('slot A',['P','P','P','D','D','D','D','D'],'b2'),('slot B',['','','P','P','D','D','D','D'],'b3'),('slot C',['','','','','P','D','D','D'],'b4')]
    for r,(n,cells,c) in enumerate(slots):
        y=40+r*44
        b+=text(60,y+22,n,12,'end')
        for i,cl in enumerate(cells):
            if cl:
                b+=f'<rect x="{70+i*70}" y="{y}" width="64" height="34" rx="4" class="{"b1" if cl=="P" else c}"/>'+text(70+i*70+32,y+22,'prefill' if cl=='P' else 'decode',11,'middle')
    b+=text(380,190,'each model step processes, in a single forward, one prefill chunk and one token for every sequence in decode',11,'middle','sub')
    F['cb']=cap(svg(700,205,b),'Figure 15 — Continuous batching: sequences come and go without waiting for each other.')
    # speculative
    b=box(10,50,120,50,'Drafter','b4',13,'proposes k tokens')+box(180,50,150,50,'Verification','b2',13,'one forward of k tokens')+box(380,50,150,50,'Accept the\ncorrect prefix','b3',12)
    b+=arrow(130,75,180,75)+arrow(330,75,380,75)+box(380,130,150,40,'Roll back the rest','b0',12)+arrow(455,100,455,130)
    b+=text(280,25,'if all k tokens are right: k tokens for the cost of (about) one',11,'middle','sub')
    F['spec']=cap(svg(560,185,b),'Figure 16 — Speculative decoding.')
    # vulkan toolchain
    b=box(10,40,110,56,'GLSL','b1',13,'shaders/*.comp')+box(160,40,110,56,'shaderc','b5',13,'at build time')+box(310,40,110,56,'SPIR-V','b3',13,'in the binary')+box(460,40,110,56,'Pipeline','b2',13,'ash · driver')+box(610,40,90,56,'GPU','b4',13,'Intel B60')
    for x1,x2 in [(120,160),(270,310),(420,460),(570,610)]: b+=arrow(x1,68,x2,68)
    F['vk']=cap(svg(720,120,b),'Figure 17 — From the shader source to execution on the card.')
    # matvec workgroup
    b=text(10,22,'row r of W (quantized weights)',12,'start',bold=True)
    for i in range(32): b+=f'<rect x="{10+i*21}" y="30" width="19" height="26" class="{"b1" if i%2==0 else "b3"}"/>'
    b+=text(10,75,'lanes 0 … 31 of a subgroup: each lane reads and decodes its slice of the row',11,'start','sub')
    for i in range(32): b+=arrow(19+i*21,56,19+i*21,92) if i%4==0 else ''
    b+=box(10,92,672,34,'partial products  p0 … p31  (one per lane, already multiplied by x)','b0',12)
    b+=arrow(346,126,346,152)+box(246,152,200,34,'subgroupAdd → y[r]','b2',13)
    F['mv']=cap(svg(700,200,b),'Figure 18 — A workgroup of 32 lanes computes one row of the output: each lane a piece, then a group sum.')
    # commands batching
    b=text(10,22,'before: one submission per operation',12,'start',bold=True)
    for i in range(12): b+=f'<rect x="{10+i*50}" y="30" width="44" height="22" rx="3" class="b1"/>'+f'<line x1="{54+i*50}" y1="52" x2="{54+i*50}" y2="68" class="ln" stroke-dasharray="3 2"/>'
    b+=text(10,86,'every "wait" stops the CPU until the GPU finishes: ~0.8 token/s',11,'start','sub')
    b+=text(10,120,'after: one command buffer, a single submission',12,'start',bold=True)
    b+=f'<rect x="10" y="128" width="600" height="22" rx="3" class="b2"/>'+text(310,144,'matmul · norm · DeltaNet · MoE · … (~1500 commands per token)',11,'middle')
    b+=text(10,172,'it is only submitted when a result is needed on the host (read, write): about 30 submissions per token',11,'start','sub')
    F['batch']=cap(svg(660,185,b),'Figure 19 — Batching the commands: from 0.8 to 2.4 tok/s (measured on the integrated GPU), just by changing when the work is submitted.')
    # results bar
    rows=[('B60 decode (tg)',29.7,'b2'),('B60 prefill (pp512)',189,'b4'),('iGPU decode',2.5,'b1'),('CPU reference decode',0.6,'b0')]
    b=''
    for i,(n,v,c) in enumerate(rows):
        y=12+i*34
        w=max(3,v*2.6)
        b+=text(165,y+17,n,12,'end')+f'<rect x="175" y="{y}" width="{w}" height="24" rx="3" class="{c}"/>'+text(182+w,y+17,f'{v} tok/s',11,'start','sub')
    F['res']=cap(svg(700,160,b),'Figure 20 — Results of the Vulkan backend (whole model, greedy).')
    return F

def html(F):
    return f'''
<section class="chapter" id="c11"><h1><span>11</span>The engine: scheduler and sampler</h1>
<h2>11.1 Many requests, one model</h2>
<p>The <b>scheduler</b> (<code>rustico-engine/src/scheduler.rs</code>) runs in a dedicated thread and acts as the traffic cop. It has a fixed number of <b>slots</b> (active sequences), each with its own state (KV, DeltaNet states). At every step it builds <i>one</i> model forward that contains: one decode token for each active slot, plus one <b>prefill chunk</b> (e.g. 128 tokens) for a sequence that is still reading its prompt. This is <b>continuous batching</b>: a new request does not wait for the others to finish.</p>
{F['cb']}
<p><b>Chunked prefill</b> prevents a 30,000-token prompt from blocking everyone: it is done in pieces, interleaved with the others' decodes. The scheduler also handles cancellation (the client closes the connection → the request is cancelled), reuse of state if a prompt extends tokens already present, and querying the prefix cache.</p>
<h2>11.2 The sampler</h2>
<p>After the forward you have the logits. The <b>sampler</b> (<code>sampler.rs</code>) applies, in llama.cpp's order: repetition penalty, <b>top-k</b> (keep the k best), <b>top-p</b> (keep the nucleus covering p% of the probability), <b>min-p</b>, <b>temperature</b> (flattens or sharpens the distribution), then draws. At temperature 0 it takes the maximum (greedy), and it is deterministic: the main test. The sampler is verified identical to llama.cpp's.</p>
<div class="box note"><b>Reasoning.</b> The model can emit a "thought" before the answer; <code>rustico-server/src/reasoning.rs</code> separates it from the final content, and the chat options let you limit it.</div>
</section>

<section class="chapter" id="c12"><h1><span>12</span>Speculative decoding</h1>
<p>If decode is bandwidth-bound, verifying <i>k</i> tokens at once costs little more than a single one (the weights are read once). The idea: a cheap <b>drafter</b> proposes k tokens, the real model verifies them all together and keeps the correct prefix.</p>
{F['spec']}
<p>Two drafters: <b>n-gram</b> (looks in the text already seen for the last sequence and proposes what followed: great on code and repetitive text) and <b>MTP</b> (the model's extra layer). The code (<code>rustico-spec</code>) implements batched verification, rollback of the KV and of the DeltaNet states, and a cost model that <i>turns off</i> speculation when it does not pay.</p>
<div class="box note"><b>A negative result, documented.</b> On the real model, with expert offloading, verifying 2 tokens costs about 2× a normal decode (each token activates different experts, so many more weights are read): <b>no speedup</b> (verification 149 ms against 26 ms for decode, <code>docs/bench/2026-12-11-speculative-ngram.md</code>). The project records it as decision D-040 instead of hiding it. It is a lesson: the technique works in theory, but the MoE architecture changes its economics.</div>
</section>

<section class="chapter" id="c13"><h1><span>13</span>Server, dashboard and router</h1>
<p><code>rustico-server</code> (axum) exposes OpenAI-compatible APIs (<code>/v1/chat/completions</code>, <code>/v1/completions</code>, <code>/v1/models</code>, SSE streaming) and some llama.cpp-style endpoints (<code>/tokenize</code>, <code>/health</code>, <code>/slots</code>). Any OpenAI client works by changing only the URL; it has been tried with the official client.</p>
<ul><li><b>Dashboard</b> (<code>GET /</code>): a single page served by the binary (no Node build): prefill and decode tok/s, VRAM/RAM memory, layer × expert heatmap of the cache, cache hit rates, request history. Fed by <code>/api/stats/stream</code> (SSE) and <code>/metrics</code> (Prometheus).</li>
<li><b>Playground</b>: chat and completion from the browser, with sampling parameters and token probabilities.</li>
<li><b>Router</b> (<code>router.rs</code>): with a <code>router.toml</code> file, requests for another model are forwarded to upstreams (llama.cpp, vLLM, Ollama…) with priorities, fallback, health checks and circuit breaker, and the SSE proxy is transparent.</li>
<li><b>Vision</b>: images (<code>image_url</code>) go through <code>rustico-vision</code>.</li></ul>
<div class="box codice"><span class="tag codice">In the code</span> <code>crates/rustico-server/src/{{api,router,monitor,reasoning}}.rs</code>; the dashboard page in <code>crates/rustico-server/src/ui/</code>. The integration tests use fake servers on free ports (<code>router_tests.rs</code>).</div>
</section>

<section class="chapter" id="c14"><h1><span>14</span>The Vulkan backend (M12)</h1>
<p>This is the most recent big piece of work, and it is the chapter to follow step by step. The goal: run the same model on an <b>Intel Arc Pro B60</b> (24 GB, no CUDA) and on the Intel integrated GPU.</p>
<h2>14.1 Why Vulkan</h2>
<p>CUDA only works with NVIDIA. <b>Vulkan</b> is an open graphics and compute API, present on Intel, AMD and NVIDIA GPUs. The trade-off (ADR-004): more manual work (no ready-made math library, the kernels are written from scratch), but a single backend for almost any card.</p>
{F['vk']}
<p>The <b>shaders</b> are programs for the GPU written in GLSL (<code>crates/rustico-vulkan/shaders/*.comp</code>). <code>build.rs</code> compiles them with <code>shaderc</code> into <b>SPIR-V</b> and embeds them in the binary; at runtime the <code>ash</code> crate (Vulkan bindings) loads them into <i>pipelines</i>. No <code>ash</code> type leaves the crate.</p>
<h2>14.2 The quantized matvec in a shader</h2>
{F['mv']}
<p>A <b>workgroup</b> of 32 threads (a <i>subgroup</i>) computes <i>one</i> row of the output. Each lane reads its part of the quantized blocks, decodes them and multiplies by <code>x</code>; then <code>subgroupAdd</code> sums the 32 partials. Multiple tokens (prefill) use the dispatch's second dimension. For the IQ formats the codebook tables are passed as buffers (<code>tables.rs</code>), because GLSL cannot include huge tables as constants.</p>
<div class="box num"><span class="tag num">Measurement</span> On the B60 the usable bandwidth reaches ~430 GB/s; the per-type matvecs range from 165 to 430 GB/s (<code>docs/bench/2026-12-11-vulkan-b60-matvec-types.md</code>). Fourteen types have a shader, verified against an f64 reference.</div>
<h2>14.3 All the model's blocks on the GPU</h2>
<p><code>VulkanBackend</code> (<code>src/backend.rs</code>) implements the entire trait: HC (<code>hc.comp</code>), DeltaNet (4 shaders), sparse attention with KV on the GPU (5 shaders: split, pool, scores, select, attend), MoE (router + matvec with <i>expert index</i> + combine), Engram. The embedding stays on the host: one row per token is needed. The golden test compares 52 rows of logits with the CPU: maximum relative error ≤ 2.6·10⁻⁶, even with sparse selection forced.</p>
<h2>14.4 A performance lesson: batching the work</h2>
<p>The first working version was slow, but the cause was not in the kernels: every operation was submitted to the GPU and waited for. Recording everything in one command buffer and submitting it only when a result is needed on the host multiplied the speed, without touching a single shader.</p>
{F['batch']}
<p>The tool that made the problem visible is in the code: <code>RUSTICO_VK_STATS=1</code> (submissions, commands, wait) and <code>RUSTICO_VK_PROFILE=batch</code> (GPU time per shader with timestamps). <b>Measure, don't guess</b> is a rule of AGENTS.md.</p>
<h2>14.5 Prefill: the tiled GEMM</h2>
<p>With many tokens at a time, re-reading the weights for every token is a waste. The <b>tiled GEMM</b> (<code>build.rs</code> generates it from dequantization shaders, per type) gives each workgroup a 64-row × 64-token tile: the tile's weights are decoded <i>once</i> and reused for 64 tokens. Written in f32, without cooperative matrices.</p>
<h2>14.6 Memory budget and CPU fallback</h2>
<p>A model larger than VRAM must not fail. The backend keeps count of the bytes loaded on the device (<code>RUSTICO_VK_BUDGET_MB</code>, default: heap − 1.5 GiB). Matrices that do not fit stay on the host and go through the <code>CpuBackend</code>; MoE layers that do not fit run entirely on the CPU. Verified with 8 GB: identical output, slower (1.5 tok/s).</p>
<h2>14.7 Results and an instructive mistake</h2>
{F['res']}
<div class="box note"><b>The method mistake.</b> The first numbers (0.8–2.6 tok/s) were measured on the integrated GPU instead of the B60: device index 0 is the iGPU, the B60 is number 2. It was only discovered when the performance "did not add up" against the microbenchmarks. Lesson: when the numbers are inconsistent, first check <i>what you are measuring</i>.</div>
<h2>14.8 A discarded experiment</h2>
<p>To speed up MoE prefill, grouping tokens by expert was tried (sorting + one GEMM per expert): correct, but not faster (177–182 against 188 tok/s). The bottleneck is the cost of decoding the IQ formats element by element, not re-reading the weights. The code was removed and the negative result noted in <code>docs/bench/2026-12-11-vulkan-model-b60.md</code>.</p>
<div class="box codice"><span class="tag codice">To follow it in the code</span> Read in this order: <code>shaders/matvec_q8_0.comp</code> (the simplest) → <code>shaders/mv_main.glsl</code> → <code>src/pipeline.rs</code> → <code>src/device.rs</code> (batching) → <code>src/backend.rs</code> (<code>matmul_raw</code>, <code>moe_ffn</code>) → <code>tests/hw.rs</code> (how a shader is verified).</div>
</section>
'''
