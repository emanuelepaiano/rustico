from svg import *

def figs():
    F = {}
    # backend trait
    b = box(220,10,260,50,'Model graph (rustico-model)','b3',13,'same for everyone: calls the blocks')
    b += box(200,90,300,50,'Backend trait','b5',14,'hc_mix · delta_net · sparse_attention · moe_ffn · engram · matmul')
    b += arrow(350,60,350,90)
    for i,(n,s,c) in enumerate([('CpuBackend','reference + AVX2/AVX-512','b1'),('CudaBackend','.cu kernels, streams, pool','b2'),('VulkanBackend','GLSL shaders → SPIR-V','b4')]):
        x=20+i*235
        b += box(x,190,200,56,n,c,13,s)+arrow(350,140,x+100,190)
    F['trait']=cap(svg(700,265,b),'Figure 10 — One contract, three engines: the graph does not know which backend it is using.')
    # golden test
    b = box(10,40,150,50,'CPU reference','b1',13,'slow, scalar f32')+box(10,120,150,50,'llama.cpp','b3',13,'reference logits')
    b += box(260,70,160,60,'New backend','b2',13,'CUDA / Vulkan')
    b += box(520,70,170,60,'Comparison','b4',13,'max relative error\nsame top-1?')
    b += arrow(160,65,260,90)+arrow(420,100,520,100)+arrow(160,145,520,115,dash=True)+arrow(160,65,520,85,dash=True)
    F['golden']=cap(svg(700,190,b),'Figure 11 — The technique that keeps the project honest: every backend is compared against a slow, simple reference.')
    # hybrid MoE decode
    b = box(10,60,110,50,'Router\n(GPU)','b4',12)
    b += box(190,10,180,50,'Experts in VRAM cache','b2',12,'computed on the GPU')+box(190,110,180,50,'Cold experts in RAM','b1',12,'computed by the CPU (AVX2)')
    b += arrow(120,85,190,35)+arrow(120,85,190,135)
    b += box(430,60,110,50,'Weighted\nsum','b3',12)+arrow(370,35,430,80)+arrow(370,135,430,95)
    b += text(280,190,'the two paths work in parallel; then the result goes back to the GPU',11,'middle','sub')
    F['hyb']=cap(svg(560,205,b),'Figure 12 — Hybrid MoE decode: half the work on the GPU, half on the CPU, at the same time.')
    # budget
    parts=[('Experts in RAM','11.3 GiB','b1',11.3),('Engram on disk','20.3 GiB','b5',20.3),('Weights in VRAM','~1.9 GB','b2',1.9),('KV 64k (q8_0)','0.65 GB','b4',0.65),('Expert cache','~2.3 GB','b3',2.3)]
    b=''
    for i,(n,v,c,val) in enumerate(parts):
        y=10+i*34
        b+=text(130,y+17,n,12,'end')+f'<rect x="140" y="{y}" width="{val*18}" height="24" rx="3" class="{c}"/>'+text(148+val*18,y+17,v,11,'start','sub')
    F['budget']=cap(svg(620,185,b),'Figure 13 — Where everything lives (real budget at 64k context, GSQ-RCO-IQ3_XXS).')
    # KV tiers
    b=''
    tiers=[('L0 · VRAM','active KV blocks','b2'),('L1 · RAM','evicted blocks, indexed by prefix hash','b1'),('L2 · disk','one file per block, validated','b5')]
    for i,(n,s,c) in enumerate(tiers):
        b+=box(20+i*230,20,210,70,n,c,13,s)
        if i: b+=arrow(20+i*230-20,55,20+i*230,55,both=True)
    b+=text(350,115,'common prefix between requests → reused instead of recomputed (TTFT on 7k tokens: 23 s → 4 s)',11,'middle','sub')
    F['kv']=cap(svg(700,130,b),'Figure 14 — The three-level prefix cache.')
    return F

def html(F):
    return f'''
<section class="chapter" id="c7"><h1><span>7</span>The Backend trait and how it is verified</h1>
<h2>7.1 Three separate things</h2>
<p>The most important architectural decision (ADR-002) is to separate three things that are usually mixed together:</p>
<ol><li><b>Where the weights are</b> (tensor names, shapes): <code>rustico-model</code> looks them up by name in the GGUF and checks the shapes.</li>
<li><b>How a block is computed</b>: depends on the backend (f32 reference, SIMD kernels, fused CUDA kernels, Vulkan shaders).</li>
<li><b>In what order the blocks are composed</b> (the graph): the same for everyone.</li></ol>
{F['trait']}
<p>The trait exposes operations at <b>block granularity</b> (<code>hc_mix</code>, <code>delta_net</code>, <code>sparse_attention</code>, <code>moe_ffn</code>, <code>engram</code>) and not individual elementary kernels. This leaves a backend free to <i>fuse</i> several steps into a single GPU launch, which matters enormously: launching a kernel costs tens of microseconds, and a 40-layer model would do thousands of them.</p>
<pre><code>// simplified idea of crates/rustico-backend/src/backend.rs
trait Backend {{
    type Buf; type Matrix; type Moe; type DeltaNet; ...    // backend types
    fn prepare_matrix(&amp;self, t: &amp;QTensor) -> Self::Matrix;   // load/reorder the weights
    fn matmul(&amp;self, w: &amp;Self::Matrix, x: &amp;Self::Buf, y: &amp;mut Self::Buf, n: usize);
    fn moe_ffn(&amp;self, dims, w: &amp;Self::Moe, x, y, n);
    fn delta_net(&amp;self, ...); fn sparse_attention(&amp;self, ...);
}}</code></pre>
<h2>7.2 Correctness before speed</h2>
<p>Every block first exists as a scalar f32 <b>CPU reference</b>: slow, readable, obviously right. Every fast backend must reproduce it within a tolerance written in the test.</p>
{F['golden']}
<div class="box teoria"><span class="tag teoria">Theory</span> <b>Why is "the text looks fine" not enough?</b> A tiny numerical error in one layer accumulates over 40 layers and thousands of tokens, and the text can look sensible while being wrong. Comparing the <i>logits</i> (the 248,320 scores) row by row with a reference reveals errors the text hides. The project measures the <i>maximum relative error</i> (for Vulkan ≤ 2.6·10⁻⁶) and top-1 agreement with llama.cpp.</div>
<div class="box codice"><span class="tag codice">In the code</span> golden tests: <code>crates/rustico-cuda/tests/golden_gpu.rs</code>, <code>crates/rustico-vulkan/tests/golden_vk.rs</code>. They use the real model truncated to 4 layers. Run them with <code>cargo test --features golden -- --ignored</code> (they require the models in <code>$RUSTICO_MODELS</code>).</div>
</section>

<section class="chapter" id="c8"><h1><span>8</span>The compute engines: CPU and CUDA</h1>
<h2>8.1 The kernel that matters: quantized matvec</h2>
<p>A kernel that computes <code>y = W·x</code> with a quantized <code>W</code> does <b>not dequantize first</b>: it reads the compressed blocks and uses them on the fly. On the CPU the <code>x</code> values are first quantized to Q8_K, then the product is done with SIMD integer instructions (AVX2: 32 bytes per instruction; AVX-512 where available). On CUDA the same scheme uses the <code>dp4a</code> instruction (4 integer products in one) and is a port of ggml's <code>mmvq</code> kernel.</p>
<div class="box teoria"><span class="tag teoria">Theory</span> <b>SIMD and warps.</b> A CPU core can apply the same instruction to 8–16 numbers at a time (SIMD). A GPU launches thousands of threads grouped in <i>warps</i> of 32 that execute together. In both cases speed comes from doing many identical multiplications in parallel, but only if the data is read contiguously.</div>
<h2>8.2 CPU</h2>
<p><code>rustico-cpu</code> has two souls: the <b>reference</b> (<code>reference/</code>, scalar) and the <b>optimized kernels</b> (<code>kernels/</code>) with runtime dispatch (<code>is_x86_feature_detected!</code>). A thread pool pinned to the physical cores computes the cold experts: measured, 7–8 physical cores saturate the bandwidth and hyperthreads make it worse. Honest result: about 50% of the theoretical RAM bandwidth (9–10 GB/s), limited by compute, like llama.cpp.</p>
<h2>8.3 CUDA</h2>
<p><code>rustico-cuda</code> uses <code>cudarc</code>; the kernels are <code>.cu</code> files compiled by <code>build.rs</code> (with <code>nvcc</code>, or at runtime with NVRTC). Main elements:</p>
<ul><li><b>Memory pool</b> with a budget: no allocations "by eye", every byte goes through the planner.</li>
<li><b>Streams and events</b>: copies and compute overlap (the next group of experts travels over PCIe while the current one is being computed).</li>
<li><b>Pinned memory</b> (locked in RAM) for fast DMA transfers.</li>
<li><b>Fused kernels</b>: hyper-connections + RMSNorm + residual in a single launch.</li>
<li><b>MMQ</b> for prefill (quantized GEMM on tensor cores), tiled <b>flash attention</b>, chunked DeltaNet.</li></ul>
<div class="box num"><span class="tag num">Measurement</span> With the mmvq kernel, decode went from 18.8 to 34.2 tok/s (<code>docs/bench/2026-12-10-mmvq.md</code>). llama.cpp's baseline on the same hardware was 30.1 tok/s at 64k.</div>
</section>

<section class="chapter" id="c9"><h1><span>9</span>Hybrid MoE offloading</h1>
<p>This is the heart of the project: running a model larger than VRAM <i>without</i> paying for a weight transfer every time.</p>
<h2>9.1 The memory planner</h2>
<p>At startup <code>rustico_moe::plan</code> receives a budget (<code>--vram-budget</code>) and decides: which weights are <b>resident</b> in VRAM, how much VRAM to give the <b>expert cache</b>, how much to the <b>KV</b>. The result is visible with <code>rustico inspect</code>.</p>
{F['budget']}
<h2>9.2 Decode: splitting the work</h2>
<p>For each MoE layer: the GPU computes the router and chooses 8 experts. Those already <b>in the VRAM cache</b> are computed on the GPU; the others are computed on the <b>CPU</b> reading directly from RAM. The two parts run in parallel and are summed.</p>
{F['hyb']}
<div class="box teoria"><span class="tag teoria">Theory</span> <b>Why not copy the expert to the GPU?</b> An expert weighs about 1.9 MB; the laptop's PCIe does ~6.5 GB/s, so ~0.3 ms for the transfer alone. The CPU reads from RAM at ~19 GB/s and computes it in the same time. For a single token, computing where the data already is beats moving it.</div>
<h2>9.3 The expert cache</h2>
<p>Experts are not used uniformly: some are "popular". The VRAM cache (<code>rustico-moe/src/cache.rs</code>) keeps the most frequent ones with an <b>LFU with decay</b> policy (it counts accesses, and old counts fade). The frequencies are saved to disk and on restart a "warm" cache is reloaded: measured hit rate 56.6% cold → 87.5% with warm-up.</p>
<h2>9.4 Prefill: streaming</h2>
<p>With hundreds of tokens at once almost all the experts are needed, so it pays to bring them to the GPU in groups (16 at a time) with <i>double buffering</i>: while group L is being computed, group L+1 travels over PCIe. A <b>self-calibrated threshold</b> (<code>prefill_gpu_min_tokens</code>, 43 tokens on the reference machine) decides whether a batch is large enough to justify streaming.</p>
<div class="box num"><span class="tag num">Measurement</span> Overall result of M4: <b>39.97 tok/s at 64k context</b> with 5.7 GB of VRAM (1.37× llama.cpp), without thermal throttling.</div>
</section>

<section class="chapter" id="c10"><h1><span>10</span>KV cache, long contexts and the prefix cache</h1>
<h2>10.1 How much context memory costs</h2>
<p>Thanks to the DeltaNet layers (fixed state) and to attention with only 2 KV heads, the cost per token is about 20 KB in f16 (10 KB in q8_0): 64,000 tokens ≈ 0.65 GB. The cache can be <b>quantized</b> (f16, q8_0, q4_0) with <code>--cache-type-k/-v</code> and <b>paged</b> in blocks of 4 tokens, aligned to the indexer's blocks.</p>
<div class="box num"><span class="tag num">Measurement</span> Stable decode at long contexts: 34.3 tok/s @4k, 38.0 @16k, 37.8 @32k, <b>37.5 @64k</b>; "needle in a haystack" test 9/9 at 16k, 32k, 64k (<code>docs/bench/2026-12-10-long-context.md</code>).</div>
<h2>10.2 Tiered prefix cache</h2>
<p>If two requests start with the same text (a system prompt, a document), the prefill work can be reused. The <code>rustico-kv</code> crate indexes token blocks with a <b>hash chain</b>; once the longest already-computed prefix is found, that part is skipped.</p>
{F['kv']}
<p>For recurrent layers there is a subtlety: the DeltaNet state cannot be "cut" in the middle like the KV, so a <b>checkpoint</b> of the state is saved at every block boundary, and reuse is only possible there.</p>
<h2>10.3 The Engram case</h2>
<p>The most used Engram rows end up in an LRU cache in RAM; the statistics are saved to warm it on restart. The indices are known as soon as the token is chosen, so in principle the disk read can start early and overlap with the computation of the first layers (that is the design idea; the real gain should be looked up in the M6 benchmarks).</p>
</section>
'''
