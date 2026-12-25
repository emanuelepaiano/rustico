//! Routed experts on the CPU, reading the quantized GGUF blocks where they lie (the model's mmap
//! or a hugepage copy): `y = down_e · (silu(gate_e · x) ⊙ up_e · x)` for (expert, token) pairs.
//!
//! The rows of all requested experts are split evenly over the pool's threads in two phases
//! (gate + up, then down); each row is dotted with every token routed to its expert while it is
//! in cache. Workspaces grow to the largest request and are reused.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustico_gguf::GgmlType;
use rustico_quant::QK_K;

use super::{BlockQ8K, DotFn, DotMultiFn, dot_fn, dot_multi_fn, quantize_q8k};
use crate::threads::ThreadPool;

/// One 3-D expert tensor (`n_expert` matrices of `rows × cols`) as raw GGUF bytes.
#[derive(Clone, Copy)]
pub struct ExpertTensor<'m> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'m [u8],
}

impl ExpertTensor<'_> {
    pub fn row_bytes(&self) -> usize {
        self.cols / self.ty.block_size() as usize * self.ty.type_size() as usize
    }
    pub fn expert_bytes(&self) -> usize {
        self.rows * self.row_bytes()
    }
    fn expert(&self, e: usize) -> &[u8] {
        let b = self.expert_bytes();
        &self.data[e * b..(e + 1) * b]
    }
}

/// The routed experts of one layer.
#[derive(Clone, Copy)]
pub struct ExpertLayer<'m> {
    pub gate: ExpertTensor<'m>,
    pub up: ExpertTensor<'m>,
    pub down: ExpertTensor<'m>,
}

#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    #[error(
        "the CPU expert kernels have no {0:?} dot product (supported expert types: IQ1_M, IQ2_XXS, \
         IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K); use a quant whose experts are of those types, such as \
         GSQ-RCO-IQ3_XXS"
    )]
    Unsupported(GgmlType),
    #[error("expert shapes: {0}")]
    Shape(String),
}

impl ExpertLayer<'_> {
    pub fn ff(&self) -> usize {
        self.up.rows
    }
    pub fn n_embd(&self) -> usize {
        self.up.cols
    }
    /// Bytes of one expert (gate + up + down).
    pub fn expert_bytes(&self) -> usize {
        self.gate.expert_bytes() + self.up.expert_bytes() + self.down.expert_bytes()
    }

    pub fn check(&self) -> Result<(), ExpertError> {
        let (ff, ne) = (self.ff(), self.n_embd());
        if self.gate.rows != ff
            || self.gate.cols != ne
            || self.down.rows != ne
            || self.down.cols != ff
        {
            return Err(ExpertError::Shape(format!(
                "gate {}×{}, up {ff}×{ne}, down {}×{}",
                self.gate.rows, self.gate.cols, self.down.rows, self.down.cols
            )));
        }
        if ne % QK_K != 0 || ff % QK_K != 0 {
            return Err(ExpertError::Shape(format!(
                "{ne} and {ff} must be multiples of 256"
            )));
        }
        for t in [&self.gate, &self.up, &self.down] {
            if dot_fn(t.ty).is_none() {
                return Err(ExpertError::Unsupported(t.ty));
            }
        }
        Ok(())
    }
}

/// A (expert, token, output slot) triple of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pair {
    pub expert: u32,
    pub token: u32,
    pub slot: u32,
}

#[derive(Default)]
struct Work {
    xq: Vec<BlockQ8K>,
    /// Per pair: fused `silu(gate) * up` activations (`ff`), then quantized into `aq`.
    act: Vec<f32>,
    aq: Vec<BlockQ8K>,
    /// Groups: (expert, first pair, pair count), pairs sorted by expert.
    groups: Vec<(usize, usize, usize)>,
    pairs: Vec<Pair>,
}

/// Software prefetch of the next row (`len` bytes at `p`) into the caches.
#[inline]
pub(crate) fn prefetch(p: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    for off in (0..p.len()).step_by(64) {
        // SAFETY: prefetching only hints the cache; the address is inside `p`.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                p.as_ptr().add(off) as *const i8,
            )
        };
    }
}

/// Raw pointer shared by the threads of one stage, each writing disjoint indices.
pub(crate) struct Out<T>(pub(crate) *mut T);
impl<T> Clone for Out<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Out<T> {}
// SAFETY: every thread writes a disjoint set of indices (its stolen tiles/blocks of a stage),
// separated by acquire/release barriers, and `run` returns only after all threads finish.
unsafe impl<T> Send for Out<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
    /// The pointer (a method, so closures capture the whole `Sync` wrapper).
    #[inline]
    pub(crate) fn at(self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

/// Rows ahead prefetched (gate/up rows; twice as many of the shorter down rows).
const PREFETCH_ROWS: usize = 2;
/// Work-stealing tile sizes (rows per atomic claim).
const GU_TILE: usize = 16;
const DN_TILE: usize = 32;

pub struct CpuExperts {
    pool: ThreadPool,
    work: Mutex<Work>,
}

impl CpuExperts {
    pub fn new(pool: ThreadPool) -> Self {
        Self {
            pool,
            work: Mutex::new(Work::default()),
        }
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// The threads, for the work between two calls.
    pub fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    /// For each pair: `out[slot] = FFN_expert(x[token])` (`x`: tokens × n_embd, `out`: slots ×
    /// n_embd). The layer must have passed [`ExpertLayer::check`].
    ///
    /// Executes in a single [`ThreadPool::run`] dispatch (K3.2) with dynamic atomic work-stealing,
    /// fused gate+up+SwiGLU, parallel Q8_K quantization, and AVX-512 decode-once multi-token dots
    /// when multiple tokens share an expert.
    pub fn run(&self, l: &ExpertLayer<'_>, x: &[f32], pairs: &[Pair], out: &mut [f32]) {
        self.run_beside(l, x, pairs, out, &mut || {});
    }

    /// Like [`Self::run`]; the calling thread goes through `beside` while the workers start.
    pub fn run_beside(
        &self,
        l: &ExpertLayer<'_>,
        x: &[f32],
        pairs: &[Pair],
        out: &mut [f32],
        beside: &mut dyn FnMut(),
    ) {
        if pairs.is_empty() {
            beside();
            return;
        }
        let (ne, ff) = (l.n_embd(), l.ff());
        let n_tok = x.len() / ne;
        let n_slot = out.len() / ne;
        assert!(
            pairs
                .iter()
                .all(|p| (p.token as usize) < n_tok && (p.slot as usize) < n_slot),
            "pair out of range"
        );
        let mut w = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let w = &mut *w;
        let (bx, bf) = (ne / QK_K, ff / QK_K);

        w.xq.resize(n_tok * bx, BlockQ8K::default());
        quantize_q8k(&x[..n_tok * ne], &mut w.xq[..n_tok * bx]);
        w.pairs.clear();
        w.pairs.extend_from_slice(pairs);
        w.pairs.sort_unstable();
        w.groups.clear();
        let mut i = 0;
        while i < w.pairs.len() {
            let e = w.pairs[i].expert;
            let n = w.pairs[i..].iter().take_while(|p| p.expert == e).count();
            w.groups.push((e as usize, i, n));
            i += n;
        }
        let np = w.pairs.len();
        w.act.resize(np * ff, 0.0);
        w.aq.resize(np * bf, BlockQ8K::default());

        let (fg, fu, fd): (DotFn, DotFn, DotFn) = (
            dot_fn(l.gate.ty).expect("checked"),
            dot_fn(l.up.ty).expect("checked"),
            dot_fn(l.down.ty).expect("checked"),
        );
        let (fmg, fmu, fmd): (Option<DotMultiFn>, Option<DotMultiFn>, Option<DotMultiFn>) = (
            dot_multi_fn(l.gate.ty),
            dot_multi_fn(l.up.ty),
            dot_multi_fn(l.down.ty),
        );
        let (rbg, rbu, rbd) = (l.gate.row_bytes(), l.up.row_bytes(), l.down.row_bytes());

        let (groups, pairs, xq) = (&w.groups, &w.pairs, &w.xq);
        let act = Out(w.act.as_mut_ptr());
        let aq = Out(w.aq.as_mut_ptr());
        let o = Out(out.as_mut_ptr());

        let gu_tiles_per_g = ff.div_ceil(GU_TILE);
        let total_gu_tiles = groups.len() * gu_tiles_per_g;
        let total_q_blocks = np * bf;
        let dn_tiles_per_g = ne.div_ceil(DN_TILE);
        let total_dn_tiles = groups.len() * dn_tiles_per_g;

        let next_gu = AtomicUsize::new(0);
        let done_gu = AtomicUsize::new(0);
        let next_q = AtomicUsize::new(0);
        let done_q = AtomicUsize::new(0);
        let next_dn = AtomicUsize::new(0);

        let job = |_tid: usize, nthreads: usize| {
            // Stage 1: fused gate + up + SwiGLU across dynamic work-stealing tiles.
            loop {
                let tile = next_gu.fetch_add(1, Ordering::Relaxed);
                if tile >= total_gu_tiles {
                    break;
                }
                let g = tile / gu_tiles_per_g;
                let r0 = (tile % gu_tiles_per_g) * GU_TILE;
                let r1 = (r0 + GU_TILE).min(ff);
                let (e, p0, cnt) = groups[g];
                let gate_e = l.gate.expert(e);
                let up_e = l.up.expert(e);

                if cnt == 1 {
                    let tok = pairs[p0].token as usize;
                    let y0 = &xq[tok * bx..(tok + 1) * bx];
                    for rr in r0..r1 {
                        if rr + PREFETCH_ROWS < ff {
                            let k = rr + PREFETCH_ROWS;
                            prefetch(&gate_e[k * rbg..(k + 1) * rbg]);
                            prefetch(&up_e[k * rbu..(k + 1) * rbu]);
                        }
                        let gv = fg(&gate_e[rr * rbg..(rr + 1) * rbg], y0);
                        let uv = fu(&up_e[rr * rbu..(rr + 1) * rbu], y0);
                        // SAFETY: `(p0, rr)` is uniquely owned by this stolen tile.
                        unsafe { *act.at(p0 * ff + rr) = gv / (1.0 + (-gv).exp()) * uv };
                    }
                } else {
                    let mut ys_buf: [&[BlockQ8K]; 8] = [&[]; 8];
                    let mut gv_buf = [0.0f32; 8];
                    let mut uv_buf = [0.0f32; 8];
                    if cnt <= 8 {
                        for j in 0..cnt {
                            let tok = pairs[p0 + j].token as usize;
                            ys_buf[j] = &xq[tok * bx..(tok + 1) * bx];
                        }
                    }
                    for rr in r0..r1 {
                        if rr + PREFETCH_ROWS < ff {
                            let k = rr + PREFETCH_ROWS;
                            prefetch(&gate_e[k * rbg..(k + 1) * rbg]);
                            prefetch(&up_e[k * rbu..(k + 1) * rbu]);
                        }
                        let grow = &gate_e[rr * rbg..(rr + 1) * rbg];
                        let urow = &up_e[rr * rbu..(rr + 1) * rbu];
                        let mut j0 = 0;
                        while j0 < cnt {
                            let k = (cnt - j0).min(8);
                            if cnt > 8 {
                                for j in 0..k {
                                    let tok = pairs[p0 + j0 + j].token as usize;
                                    ys_buf[j] = &xq[tok * bx..(tok + 1) * bx];
                                }
                            }
                            let ys = &ys_buf[..k];
                            match fmg {
                                Some(fm) => fm(grow, ys, &mut gv_buf[..k]),
                                None => {
                                    for j in 0..k {
                                        gv_buf[j] = fg(grow, ys[j]);
                                    }
                                }
                            }
                            match fmu {
                                Some(fm) => fm(urow, ys, &mut uv_buf[..k]),
                                None => {
                                    for j in 0..k {
                                        uv_buf[j] = fu(urow, ys[j]);
                                    }
                                }
                            }
                            for j in 0..k {
                                let g_val = gv_buf[j];
                                let res = g_val / (1.0 + (-g_val).exp()) * uv_buf[j];
                                // SAFETY: `(p0 + j0 + j, rr)` is uniquely owned by this tile.
                                unsafe { *act.at((p0 + j0 + j) * ff + rr) = res };
                            }
                            j0 += k;
                        }
                    }
                }
            }

            // Lightweight spin-barrier 1: wait for all Stage 1 `act` writes before quantizing.
            if done_gu.fetch_add(1, Ordering::AcqRel) + 1 < nthreads {
                while done_gu.load(Ordering::Acquire) < nthreads {
                    std::hint::spin_loop();
                }
            }

            // Stage 2: parallel Q8_K quantization of each 256-value activation block.
            loop {
                let qi = next_q.fetch_add(1, Ordering::Relaxed);
                if qi >= total_q_blocks {
                    break;
                }
                // SAFETY: Stage 1 completed across all threads (barrier 1); block `qi` is
                // disjoint across threads and in bounds (`total_q_blocks = np * bf`).
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(act.at(qi * QK_K) as *const f32, QK_K),
                        std::slice::from_raw_parts_mut(aq.at(qi), 1),
                    )
                };
                quantize_q8k(src, dst);
            }

            // Lightweight spin-barrier 2: wait for all Stage 2 `aq` writes before down proj.
            if done_q.fetch_add(1, Ordering::AcqRel) + 1 < nthreads {
                while done_q.load(Ordering::Acquire) < nthreads {
                    std::hint::spin_loop();
                }
            }

            // SAFETY: Stage 2 finished across all threads (barrier 2); `aq` is read-only below.
            let aq_all =
                unsafe { std::slice::from_raw_parts(aq.at(0) as *const BlockQ8K, np * bf) };

            // Stage 3: down projection across dynamic work-stealing tiles.
            loop {
                let tile = next_dn.fetch_add(1, Ordering::Relaxed);
                if tile >= total_dn_tiles {
                    break;
                }
                let g = tile / dn_tiles_per_g;
                let r0 = (tile % dn_tiles_per_g) * DN_TILE;
                let r1 = (r0 + DN_TILE).min(ne);
                let (e, p0, cnt) = groups[g];
                let down_e = l.down.expert(e);

                if cnt == 1 {
                    let a0 = &aq_all[p0 * bf..(p0 + 1) * bf];
                    let slot = pairs[p0].slot as usize;
                    for rr in r0..r1 {
                        if rr + 2 * PREFETCH_ROWS < ne {
                            let k = rr + 2 * PREFETCH_ROWS;
                            prefetch(&down_e[k * rbd..(k + 1) * rbd]);
                        }
                        let v = fd(&down_e[rr * rbd..(rr + 1) * rbd], a0);
                        // SAFETY: `(slot, rr)` is uniquely owned by this stolen tile.
                        unsafe { *o.at(slot * ne + rr) = v };
                    }
                } else {
                    let mut as_buf: [&[BlockQ8K]; 8] = [&[]; 8];
                    let mut ov_buf = [0.0f32; 8];
                    if cnt <= 8 {
                        for j in 0..cnt {
                            as_buf[j] = &aq_all[(p0 + j) * bf..(p0 + j + 1) * bf];
                        }
                    }
                    for rr in r0..r1 {
                        if rr + 2 * PREFETCH_ROWS < ne {
                            let k = rr + 2 * PREFETCH_ROWS;
                            prefetch(&down_e[k * rbd..(k + 1) * rbd]);
                        }
                        let drow = &down_e[rr * rbd..(rr + 1) * rbd];
                        let mut j0 = 0;
                        while j0 < cnt {
                            let k = (cnt - j0).min(8);
                            if cnt > 8 {
                                for j in 0..k {
                                    as_buf[j] = &aq_all[(p0 + j0 + j) * bf..(p0 + j0 + j + 1) * bf];
                                }
                            }
                            let as_slice = &as_buf[..k];
                            match fmd {
                                Some(fm) => fm(drow, as_slice, &mut ov_buf[..k]),
                                None => {
                                    for j in 0..k {
                                        ov_buf[j] = fd(drow, as_slice[j]);
                                    }
                                }
                            }
                            for j in 0..k {
                                let slot = pairs[p0 + j0 + j].slot as usize;
                                // SAFETY: `(slot, rr)` is uniquely owned by this tile (pairs have
                                // distinct slots).
                                unsafe { *o.at(slot * ne + rr) = ov_buf[j] };
                            }
                            j0 += k;
                        }
                    }
                }
            }
        };
        self.pool.run_beside(&job, beside);
    }
}

/// Where the CPU reads expert bytes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostOptions {
    /// Copy into anonymous memory with transparent hugepages instead of reading the mmap
    /// (measured: no gain on the reference machine, the kernels are compute-bound;
    /// `docs/bench/2026-12-10-cpu-experts.md`).
    pub hugepages: bool,
    /// Lock the bytes in RAM (`mlock`): never paged out under memory pressure.
    pub mlock: bool,
    /// Sequentially pre-fault the mapped expert pages into RAM at load time (`MADV_WILLNEED` +
    /// page touch) so the first prompt/tokens do not suffer random NVMe page faults.
    pub prefault: bool,
}

/// Expert bytes for the CPU: the model's mmap, or a hugepage copy.
pub enum HostBytes<'m> {
    Mapped(&'m [u8]),
    Copied(crate::hwbench::HostBuffer, usize),
}

impl<'m> HostBytes<'m> {
    pub fn new(src: &'m [u8], o: HostOptions) -> std::io::Result<Self> {
        let b = if o.hugepages {
            let buf = crate::hwbench::HostBuffer::copy_of(src, crate::hwbench::Pages::Huge)?;
            if o.mlock {
                buf.lock()?;
            }
            HostBytes::Copied(buf, src.len())
        } else {
            if o.prefault && !src.is_empty() {
                prefault_range(src);
            }
            if o.mlock && !src.is_empty() {
                lock_range(src)?;
            }
            HostBytes::Mapped(src)
        };
        Ok(b)
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            HostBytes::Mapped(b) => b,
            HostBytes::Copied(b, n) => &b.as_bytes()[..*n],
        }
    }
}

/// Advises `MADV_WILLNEED` and sequentially touches each page of `b` so the process's page
/// tables are populated at load time instead of faulting randomly on the first decode tokens.
fn prefault_range(b: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let start = b.as_ptr() as usize / page * page;
        let end = b.as_ptr() as usize + b.len();
        // SAFETY: the range covers mapped pages of `b` (rounded to page boundaries);
        // MADV_WILLNEED is a non-destructive kernel readahead hint.
        unsafe {
            libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_WILLNEED);
        }
        let mut acc = 0u8;
        let mut off = 0usize;
        while off < b.len() {
            acc ^= b[off];
            off += page;
        }
        acc ^= b[b.len() - 1];
        std::hint::black_box(acc);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = b;
}

/// `mlock` of the pages under `b`.
fn lock_range(b: &[u8]) -> std::io::Result<()> {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let start = b.as_ptr() as usize / page * page;
    let end = b.as_ptr() as usize + b.len();
    // SAFETY: the range covers mapped pages of `b` (rounded to page boundaries); mlock only pins
    // them.
    if unsafe { libc::mlock(start as *const libc::c_void, end - start) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Seconds per decode step of `layers` (`n_used` experts each, one token) with `threads` pinned
/// workers: the median of at least `reps` steps, and of as many more as fill
/// [`TIME_DECODE_MIN_SECS`] (at most [`TIME_DECODE_MAX_STEPS`]).
///
/// Like a real decode, the steps read their experts from RAM: each layer cycles through a pool of
/// `4 · n_used` experts, `n_used` new ones per step, so with 4 sample layers the working set
/// (~120 MiB for Qwen4-35B-A3B) is well above the last-level cache. A warm-up pass over the whole
/// pool faults its pages in (a cold page cache, right after boot, would otherwise time the disk
/// instead of the kernels and push decode onto the upload path) and lets the clocks ramp up. A
/// short best-of-two of the same 8 experts, as before, swung 60–600 µs per pair with the
/// governor and the load (`docs/bench/2026-12-18-calibration.md`).
pub fn time_decode(layers: &[ExpertLayer<'_>], n_used: usize, threads: usize, reps: usize) -> f64 {
    let cores = crate::threads::physical_cores();
    let pin = (threads <= cores.len()).then_some(&cores[..]);
    let cpu = CpuExperts::new(ThreadPool::new(threads, pin));
    let ne = layers.first().map_or(0, |l| l.n_embd());
    let x: Vec<f32> = (0..ne)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();
    let mut out = vec![0f32; n_used * ne];
    // Per layer, a pool of distinct experts (a fixed pseudo-random draw).
    let mut seed = 0x9e37_79b9u64;
    let pools: Vec<Vec<u32>> = layers
        .iter()
        .map(|l| {
            let n_expert = l.up.data.len() / l.up.expert_bytes();
            let want = (4 * n_used).min(n_expert);
            let mut pool: Vec<u32> = Vec::with_capacity(want);
            while pool.len() < want {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let e = (seed % n_expert as u64) as u32;
                if !pool.contains(&e) {
                    pool.push(e);
                }
            }
            pool
        })
        .collect();
    let mut pairs: Vec<Pair> = Vec::with_capacity(n_used);
    let mut step = |k: usize| {
        for (l, pool) in layers.iter().zip(&pools) {
            pairs.clear();
            let m = n_used.min(pool.len());
            for j in 0..m {
                pairs.push(Pair {
                    expert: pool[(k * m + j) % pool.len()],
                    token: 0,
                    slot: j as u32,
                });
            }
            cpu.run(l, &x, &pairs, &mut out);
        }
    };
    // Warm-up: every expert of every pool once.
    for k in 0..4 {
        step(k);
    }
    let mut times = Vec::new();
    let t_all = std::time::Instant::now();
    while times.len() < TIME_DECODE_MAX_STEPS
        && (times.len() < reps.max(1) || t_all.elapsed().as_secs_f64() < TIME_DECODE_MIN_SECS)
    {
        let t0 = std::time::Instant::now();
        step(times.len());
        times.push(t0.elapsed().as_secs_f64());
    }
    median(&mut times)
}

/// Least measuring time of [`time_decode`] (seconds).
pub const TIME_DECODE_MIN_SECS: f64 = 0.05;
/// Most steps [`time_decode`] times.
pub const TIME_DECODE_MAX_STEPS: usize = 256;

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::INFINITY;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// The fewest threads among `candidates` whose decode time is within `tolerance` (e.g. 0.05) of
/// the best: threads that do not speed up the experts are left to the rest of the engine
/// (APP.md §5.5 point 4). Returns the choice and every measurement.
pub fn calibrate_threads(
    layers: &[ExpertLayer<'_>],
    n_used: usize,
    candidates: &[usize],
    tolerance: f64,
) -> (usize, Vec<(usize, f64)>) {
    let times: Vec<(usize, f64)> = candidates
        .iter()
        .map(|&t| (t, time_decode(layers, n_used, t, 3)))
        .collect();
    let best = times.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
    let pick = times
        .iter()
        .filter(|t| t.1 <= best * (1.0 + tolerance))
        .map(|t| t.0)
        .min()
        .unwrap_or(1);
    (pick, times)
}

#[cfg(test)]
mod median_tests {
    use super::median;

    #[test]
    fn median_of_odd_even_and_empty() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&mut []), f64::INFINITY);
    }
}
