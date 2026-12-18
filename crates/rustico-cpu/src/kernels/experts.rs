//! Routed experts on the CPU, reading the quantized GGUF blocks where they lie (the model's mmap
//! or a hugepage copy): `y = down_e · (silu(gate_e · x) ⊙ up_e · x)` for (expert, token) pairs.
//!
//! The rows of all requested experts are split evenly over the pool's threads in two phases
//! (gate + up, then down); each row is dotted with every token routed to its expert while it is
//! in cache. Workspaces grow to the largest request and are reused.

use std::sync::Mutex;

use rustico_gguf::GgmlType;
use rustico_quant::QK_K;

use super::{BlockQ8K, DotFn, dot_fn, quantize_q8k};
use crate::threads::{ThreadPool, part};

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
    /// Per pair: gate then up (`2 × ff`), then the activations quantized.
    gu: Vec<f32>,
    aq: Vec<BlockQ8K>,
    /// Groups: (expert, first pair, pair count), pairs sorted by expert.
    groups: Vec<(usize, usize, usize)>,
    pairs: Vec<Pair>,
}

/// Software prefetch of the next row (`len` bytes at `p`) into the caches.
#[inline]
fn prefetch(p: &[u8]) {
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

/// Raw pointer shared by the threads of one phase, each writing disjoint indices.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: every thread writes a disjoint set of indices (its rows of a phase), and `run` returns
// only after all threads are done.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

impl Out {
    /// The pointer (a method, so closures capture the whole `Sync` wrapper).
    fn at(self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// Rows ahead prefetched (gate/up rows; twice as many of the shorter down rows).
const PREFETCH_ROWS: usize = 2;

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

    /// For each pair: `out[slot] = FFN_expert(x[token])` (`x`: tokens × n_embd, `out`: slots ×
    /// n_embd). The layer must have passed [`ExpertLayer::check`].
    pub fn run(&self, l: &ExpertLayer<'_>, x: &[f32], pairs: &[Pair], out: &mut [f32]) {
        if pairs.is_empty() {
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
        w.gu.resize(np * 2 * ff, 0.0);
        w.aq.resize(np * bf, BlockQ8K::default());

        let (fg, fu, fd): (DotFn, DotFn, DotFn) = (
            dot_fn(l.gate.ty).expect("checked"),
            dot_fn(l.up.ty).expect("checked"),
            dot_fn(l.down.ty).expect("checked"),
        );
        let (rbg, rbu, rbd) = (l.gate.row_bytes(), l.up.row_bytes(), l.down.row_bytes());

        // Phase 1: rows of gate and up of every group, 2·ff per group.
        {
            let (groups, pairs, xq) = (&w.groups, &w.pairs, &w.xq);
            let gu = Out(w.gu.as_mut_ptr());
            let total = groups.len() * 2 * ff;
            self.pool.run(&|t, n| {
                for r in part(total, t, n) {
                    let (g, rr) = (r / (2 * ff), r % (2 * ff));
                    let (e, p0, cnt) = groups[g];
                    let (row, f, off) = if rr < ff {
                        (&l.gate.expert(e)[rr * rbg..(rr + 1) * rbg], fg, rr)
                    } else {
                        let k = rr - ff;
                        (&l.up.expert(e)[k * rbu..(k + 1) * rbu], fu, rr)
                    };
                    if rr + PREFETCH_ROWS < ff {
                        let k = rr + PREFETCH_ROWS;
                        prefetch(&l.gate.expert(e)[k * rbg..(k + 1) * rbg]);
                    } else if rr + PREFETCH_ROWS < 2 * ff {
                        let k = rr + PREFETCH_ROWS - ff;
                        prefetch(&l.up.expert(e)[k * rbu..(k + 1) * rbu]);
                    }
                    for (j, p) in pairs[p0..p0 + cnt].iter().enumerate() {
                        let tok = p.token as usize;
                        let v = f(row, &xq[tok * bx..(tok + 1) * bx]);
                        // SAFETY: index (p0 + j)·2ff + off < np·2ff; row r is this thread's.
                        unsafe { *gu.at((p0 + j) * 2 * ff + off) = v };
                    }
                }
            });
        }
        // SwiGLU and quantization of each pair's activations.
        for (p, aq) in w.gu.chunks_exact_mut(2 * ff).zip(w.aq.chunks_exact_mut(bf)) {
            let (g, u) = p.split_at_mut(ff);
            for (g, &u) in g.iter_mut().zip(u.iter()) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
            quantize_q8k(g, aq);
        }
        // Phase 2: rows of down of every group, n_embd per group.
        {
            let (groups, pairs, aq) = (&w.groups, &w.pairs, &w.aq);
            let o = Out(out.as_mut_ptr());
            let total = groups.len() * ne;
            self.pool.run(&|t, n| {
                for r in part(total, t, n) {
                    let (g, rr) = (r / ne, r % ne);
                    let (e, p0, cnt) = groups[g];
                    let row = &l.down.expert(e)[rr * rbd..(rr + 1) * rbd];
                    if rr + 2 * PREFETCH_ROWS < ne {
                        let k = rr + 2 * PREFETCH_ROWS;
                        prefetch(&l.down.expert(e)[k * rbd..(k + 1) * rbd]);
                    }
                    for (j, p) in pairs[p0..p0 + cnt].iter().enumerate() {
                        let a = &aq[(p0 + j) * bf..(p0 + j + 1) * bf];
                        // SAFETY: slot < n_slot (checked) and each (slot, row) is written by the
                        // thread owning row r only (pairs have distinct slots).
                        unsafe { *o.at(p.slot as usize * ne + rr) = fd(row, a) };
                    }
                }
            });
        }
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
