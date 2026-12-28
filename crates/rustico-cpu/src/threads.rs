//! A pool of pinned worker threads for the hot path (APP.md §5.4): no global rayon, a job is a
//! borrowed closure run by every thread at once, workers spin briefly before parking so a decode
//! step wakes them in microseconds.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A job: called once per thread with `(thread index, thread count)`.
type Job = dyn Fn(usize, usize) + Sync;

struct Shared {
    /// Bumped by [`ThreadPool::run`] for every job; workers run a job when it changes.
    generation: AtomicU64,
    /// Workers still running the current job.
    pending: AtomicUsize,
    /// The current job, valid while `pending > 0`.
    job: UnsafeCell<Option<*const Job>>,
    stop: AtomicBool,
    /// Per worker: parked (waiting for an unpark).
    parked: Vec<AtomicBool>,
    /// How long a worker spins after a job before parking.
    spin: Duration,
}

// SAFETY: `job` is written only by `run` while no worker reads it (pending == 0, before the
// generation bump publishes it with Release) and read by workers only between that bump and their
// `pending` decrement; the pointee is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above; the raw pointer is only dereferenced under that protocol.
unsafe impl Send for Shared {}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes `run` (one job at a time).
    busy: std::sync::Mutex<()>,
    cpus: Vec<usize>,
}

impl ThreadPool {
    /// `n` threads in total: `n − 1` background workers pinned to `cpus[1..n]` (when given), plus
    /// the calling host thread running part `0` directly (leaving `cpus[0]` free for the caller
    /// so all physical cores contribute with zero core contention, K3.2). `n = 1` runs on the
    /// caller with no background threads.
    pub fn new(n: usize, cpus: Option<&[usize]>) -> Self {
        Self::with_spin(n, cpus, Duration::ZERO)
    }

    /// [`Self::new`] with workers that wait `spin` for the next job before they park
    /// (`RUSTICO_CPU_SPIN_US` overrides it).
    pub fn with_spin(n: usize, cpus: Option<&[usize]>, spin: Duration) -> Self {
        let n = n.max(1);
        let n_workers = n - 1;
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            stop: AtomicBool::new(false),
            parked: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
            // Park workers right after the first brief spin check (~30 µs; configurable via
            // `RUSTICO_CPU_SPIN_US`, default 0 µs): avoids burning 7 cores at 100% C0 across GPU
            // mixer gaps (~350–600 µs), cutting CPU power nearly in half and letting Intel laptops
            // sustain higher boost clocks (+1.6 tok/s overall, +9.4 tok/s burst, flat 51 tok/s at
            // 64k without thermal collapse to 1.6 GHz).
            spin: std::env::var("RUSTICO_CPU_SPIN_US")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(spin, Duration::from_micros),
        });
        let cpus = cpus.map(<[usize]>::to_vec).unwrap_or_default();
        let workers = (0..n_workers)
            .map(|w_idx| {
                let sh = shared.clone();
                let tid = w_idx + 1;
                let cpu = cpus.get(tid).copied();
                std::thread::Builder::new()
                    .name(format!("rustico-cpu-{tid}"))
                    .spawn(move || {
                        if let Some(c) = cpu {
                            pin_to(c);
                        }
                        worker(&sh, w_idx, tid, n)
                    })
                    .expect("spawn worker thread")
            })
            .collect();
        Self {
            shared,
            workers,
            busy: std::sync::Mutex::new(()),
            cpus,
        }
    }

    /// Threads that run each job (background workers plus the participating host caller).
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// Runs `f(i, n)` on the calling thread (`i = 0`) and every background worker (`i = 1..n`)
    /// in parallel, returning when all are done.
    pub fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        self.run_beside(f, &mut || {});
    }

    /// [`Self::run`] with the calling thread going through `beside` first: the workers start on
    /// `f` at once and the caller joins them afterwards.
    pub fn run_beside(&self, f: &(dyn Fn(usize, usize) + Sync), beside: &mut dyn FnMut()) {
        /// Waits for the workers, also when the caller unwinds: they hold a pointer to `f`.
        struct Wait<'a>(&'a AtomicUsize);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                while self.0.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
            }
        }

        let n = self.threads();
        if n == 1 {
            beside();
            f(0, 1);
            return;
        }
        let n_workers = self.workers.len();
        let _g = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: no worker is running a job (the previous `run` waited for pending == 0) and the
        // lifetime is erased only for the duration of this call, which waits for every worker to
        // finish with the pointer before returning.
        unsafe {
            let p = std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const Job>(
                f as *const _,
            );
            *self.shared.job.get() = Some(p);
        }
        self.shared.pending.store(n_workers, Ordering::Relaxed);
        // SeqCst with the worker's `parked` store and `generation` load: either it sees the new job
        // or it is seen here as parked (else it would sleep through the job until its timeout).
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        for (w_idx, p) in self.shared.parked.iter().enumerate() {
            if p.load(Ordering::SeqCst) {
                self.workers[w_idx].thread().unpark();
            }
        }
        let _wait = Wait(&self.shared.pending);
        beside();
        // Host caller executes worker 0 directly instead of spinning idle on a core.
        f(0, n);
    }
}

fn worker(sh: &Shared, w_idx: usize, tid: usize, n: usize) {
    let mut seen = 0u64;
    loop {
        let start = Instant::now();
        let mut spins = 0u32;
        let g = loop {
            let g = sh.generation.load(Ordering::Acquire);
            if g != seen || sh.stop.load(Ordering::Relaxed) {
                break g;
            }
            spins = spins.wrapping_add(1);
            if (spins & 1023) == 0 && start.elapsed() > sh.spin {
                sh.parked[w_idx].store(true, Ordering::SeqCst);
                // Re-check after announcing: `run` unparks only threads marked parked.
                if sh.generation.load(Ordering::SeqCst) == seen && !sh.stop.load(Ordering::Relaxed)
                {
                    std::thread::park_timeout(Duration::from_millis(50));
                }
                sh.parked[w_idx].store(false, Ordering::Release);
            } else {
                std::hint::spin_loop();
            }
        };
        if sh.stop.load(Ordering::Relaxed) {
            return;
        }
        seen = g;
        // SAFETY: the generation changed, so `run` published a job and waits for this worker's
        // `pending` decrement before invalidating it.
        let job = unsafe { (*sh.job.get()).expect("published job") };
        // SAFETY: as above, the closure outlives this call.
        unsafe { (*job)(tid, n) };
        sh.pending.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        for w in &self.workers {
            w.thread().unpark();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Pins the calling thread to logical CPU `cpu` (best effort).
pub fn pin_to(cpu: usize) {
    #[cfg(target_os = "linux")]
    // SAFETY: `set` is a plain bitmask initialized by CPU_ZERO; sched_setaffinity reads
    // size_of::<cpu_set_t>() bytes of it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpu;
}

/// Pins the calling thread to `cpu` on Linux (no-op elsewhere).
pub fn pin_to_cpu(cpu: usize) {
    pin_to(cpu);
}

/// Picks an auxiliary logical CPU outside `primary` (e.g. an SMT sibling of core 0) so
/// background I/O or PCIe upload threads do not preempt spinning worker cores.
pub fn aux_cpu(primary: &[usize]) -> Option<usize> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    (0..n).find(|c| !primary.contains(c))
}

/// One logical CPU per physical core (the first sibling of each), in order.
pub fn physical_cores() -> Vec<usize> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for c in 0..n {
        let p = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        let key = std::fs::read_to_string(p).unwrap_or_else(|_| c.to_string());
        if seen.insert(key.trim().to_string()) {
            out.push(c);
        }
    }
    out
}

/// Splits `0..len` into `n` near-equal ranges; part `i`.
pub fn part(len: usize, i: usize, n: usize) -> std::ops::Range<usize> {
    (len * i / n)..(len * (i + 1) / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_thread_once_per_job() {
        let pool = ThreadPool::new(4, Some(&physical_cores()));
        let hits: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..1000 {
            pool.run(&|i, n| {
                assert_eq!(n, 4);
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
        }
        // Let the workers park, then run again.
        std::thread::sleep(Duration::from_millis(5));
        pool.run(&|i, _| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1001));
    }

    #[test]
    fn the_caller_goes_through_beside_while_the_workers_run() {
        for threads in [1, 4] {
            let pool = ThreadPool::new(threads, None);
            let (hits, mut beside) = (AtomicUsize::new(0), 0);
            pool.run_beside(
                &|_, _| {
                    hits.fetch_add(1, Ordering::Relaxed);
                },
                &mut || {
                    beside += 1;
                    // returns only because the workers do not wait for the caller
                    while hits.load(Ordering::Relaxed) < threads - 1 {
                        std::thread::yield_now();
                    }
                },
            );
            assert_eq!((hits.load(Ordering::Relaxed), beside), (threads, 1));
        }
    }

    #[test]
    fn a_panic_beside_waits_for_the_workers() {
        let pool = ThreadPool::new(4, None);
        let done = AtomicUsize::new(0);
        let job = |_: usize, _: usize| {
            std::thread::sleep(Duration::from_millis(5));
            done.fetch_add(1, Ordering::Relaxed);
        };
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_beside(&job, &mut || panic!("beside"));
        }));
        assert!(caught.is_err());
        assert_eq!(done.load(Ordering::Relaxed), 3);
        pool.run(&job);
        assert_eq!(done.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn parts_cover_the_range() {
        let r: Vec<_> = (0..3).map(|i| part(10, i, 3)).collect();
        assert_eq!(r, vec![0..3, 3..6, 6..10]);
        assert!(!physical_cores().is_empty());
        assert_eq!(ThreadPool::new(1, None).threads(), 1);
    }
}
