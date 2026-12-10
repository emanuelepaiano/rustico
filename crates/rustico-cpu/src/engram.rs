//! Rows of the Engram table (20 GiB, larger than what RAM can spare next to the model) read on
//! demand from the memory-mapped GGUF, with a budgeted row cache in RAM.
//!
//! - The table's pages are advised `MADV_RANDOM`: a miss faults in one page instead of a
//!   readahead window (the lookups are hashed, so neighbouring pages are useless).
//! - [`EngramRows::prefetch`] advises `MADV_WILLNEED` on the pages of the rows not cached, so the
//!   kernel reads them while the first layers run; [`EngramRows::read`] then copies them.
//! - Hit rows stay in a slab of `budget` bytes with CLOCK eviction (an LRU approximation with one
//!   reference bit per row): hot n-grams never touch the mapping again, and the pages of
//!   once-used rows stay on the kernel's inactive list, reclaimed before the experts' pages.

use std::collections::HashMap;

use rustico_gguf::GgmlType;

/// Row cache statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetched: u64,
}

pub struct EngramRows<'m> {
    ty: GgmlType,
    cols: usize,
    row_bytes: usize,
    data: &'m [u8],
    slab: Vec<u8>,
    /// Row held by each slot (`u32::MAX`: empty) and its reference bit.
    slot_row: Vec<u32>,
    referenced: Vec<bool>,
    index: HashMap<u32, u32>,
    hand: usize,
    pub stats: EngramStats,
}

impl<'m> EngramRows<'m> {
    /// Rows of `cols` values of type `ty` in `data` (`rows × row_bytes`), with a cache of at most
    /// `budget` bytes of rows.
    pub fn new(ty: GgmlType, cols: usize, data: &'m [u8], budget: usize) -> Self {
        let row_bytes = ty.row_bytes(cols as u64).unwrap_or(0) as usize;
        let slots = budget.checked_div(row_bytes).unwrap_or(0);
        advise(data, libc::MADV_RANDOM);
        Self {
            ty,
            cols,
            row_bytes,
            data,
            slab: vec![0; slots * row_bytes],
            slot_row: vec![u32::MAX; slots],
            referenced: vec![false; slots],
            index: HashMap::with_capacity(slots),
            hand: 0,
            stats: EngramStats::default(),
        }
    }

    pub fn rows(&self) -> usize {
        self.data.len().checked_div(self.row_bytes).unwrap_or(0)
    }

    fn row(&self, r: u32) -> &'m [u8] {
        let o = r as usize * self.row_bytes;
        &self.data[o..o + self.row_bytes]
    }

    /// Asks the kernel to start reading the pages of the uncached rows of `rows`.
    pub fn prefetch(&mut self, rows: &[u32]) {
        for &r in rows {
            if (r as usize) < self.rows() && !self.index.contains_key(&r) {
                advise(self.row(r), libc::MADV_WILLNEED);
                self.stats.prefetched += 1;
            }
        }
    }

    /// Dequantizes row `r` into `out` (`cols` f32), from the cache or the mapping.
    pub fn read(&mut self, r: u32, out: &mut [f32]) -> Result<(), String> {
        if r as usize >= self.rows() {
            return Err(format!("engram: row {r} ≥ {}", self.rows()));
        }
        let rb = self.row_bytes;
        let bytes: &[u8] = match self.index.get(&r) {
            Some(&s) => {
                self.stats.hits += 1;
                self.referenced[s as usize] = true;
                &self.slab[s as usize * rb..(s as usize + 1) * rb]
            }
            None => {
                self.stats.misses += 1;
                let src = self.row(r);
                match self.victim() {
                    Some(s) => {
                        if self.slot_row[s] != u32::MAX {
                            self.index.remove(&self.slot_row[s]);
                        }
                        self.slot_row[s] = r;
                        self.referenced[s] = false;
                        self.index.insert(r, s as u32);
                        let dst = &mut self.slab[s * rb..(s + 1) * rb];
                        dst.copy_from_slice(src);
                        dst
                    }
                    None => src,
                }
            }
        };
        rustico_quant::dequantize(self.ty, bytes, &mut out[..self.cols]).map_err(|e| e.to_string())
    }

    /// CLOCK: the first slot from the hand that is empty or not referenced since the last pass.
    fn victim(&mut self) -> Option<usize> {
        let n = self.slot_row.len();
        if n == 0 {
            return None;
        }
        loop {
            let s = self.hand;
            self.hand = (self.hand + 1) % n;
            if self.slot_row[s] == u32::MAX || !self.referenced[s] {
                return Some(s);
            }
            self.referenced[s] = false;
        }
    }
}

/// `madvise` on the pages that contain `b` (advice only: errors are ignored).
fn advise(b: &[u8], advice: libc::c_int) {
    if b.is_empty() {
        return;
    }
    let page = 4096usize;
    let start = b.as_ptr() as usize & !(page - 1);
    let end = (b.as_ptr() as usize + b.len()).next_multiple_of(page);
    // SAFETY: the range covers whole pages of a live mapping (`b` borrows from it for 'm); the
    // advices used (RANDOM, WILLNEED) never change its contents.
    unsafe {
        libc::madvise(start as *mut libc::c_void, end - start, advice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_returns_the_rows_and_evicts_with_clock() {
        // 6 rows of 32 Q8_0 values: d = 1, values row·32 + i (mod 100).
        let mut data = Vec::new();
        for r in 0..6u32 {
            data.extend_from_slice(&0x3c00u16.to_le_bytes());
            data.extend((0..32).map(|i| ((r * 32 + i) % 100) as u8));
        }
        let mut c = EngramRows::new(GgmlType::Q8_0, 32, &data, 2 * 34);
        let mut out = vec![0.0; 32];
        for r in [0u32, 1, 0, 2, 0, 3, 5, 5] {
            c.read(r, &mut out).unwrap();
            let want: Vec<f32> = (0..32).map(|i| ((r * 32 + i) % 100) as f32).collect();
            assert_eq!(out, want, "row {r}");
        }
        // 0, 1 miss; 0 hit; 2 evicts 1 (CLOCK clears 0's bit, takes 1); 0 hit; 3 evicts 2;
        // 5 miss, then hit.
        assert_eq!(c.stats.hits + c.stats.misses, 8);
        assert_eq!((c.stats.hits, c.stats.misses), (3, 5), "{:?}", c.stats);
        assert!(c.read(6, &mut out).is_err());
        c.prefetch(&[4, 99]);
        assert_eq!(c.stats.prefetched, 1);
    }

    #[test]
    fn zero_budget_reads_through() {
        let mut data = 0x3800u16.to_le_bytes().to_vec();
        data.extend([2u8; 32]);
        let mut c = EngramRows::new(GgmlType::Q8_0, 32, &data, 0);
        let mut out = vec![0.0; 32];
        c.read(0, &mut out).unwrap();
        c.read(0, &mut out).unwrap();
        assert_eq!(out, vec![1.0; 32]);
        assert_eq!(c.stats.misses, 2);
    }
}
