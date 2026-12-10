//! Engram access statistics persisted between runs: `(row, reads)` of the hottest rows, used to
//! warm the RAM row cache at start-up (the table, 20 GiB, stays on disk).
//!
//! Counts of the previous file are halved when loaded: recent runs weigh more, and rows that
//! stopped being used fade out instead of keeping their place forever.

use std::fs;
use std::io;
use std::path::Path;

use crate::disk::fnv64;

const MAGIC: &[u8; 4] = b"RKES";
const VERSION: u32 = 1;

/// Writes `rows` (`(row, reads)`) for the model identified by `tag`, atomically.
pub fn save(path: &Path, tag: u64, rows: &[(u32, u32)]) -> io::Result<()> {
    let mut out = Vec::with_capacity(24 + 8 * rows.len());
    out.extend(MAGIC);
    out.extend(VERSION.to_le_bytes());
    out.extend(tag.to_le_bytes());
    out.extend((rows.len() as u64).to_le_bytes());
    for &(r, c) in rows {
        out.extend(r.to_le_bytes());
        out.extend(c.to_le_bytes());
    }
    let sum = fnv64(0xcbf2_9ce4_8422_2325, &out);
    out.extend(sum.to_le_bytes());
    if let Some(d) = path.parent() {
        fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, &out)?;
    fs::rename(&tmp, path)
}

/// Reads a file written by [`save`] for the same `tag`, counts halved (at least 1); `None` if
/// it is missing, damaged or for another model.
pub fn load(path: &Path, tag: u64) -> Option<Vec<(u32, u32)>> {
    let data = fs::read(path).ok()?;
    let (body, sum) = data.split_last_chunk::<8>()?;
    if u64::from_le_bytes(*sum) != fnv64(0xcbf2_9ce4_8422_2325, body) {
        return None;
    }
    let rest = body.strip_prefix(MAGIC.as_slice())?;
    let (v, rest) = rest.split_first_chunk::<4>()?;
    let (t, rest) = rest.split_first_chunk::<8>()?;
    let (n, rest) = rest.split_first_chunk::<8>()?;
    if u32::from_le_bytes(*v) != VERSION || u64::from_le_bytes(*t) != tag {
        return None;
    }
    let n = usize::try_from(u64::from_le_bytes(*n)).ok()?;
    if rest.len() != n.checked_mul(8)? {
        return None;
    }
    Some(
        rest.chunks_exact(8)
            .map(|c| {
                let r = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let k = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                (r, (k / 2).max(1))
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_halves_counts_and_checks_the_tag() {
        let dir = crate::disk::scratch_dir("engstats");
        let p = dir.join("sub/e.stats");
        save(&p, 5, &[(10, 100), (7, 1), (99, 3)]).unwrap();
        assert_eq!(load(&p, 5), Some(vec![(10, 50), (7, 1), (99, 1)]));
        assert_eq!(load(&p, 6), None);
        let mut d = fs::read(&p).unwrap();
        d[20] ^= 1;
        fs::write(&p, d).unwrap();
        assert_eq!(load(&p, 5), None);
        assert_eq!(load(&dir.join("missing"), 5), None);
        let _ = fs::remove_dir_all(&dir);
    }
}
