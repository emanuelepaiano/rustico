//! Prefix cache, L2 tier (disk): one file per block under `<dir>/<tag>/<key>.rkvb`.
//!
//! The directory name is the *tag*: a hash of everything that makes a cached block valid for a
//! run (model files, KV types, block size, format version), so a different model or a different
//! `--cache-type-k` simply finds an empty directory. The header repeats the tag and the key and
//! a trailing checksum covers the whole file: a truncated or damaged file reads as a miss.
//!
//! Files are written by a background thread through a short queue (when the disk cannot keep
//! up the producer waits: a dropped block in the middle would cut the chain for every later
//! one) to a temporary name and renamed, so a reader never sees a partial file. The directory is pruned oldest-first to `max_bytes`.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::JoinHandle;

const MAGIC: &[u8; 4] = b"RKVB";
/// Version of the file layout (part of the tag, too).
pub const FORMAT_VERSION: u32 = 1;
const EXT: &str = "rkvb";

/// A cached block as stored on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockFile {
    pub key: u64,
    pub parent: Option<u64>,
    pub tokens: Vec<u32>,
    pub payload: Vec<u8>,
    pub checkpoint: Vec<u8>,
}

/// Counters of the tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskStats {
    pub written_blocks: u64,
    pub written_bytes: u64,
    /// Blocks not written because the writer had stopped.
    pub dropped_blocks: u64,
    pub read_hits: u64,
    pub read_misses: u64,
    pub pruned_files: u64,
}

#[derive(Default)]
struct Counters {
    written_blocks: AtomicU64,
    written_bytes: AtomicU64,
    dropped_blocks: AtomicU64,
    read_hits: AtomicU64,
    read_misses: AtomicU64,
    pruned_files: AtomicU64,
}

enum Job {
    Put(Box<BlockFile>),
    Flush(mpsc::Sender<()>),
}

pub struct DiskCache {
    dir: PathBuf,
    tag: u64,
    block: usize,
    compress: bool,
    tx: Option<SyncSender<Job>>,
    writer: Option<JoinHandle<()>>,
    counters: Arc<Counters>,
}

/// FNV-1a 64 over `data`, continuing `h`.
pub fn fnv64(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Hash of the strings that identify a cache (see the module docs).
pub fn tag_of(parts: &[&str]) -> u64 {
    let mut h = fnv64(0xcbf2_9ce4_8422_2325, &FORMAT_VERSION.to_le_bytes());
    for p in parts {
        h = fnv64(h, &(p.len() as u64).to_le_bytes());
        h = fnv64(h, p.as_bytes());
    }
    h
}

impl DiskCache {
    /// Opens (creating it) the tier under `dir`. `max_bytes` bounds the directory (0: no limit);
    /// `compress` needs the `zstd` feature (ignored without it).
    pub fn open(
        dir: &Path,
        tag: u64,
        block_tokens: usize,
        max_bytes: u64,
        compress: bool,
    ) -> io::Result<Self> {
        let dir = dir.join(format!("{tag:016x}"));
        fs::create_dir_all(&dir)?;
        let counters = Arc::new(Counters::default());
        let (tx, rx) = mpsc::sync_channel::<Job>(2);
        let compress = compress && cfg!(feature = "zstd");
        let (wd, wc) = (dir.clone(), counters.clone());
        let writer = std::thread::Builder::new()
            .name("rustico-kv-disk".into())
            .spawn(move || {
                let mut since_prune = 0u32;
                prune(&wd, max_bytes, &wc);
                for job in rx {
                    match job {
                        Job::Put(b) => {
                            let bytes = encode(&b, tag, block_tokens, compress);
                            if write_atomic(&wd, b.key, &bytes).is_ok() {
                                wc.written_blocks.fetch_add(1, Ordering::Relaxed);
                                wc.written_bytes
                                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            }
                            since_prune += 1;
                            if since_prune >= 8 {
                                since_prune = 0;
                                prune(&wd, max_bytes, &wc);
                            }
                        }
                        Job::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })?;
        Ok(Self {
            dir,
            tag,
            block: block_tokens,
            compress,
            tx: Some(tx),
            writer: Some(writer),
            counters,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn compressed(&self) -> bool {
        self.compress
    }

    fn path(&self, key: u64) -> PathBuf {
        self.dir.join(format!("{key:016x}.{EXT}"))
    }

    /// Queues `b` for writing (waits while the queue is full); counted as dropped only if the
    /// writer thread is gone.
    pub fn put(&self, b: BlockFile) {
        let Some(tx) = &self.tx else { return };
        if tx.send(Job::Put(Box::new(b))).is_err() {
            self.counters.dropped_blocks.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Waits until everything queued so far is on disk.
    pub fn flush(&self) {
        let Some(tx) = &self.tx else { return };
        let (ack, wait) = mpsc::channel();
        if tx.send(Job::Flush(ack)).is_ok() {
            let _ = wait.recv();
        }
    }

    /// Whether a file for `key` exists (not validated).
    pub fn has(&self, key: u64) -> bool {
        self.path(key).is_file()
    }

    /// Reads and validates the block `key`.
    pub fn get(&self, key: u64) -> Option<BlockFile> {
        let r = fs::read(self.path(key))
            .ok()
            .and_then(|d| decode(&d, self.tag, self.block, key));
        let c = if r.is_some() {
            &self.counters.read_hits
        } else {
            &self.counters.read_misses
        };
        c.fetch_add(1, Ordering::Relaxed);
        r
    }

    pub fn stats(&self) -> DiskStats {
        let c = &self.counters;
        DiskStats {
            written_blocks: c.written_blocks.load(Ordering::Relaxed),
            written_bytes: c.written_bytes.load(Ordering::Relaxed),
            dropped_blocks: c.dropped_blocks.load(Ordering::Relaxed),
            read_hits: c.read_hits.load(Ordering::Relaxed),
            read_misses: c.read_misses.load(Ordering::Relaxed),
            pruned_files: c.pruned_files.load(Ordering::Relaxed),
        }
    }
}

impl Drop for DiskCache {
    fn drop(&mut self) {
        self.tx = None; // ends the writer's loop once the queue is drained
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

fn write_atomic(dir: &Path, key: u64, bytes: &[u8]) -> io::Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!(
        ".{key:016x}.{}.{}.tmp",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = fs::File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_data().ok();
    drop(f);
    fs::rename(&tmp, dir.join(format!("{key:016x}.{EXT}"))).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Deletes the oldest files until the directory is within `max_bytes` (0: unlimited), and any
/// leftover temporary file.
fn prune(dir: &Path, max_bytes: u64, c: &Counters) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut files = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        match p.extension().and_then(|x| x.to_str()) {
            Some("tmp") => {
                let _ = fs::remove_file(&p);
            }
            Some(EXT) => {
                if let Ok(m) = e.metadata() {
                    files.push((m.modified().ok(), m.len(), p));
                }
            }
            _ => {}
        }
    }
    if max_bytes == 0 {
        return;
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.0);
    for (_, len, p) in files {
        if total <= max_bytes {
            break;
        }
        if fs::remove_file(&p).is_ok() {
            total -= len;
            c.pruned_files.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn put_blob(out: &mut Vec<u8>, raw: &[u8], compress: bool) {
    #[cfg(feature = "zstd")]
    if compress && let Ok(z) = zstd::bulk::compress(raw, 3) {
        out.push(1);
        out.extend((raw.len() as u64).to_le_bytes());
        out.extend((z.len() as u64).to_le_bytes());
        out.extend(z);
        return;
    }
    let _ = compress;
    out.push(0);
    out.extend((raw.len() as u64).to_le_bytes());
    out.extend((raw.len() as u64).to_le_bytes());
    out.extend_from_slice(raw);
}

fn encode(b: &BlockFile, tag: u64, block: usize, compress: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + b.payload.len() + b.checkpoint.len());
    out.extend(MAGIC);
    out.extend(FORMAT_VERSION.to_le_bytes());
    out.extend(tag.to_le_bytes());
    out.extend((block as u32).to_le_bytes());
    out.extend(b.key.to_le_bytes());
    out.push(b.parent.is_some() as u8);
    out.extend(b.parent.unwrap_or(0).to_le_bytes());
    out.extend((b.tokens.len() as u32).to_le_bytes());
    out.extend(b.tokens.iter().flat_map(|t| t.to_le_bytes()));
    put_blob(&mut out, &b.payload, compress);
    put_blob(&mut out, &b.checkpoint, compress);
    let sum = fnv64(0xcbf2_9ce4_8422_2325, &out);
    out.extend(sum.to_le_bytes());
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn blob(&mut self) -> Option<Vec<u8>> {
        let kind = self.u8()?;
        let raw_len = usize::try_from(self.u64()?).ok()?;
        let stored = usize::try_from(self.u64()?).ok()?;
        let data = self.take(stored)?;
        match kind {
            0 if stored == raw_len => Some(data.to_vec()),
            #[cfg(feature = "zstd")]
            1 => zstd::bulk::decompress(data, raw_len)
                .ok()
                .filter(|v| v.len() == raw_len),
            _ => None,
        }
    }
}

fn decode(data: &[u8], tag: u64, block: usize, key: u64) -> Option<BlockFile> {
    let (body, sum) = data.split_last_chunk::<8>()?;
    if u64::from_le_bytes(*sum) != fnv64(0xcbf2_9ce4_8422_2325, body) {
        return None;
    }
    let mut r = Reader(body);
    if r.take(4)? != MAGIC || r.u32()? != FORMAT_VERSION || r.u64()? != tag {
        return None;
    }
    if r.u32()? as usize != block || r.u64()? != key {
        return None;
    }
    let has_parent = r.u8()? != 0;
    let parent = r.u64()?;
    let n = r.u32()? as usize;
    if n != block {
        return None;
    }
    let tokens = r
        .take(4 * n)?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let payload = r.blob()?;
    let checkpoint = r.blob()?;
    r.0.is_empty().then_some(BlockFile {
        key,
        parent: has_parent.then_some(parent),
        tokens,
        payload,
        checkpoint,
    })
}

/// A whole sequence saved by a client (`POST /slots/{id}?action=save`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotFile {
    /// Every position of the sequence, in order.
    pub tokens: Vec<u32>,
    pub payload: Vec<u8>,
    pub checkpoint: Vec<u8>,
}

const SLOT_MAGIC: &[u8; 4] = b"RKVS";

/// Writes `f` to `path` (atomically); returns the file size.
pub fn write_slot(path: &Path, tag: u64, f: &SlotFile, compress: bool) -> io::Result<u64> {
    let mut out = Vec::with_capacity(64 + f.payload.len() + f.checkpoint.len());
    out.extend(SLOT_MAGIC);
    out.extend(FORMAT_VERSION.to_le_bytes());
    out.extend(tag.to_le_bytes());
    out.extend((f.tokens.len() as u64).to_le_bytes());
    out.extend(f.tokens.iter().flat_map(|t| t.to_le_bytes()));
    put_blob(&mut out, &f.payload, compress && cfg!(feature = "zstd"));
    put_blob(&mut out, &f.checkpoint, compress && cfg!(feature = "zstd"));
    let sum = fnv64(0xcbf2_9ce4_8422_2325, &out);
    out.extend(sum.to_le_bytes());
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, &out)?;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    Ok(out.len() as u64)
}

/// Reads a file written by [`write_slot`] with the same `tag`.
pub fn read_slot(path: &Path, tag: u64) -> io::Result<SlotFile> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let data = fs::read(path)?;
    let (body, sum) = data
        .split_last_chunk::<8>()
        .ok_or_else(|| bad("too short"))?;
    if u64::from_le_bytes(*sum) != fnv64(0xcbf2_9ce4_8422_2325, body) {
        return Err(bad("checksum mismatch (damaged or truncated file)"));
    }
    let mut r = Reader(body);
    if r.take(4) != Some(SLOT_MAGIC.as_slice()) || r.u32() != Some(FORMAT_VERSION) {
        return Err(bad("not a slot file of this version"));
    }
    if r.u64() != Some(tag) {
        return Err(bad("saved for another model or KV configuration"));
    }
    let parsed = (|| {
        let n = usize::try_from(r.u64()?).ok()?;
        let tokens = r
            .take(n.checked_mul(4)?)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let payload = r.blob()?;
        let checkpoint = r.blob()?;
        r.0.is_empty().then_some(SlotFile {
            tokens,
            payload,
            checkpoint,
        })
    })();
    parsed.ok_or_else(|| bad("malformed"))
}

/// A scratch directory for the tests of this module and of the crates that use it.
#[doc(hidden)]
pub fn scratch_dir(name: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!(
        "rustico-kv-{name}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("scratch dir");
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(key: u64, parent: Option<u64>, fill: u8) -> BlockFile {
        BlockFile {
            key,
            parent,
            tokens: vec![1, 2, 3, 4],
            payload: vec![fill; 1000],
            checkpoint: vec![fill ^ 0xff; 300],
        }
    }

    #[test]
    fn round_trip_and_validation() {
        let dir = scratch_dir("rt");
        for compress in [false, true] {
            let d = DiskCache::open(&dir, 42, 4, 0, compress).unwrap();
            let b = block(7, None, 9);
            d.put(b.clone());
            d.put(block(8, Some(7), 3));
            d.flush();
            assert_eq!(d.get(7), Some(b));
            assert_eq!(d.get(8).unwrap().parent, Some(7));
            assert!(d.get(9).is_none());
            assert!(d.has(7) && !d.has(9));
            let s = d.stats();
            assert_eq!((s.written_blocks, s.read_hits, s.read_misses), (2, 2, 1));
        }
        // Another tag or another block size is another directory / refused.
        let other = DiskCache::open(&dir, 43, 4, 0, false).unwrap();
        assert!(other.get(7).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_or_foreign_files_are_misses() {
        let dir = scratch_dir("bad");
        let d = DiskCache::open(&dir, 1, 4, 0, false).unwrap();
        d.put(block(5, None, 1));
        d.flush();
        let p = d.path(5);
        let good = fs::read(&p).unwrap();
        // Bit flip, truncation, and a file of the right name with another key's content.
        let mut flipped = good.clone();
        flipped[good.len() / 2] ^= 1;
        fs::write(&p, &flipped).unwrap();
        assert!(d.get(5).is_none());
        fs::write(&p, &good[..good.len() - 3]).unwrap();
        assert!(d.get(5).is_none());
        fs::write(&p, &good).unwrap();
        assert!(d.get(5).is_some());
        fs::copy(&p, d.path(6)).unwrap();
        assert!(d.get(6).is_none(), "key in the header must match");
        // Wrong block size.
        assert!(decode(&good, 1, 8, 5).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_removes_oldest_to_fit() {
        let dir = scratch_dir("prune");
        let d = DiskCache::open(&dir, 2, 4, 0, false).unwrap();
        for k in 0..6u64 {
            d.put(block(k, None, k as u8));
            d.flush();
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        let one = fs::metadata(d.path(0)).unwrap().len();
        drop(d);
        // Reopening with room for three files prunes the three oldest.
        let d = DiskCache::open(&dir, 2, 4, 3 * one + 10, false).unwrap();
        d.flush();
        let left: Vec<u64> = (0..6).filter(|&k| d.has(k)).collect();
        assert_eq!(left, vec![3, 4, 5]);
        assert_eq!(d.stats().pruned_files, 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slot_files_round_trip_and_reject_foreign_ones() {
        let dir = scratch_dir("slot");
        let f = SlotFile {
            tokens: vec![5, 6, 7],
            payload: vec![1; 500],
            checkpoint: vec![2; 50],
        };
        let p = dir.join("a.bin");
        for compress in [false, true] {
            write_slot(&p, 9, &f, compress).unwrap();
            assert_eq!(read_slot(&p, 9).unwrap(), f);
        }
        assert!(read_slot(&p, 10).is_err(), "other tag");
        let mut d = fs::read(&p).unwrap();
        d[10] ^= 1;
        fs::write(&p, d).unwrap();
        assert!(read_slot(&p, 9).is_err(), "damaged");
        assert!(read_slot(&dir.join("missing"), 9).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tag_depends_on_every_part() {
        assert_ne!(tag_of(&["a", "b"]), tag_of(&["ab"]));
        assert_ne!(tag_of(&["a"]), tag_of(&["b"]));
        assert_eq!(tag_of(&["a", "b"]), tag_of(&["a", "b"]));
    }
}
