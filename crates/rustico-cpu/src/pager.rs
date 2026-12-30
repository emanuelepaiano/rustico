//! Moves parts of a mapped file in and out of RAM from a thread of its own: asking for a few MiB
//! takes milliseconds, which the thread that generates does not have.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};

use crate::engram::{let_go, read_ahead};

/// Requests waiting beyond which new ones are ignored.
const MAX_WAITING: usize = 256;

struct Request {
    start: usize,
    len: usize,
    read: bool,
}

pub struct Pager {
    requests: Sender<Request>,
    waiting: Arc<AtomicUsize>,
}

impl Pager {
    /// The thread ends with the value.
    pub fn new() -> std::io::Result<Self> {
        let (requests, inbox) = channel::<Request>();
        let waiting = Arc::new(AtomicUsize::new(0));
        let left = waiting.clone();
        std::thread::Builder::new()
            .name("pager".into())
            .spawn(move || {
                for r in inbox {
                    // SAFETY: the slice is only a range for `madvise`, never read: should the
                    // file be unmapped by now, the call fails or gives advice on whatever is
                    // there, which changes no contents.
                    let b = unsafe { std::slice::from_raw_parts(r.start as *const u8, r.len) };
                    if r.read {
                        read_ahead(b);
                    } else {
                        let_go(b);
                    }
                    left.fetch_sub(1, Ordering::Relaxed);
                }
            })?;
        Ok(Self { requests, waiting })
    }

    fn ask(&self, b: &[u8], read: bool) {
        if self.waiting.load(Ordering::Relaxed) >= MAX_WAITING {
            return;
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        // the thread only ends with `self`
        let _ = self.requests.send(Request {
            start: b.as_ptr() as usize,
            len: b.len(),
            read,
        });
    }

    /// Starts reading a mapped slice into RAM.
    pub fn read(&self, b: &[u8]) {
        self.ask(b, true);
    }

    /// Takes a mapped slice out of RAM.
    pub fn let_go(&self, b: &[u8]) {
        self.ask(b, false);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::engram::in_ram;

    #[test]
    fn a_slice_goes_out_of_ram_and_back() {
        let path = std::env::temp_dir().join(format!("rustico-pager-{}", std::process::id()));
        let data: Vec<u8> = (0..3u32 << 20).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // on disk: pages still to be written cannot leave
        file.sync_all().unwrap();
        // SAFETY: nobody changes the file while it is mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        assert!(map[..] == data[..]);
        assert!(in_ram(&map));
        let pager = Pager::new().unwrap();
        let becomes = |want: bool| {
            (0..500).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                in_ram(&map) == want
            })
        };
        pager.let_go(&map);
        // a file system in RAM keeps its pages: nothing more to see there
        if becomes(false) {
            pager.read(&map);
            assert!(becomes(true), "not read whole");
        }
        assert!(map[..] == data[..]);
        std::fs::remove_file(&path).unwrap();
    }
}
