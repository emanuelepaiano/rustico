//! Lookup tables of the IQ formats as one `uint[]` buffer for GPU backends (Vulkan binding 3 of the
//! `mvt_*` shaders, the SYCL kernels' `tab`), built from the reference tables so they cannot drift.

use crate::tables as t;

/// Word offsets into the buffer, mirrored by the Vulkan shaders and `rustico-sycl/cpp/dequant.h`.
pub const KSIGNS: usize = 0;
pub const IQ2XXS: usize = 32;
pub const IQ2XS: usize = 544;
pub const IQ2S: usize = 1568;
pub const IQ3XXS: usize = 3616;
pub const IQ3S: usize = 3872;
pub const IQ1S: usize = 4384;
pub const WORDS: usize = 8480;

/// The table buffer contents (little-endian words).
pub fn iq_tables() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::with_capacity(WORDS);
    w.extend(
        t::KSIGNS_IQ2XS
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
    let mut grid64 = |g: &[u64]| {
        for v in g {
            w.push(*v as u32);
            w.push((*v >> 32) as u32);
        }
    };
    grid64(&t::IQ2XXS_GRID);
    grid64(&t::IQ2XS_GRID);
    grid64(&t::IQ2S_GRID);
    w.extend_from_slice(&t::IQ3XXS_GRID);
    w.extend_from_slice(&t::IQ3S_GRID);
    let mut grid64 = |g: &[u64]| {
        for v in g {
            w.push(*v as u32);
            w.push((*v >> 32) as u32);
        }
    };
    grid64(&t::IQ1S_GRID);
    assert_eq!(w.len(), WORDS);
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
