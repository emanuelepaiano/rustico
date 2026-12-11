//! Helpers shared by the hardware tests and benchmarks.

use crate::{DeviceInfo, VkDevice, enumerate};

/// The device named by `RUSTICO_VK_DEVICE` (index), else the first discrete Intel one, else the
/// first discrete one.
pub fn pick() -> Option<VkDevice> {
    let all: Vec<DeviceInfo> = enumerate().ok()?;
    let i = std::env::var("RUSTICO_VK_DEVICE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| {
            all.iter()
                .find(|d| d.discrete && d.vendor_id == 0x8086)
                .map(|d| d.index)
        })
        .or_else(|| all.iter().find(|d| d.discrete).map(|d| d.index))?;
    VkDevice::open(i).ok()
}

/// A deterministic xorshift generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in [-1, 1).
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// `rows × cols` random Q8_0 weights as GGUF bytes (scales are exact f16 values near 0.01).
pub fn random_q8_0(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let nb = rows * cols / 32;
    let mut out = Vec::with_capacity(nb * 34);
    for _ in 0..nb {
        let scale: u16 = 0x2000 | (rng.next_u64() & 0x03FF) as u16 | 0x0400; // 2^-12 .. 2^-8 range
        out.extend_from_slice(&scale.to_le_bytes());
        for _ in 0..32 {
            out.push((rng.next_u64() >> 33) as u8);
        }
    }
    out
}
