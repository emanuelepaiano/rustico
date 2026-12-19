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

/// A valid f16 near 2^-12 .. 2^-8 (never NaN/inf).
fn small_f16(rng: &mut Rng) -> [u8; 2] {
    let bits: u16 =
        0x0C00 | 0x0400 | (rng.next_u64() & 0x03FF) as u16 | (((rng.next_u64() & 3) as u16) << 10);
    bits.to_le_bytes()
}

/// `rows × cols` random weights of GGUF type `name` (`q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`, `bf16`,
/// `f32`) as file bytes, with valid f16 scales; also returns the block size in bytes and values.
pub fn random_weights(
    name: &str,
    rows: usize,
    cols: usize,
    rng: &mut Rng,
) -> (Vec<u8>, usize, usize) {
    // (bytes per block, values per block, offsets of the f16 scales)
    let (bytes, vals, scales): (usize, usize, &[usize]) = match name {
        "q8_0" => (34, 32, &[0]),
        "q4_0" => (18, 32, &[0]),
        "q4_k" => (144, 256, &[0, 2]),
        "q5_k" => (176, 256, &[0, 2]),
        "q6_k" => (210, 256, &[208]),
        "iq4_xs" => (136, 256, &[0]),
        "iq2_xxs" => (66, 256, &[0]),
        "iq2_xs" => (74, 256, &[0]),
        "iq2_s" => (82, 256, &[0]),
        "iq3_xxs" => (98, 256, &[0]),
        "iq3_s" => (110, 256, &[0]),
        "iq1_s" => (50, 256, &[0]),
        "iq1_m" => (56, 256, &[]),
        "bf16" => (2, 1, &[]),
        "f32" => (4, 1, &[]),
        _ => panic!("unknown type {name}"),
    };
    let nb = rows * cols / vals;
    let mut out = Vec::with_capacity(nb * bytes);
    for _ in 0..nb {
        let start = out.len();
        match name {
            "bf16" => {
                out.extend_from_slice(&(((rng.f32() * 2.0).to_bits() >> 16) as u16).to_le_bytes())
            }
            "f32" => out.extend_from_slice(&(rng.f32() * 2.0).to_le_bytes()),
            _ => {
                for _ in 0..bytes {
                    out.push((rng.next_u64() >> 33) as u8);
                }
                if name == "iq1_m" {
                    // the f16 scale is spread over the top nibbles of the four u16 at 48..56
                    let f = small_f16(rng);
                    let h = u16::from_le_bytes(f);
                    for k in 0..4 {
                        let hi = ((h >> (4 * k)) & 15) as u8;
                        out[start + 49 + 2 * k] = (out[start + 49 + 2 * k] & 0x0f) | (hi << 4);
                    }
                }
                for &o in scales {
                    let f = small_f16(rng);
                    out[start + o] = f[0];
                    out[start + o + 1] = f[1];
                }
            }
        }
    }
    (out, bytes, vals)
}
