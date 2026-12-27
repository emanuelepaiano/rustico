//! f32 loops of the CPU backend ([`crate::fast`]): one body in plain Rust, compiled for AVX-512,
//! AVX2 and the baseline and chosen at run time. `mul_add` is used only where the CPU has FMA, so
//! the last bits depend on the instruction set.

#![allow(clippy::too_many_arguments)]

/// `a · b + c`, fused when `F`.
#[inline(always)]
fn madd<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F { a.mul_add(b, c) } else { a * b + c }
}

/// Compiles the body, generic over `F` (FMA), for each instruction set and calls the best one.
macro_rules! per_isa {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            fn body<const F: bool>($($a: $t),*) $(-> $r)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,bmi2")]
                fn v4($($a: $t),*) $(-> $r)? { body::<true>($($a),*) }
                #[target_feature(enable = "avx2,fma")]
                fn v3($($a: $t),*) $(-> $r)? { body::<true>($($a),*) }
                if $crate::kernels::avx512::available() {
                    // SAFETY: `available` checked every feature `v4` enables.
                    return unsafe { v4($($a),*) };
                }
                if $crate::kernels::avx2::available() {
                    // SAFETY: `available` checked AVX2 and FMA.
                    return unsafe { v3($($a),*) };
                }
            }
            body::<false>($($a),*)
        }
    };
}
pub(super) use per_isa;

/// The sum of the parts, half onto half: in order it would be a chain of dependent additions.
#[inline(always)]
fn fold<const N: usize>(mut a: [f32; N]) -> f32 {
    let mut n = N / 2;
    while n > 0 {
        for i in 0..n {
            a[i] += a[i + n];
        }
        n /= 2;
    }
    a[0]
}

/// Sums kept apart in the reductions, so that they vectorize.
const LANES: usize = 64;

per_isa! {
    /// `Σ a·b`.
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (a, b) = (&a[..n], &b[..n]);
        let mut acc = [0f32; LANES];
        let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
        let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
        for (x, y) in ca.zip(cb) {
            for i in 0..LANES {
                acc[i] = madd::<F>(x[i], y[i], acc[i]);
            }
        }
        fold(acc) + tail
    }
}

per_isa! {
    /// `Σ w·x` with BF16 weights (`w`: little-endian pairs of bytes).
    pub fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
        assert_eq!(w.len(), 2 * x.len());
        let up = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        let mut acc = [0f32; LANES];
        let (cw, cx) = (w.chunks_exact(2 * LANES), x.chunks_exact(LANES));
        let tail: f32 = cw
            .remainder()
            .chunks_exact(2)
            .zip(cx.remainder())
            .map(|(b, x)| up(b) * x)
            .sum();
        for (b, x) in cw.zip(cx) {
            for i in 0..LANES {
                acc[i] = madd::<F>(up(&b[2 * i..2 * i + 2]), x[i], acc[i]);
            }
        }
        fold(acc) + tail
    }
}

per_isa! {
    /// Multi-token `Σ w·x[m]` with BF16 weights decoded once per chunk for up to 8 tokens.
    pub fn dot_bf16_multi(w: &[u8], xs: &[&[f32]], out: &mut [f32]) {
        const CHUNK: usize = 32;
        #[inline(always)]
        fn run<const F: bool, const M: usize>(w: &[u8], xs: &[&[f32]], out: &mut [f32]) {
            let n = xs[0].len();
            assert!(w.len() == 2 * n && xs.len() == M && out.len() == M);
            let up = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            let mut acc = [[0f32; CHUNK]; M];
            let chunks = n / CHUNK;
            for c in 0..chunks {
                let off = c * CHUNK;
                let wb = &w[2 * off..2 * (off + CHUNK)];
                let mut wf = [0f32; CHUNK];
                for i in 0..CHUNK {
                    wf[i] = up(&wb[2 * i..2 * i + 2]);
                }
                for m in 0..M {
                    let xm = &xs[m][off..off + CHUNK];
                    for i in 0..CHUNK {
                        acc[m][i] = madd::<F>(wf[i], xm[i], acc[m][i]);
                    }
                }
            }
            let rem_start = chunks * CHUNK;
            let mut tail = [0f32; M];
            for i in rem_start..n {
                let wf = up(&w[2 * i..2 * i + 2]);
                for m in 0..M {
                    tail[m] += wf * xs[m][i];
                }
            }
            for m in 0..M {
                out[m] = fold(acc[m]) + tail[m];
            }
        }
        match xs.len() {
            8 => run::<F, 8>(w, xs, out),
            7 => run::<F, 7>(w, xs, out),
            6 => run::<F, 6>(w, xs, out),
            5 => run::<F, 5>(w, xs, out),
            4 => run::<F, 4>(w, xs, out),
            3 => run::<F, 3>(w, xs, out),
            2 => run::<F, 2>(w, xs, out),
            1 => out[0] = dot_bf16(w, xs[0]),
            _ => {
                for (x, o) in xs.iter().zip(out) {
                    *o = dot_bf16(w, x);
                }
            }
        }
    }
}

per_isa! {
    /// `Σ w·x` with f32 weights as stored (little-endian bytes).
    pub fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
        assert_eq!(w.len(), 4 * x.len());
        let up = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let mut acc = [0f32; LANES];
        let (cw, cx) = (w.chunks_exact(4 * LANES), x.chunks_exact(LANES));
        let tail: f32 = cw
            .remainder()
            .chunks_exact(4)
            .zip(cx.remainder())
            .map(|(b, x)| up(b) * x)
            .sum();
        for (b, x) in cw.zip(cx) {
            for i in 0..LANES {
                acc[i] = madd::<F>(up(&b[4 * i..4 * i + 4]), x[i], acc[i]);
            }
        }
        fold(acc) + tail
    }
}

per_isa! {
    /// `y += a · x`.
    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        for (y, &x) in y.iter_mut().zip(x) {
            *y = madd::<F>(a, x, *y);
        }
    }
}

per_isa! {
    /// `y = x · w / √(mean(x²) + eps)`, the squares summed in f64 as the reference does.
    pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32, y: &mut [f32]) {
        let mut acc = [0f64; 16];
        let c = x.chunks_exact(16);
        let tail: f64 = c.remainder().iter().map(|&v| (v * v) as f64).sum();
        for x in c {
            for i in 0..16 {
                acc[i] += (x[i] * x[i]) as f64;
            }
        }
        let mean = ((acc.iter().sum::<f64>() + tail) / x.len() as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        match w {
            Some(w) => {
                for ((y, &x), &w) in y.iter_mut().zip(x).zip(w) {
                    *y = x * scale * w;
                }
            }
            None => {
                for (y, &x) in y.iter_mut().zip(x) {
                    *y = x * scale;
                }
            }
        }
    }
}

/// `eˣ` without branches (so the loops around it vectorize), relative error below 2e-7; the
/// argument is clamped to the range of normal results.
#[inline(always)]
fn exp1<const F: bool>(x: f32) -> f32 {
    const MAGIC: f32 = 12_582_912.0; // 1.5 · 2²³: adding it leaves round(v) in the low bits
    let x = x.clamp(-87.0, 88.0);
    let t = x * std::f32::consts::LOG2_E + MAGIC;
    let n = t - MAGIC;
    // ln 2 in two parts, the product of the first with n exact
    let r = madd::<F>(n, 2.121_944_4e-4, madd::<F>(n, -0.693_359_4, x));
    let mut p = 1.0 / 5040.0;
    for c in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = madd::<F>(p, r, c);
    }
    p * f32::from_bits(t.to_bits().wrapping_add(127) << 23)
}

per_isa! {
    /// `x ← eˣ`.
    pub fn exp(x: &mut [f32]) {
        for v in x {
            *v = exp1::<F>(*v);
        }
    }
}

per_isa! {
    /// `x ← x / (1 + e⁻ˣ)`.
    pub fn silu(x: &mut [f32]) {
        for v in x {
            *v /= 1.0 + exp1::<F>(-*v);
        }
    }
}

per_isa! {
    /// `y ← y · σ(g)`.
    pub fn gate(y: &mut [f32], g: &[f32]) {
        for (y, &g) in y.iter_mut().zip(g) {
            *y /= 1.0 + exp1::<F>(-g);
        }
    }
}

per_isa! {
    /// `y ← silu(y) · u`.
    pub fn swiglu(y: &mut [f32], u: &[f32]) {
        for (y, &u) in y.iter_mut().zip(u) {
            *y = *y / (1.0 + exp1::<F>(-*y)) * u;
        }
    }
}

per_isa! {
    /// `y += x · σ(g)`.
    pub fn add_gated(y: &mut [f32], x: &[f32], g: &[f32]) {
        for ((y, &x), &g) in y.iter_mut().zip(x).zip(g) {
            *y += x / (1.0 + exp1::<F>(-g));
        }
    }
}

per_isa! {
    /// The largest value.
    pub fn max(x: &[f32]) -> f32 {
        let mut m = [f32::NEG_INFINITY; 16];
        let c = x.chunks_exact(16);
        let tail = c.remainder().iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        for x in c {
            for i in 0..16 {
                m[i] = if x[i] > m[i] { x[i] } else { m[i] };
            }
        }
        m.iter().fold(tail, |m, &v| m.max(v))
    }
}

per_isa! {
    /// One token of the delta rule on one V head, `m` the `n × n` memory (ggml layout). The three
    /// passes of the reference (decay and recall, write, read) touch each row on its own, so they
    /// are done row by row. `errors` receives what multiplied `k` in each row, for
    /// [`delta_write`].
    pub fn delta_head(
        m: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay: f32,
        beta: f32,
        scale: f32,
        out: &mut [f32],
        errors: &mut [f32],
    ) {
        let n = v.len();
        let (q, k) = (&q[..n], &k[..n]);
        let out = out.iter_mut().zip(errors);
        for ((row, &vj), (o, e)) in m.chunks_exact_mut(n).zip(v).zip(out) {
            let mut acc = [0f32; 32];
            let whole = n / 32 * 32;
            for i in (0..whole).step_by(32) {
                let (r, k) = (&mut row[i..i + 32], &k[i..i + 32]);
                for l in 0..32 {
                    r[l] *= decay;
                    acc[l] = madd::<F>(r[l], k[l], acc[l]);
                }
            }
            let mut sum = fold(acc);
            for i in whole..n {
                row[i] *= decay;
                sum += row[i] * k[i];
            }
            let delta = (vj - sum) * beta;
            *e = delta;
            let mut acc = [0f32; 32];
            for i in (0..whole).step_by(32) {
                let (r, k, q) = (&mut row[i..i + 32], &k[i..i + 32], &q[i..i + 32]);
                for l in 0..32 {
                    r[l] = madd::<F>(k[l], delta, r[l]);
                    acc[l] = madd::<F>(r[l], q[l], acc[l]);
                }
            }
            let mut sum = fold(acc);
            for i in whole..n {
                row[i] += k[i] * delta;
                sum += row[i] * q[i];
            }
            *o = sum * scale;
        }
    }
}

per_isa! {
    /// What [`delta_head`] does to the memory, from its decay and errors: the same bits.
    pub fn delta_write(m: &mut [f32], k: &[f32], decay: f32, errors: &[f32]) {
        let n = k.len();
        let whole = n / 32 * 32;
        for (row, &e) in m.chunks_exact_mut(n).zip(errors) {
            let (r, tail) = row.split_at_mut(whole);
            for (r, &k) in r.iter_mut().zip(k) {
                *r = madd::<F>(k, e, *r * decay);
            }
            for (r, &k) in tail.iter_mut().zip(&k[whole..]) {
                *r = *r * decay + k * e;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vals(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s % 20001) as f32 / 10000.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn exp_is_accurate_over_the_range() {
        let mut x: Vec<f32> = (-8700..=8800).map(|i| i as f32 / 100.0).collect();
        let want: Vec<f64> = x.iter().map(|&v| (v as f64).exp()).collect();
        exp(&mut x);
        for (g, w) in x.iter().zip(&want) {
            assert!(((*g as f64 - w) / w).abs() < 3e-7, "{g} {w}");
        }
        let mut far = [-1000.0, 1000.0, 0.0];
        exp(&mut far);
        assert!(far[0] < 1e-37 && far[1] > 1e38 && far[1].is_finite() && far[2] == 1.0);
    }

    #[test]
    fn gates_match_the_reference() {
        use crate::reference::{sigmoid, silu as silu1};
        let x = vals(1000, 3, 30.0);
        let y = vals(1000, 4, 2.0);
        let close = |got: &[f32], want: Vec<f32>| {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 5e-7 * w.abs().max(1e-6), "{g} {w}");
            }
        };
        let mut a = x.clone();
        silu(&mut a);
        close(&a, x.iter().map(|&v| silu1(v)).collect());
        let mut a = y.clone();
        gate(&mut a, &x);
        close(&a, y.iter().zip(&x).map(|(y, &g)| y * sigmoid(g)).collect());
        let mut a = x.clone();
        swiglu(&mut a, &y);
        close(&a, x.iter().zip(&y).map(|(&g, u)| silu1(g) * u).collect());
    }

    #[test]
    fn sums_match_f64_at_every_length() {
        for n in [1, 3, 31, 32, 63, 64, 65, 128, 200, 256] {
            let (a, b) = (vals(n, 5, 1.0), vals(n, 6, 1.0));
            let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            assert!((dot(&a, &b) as f64 - want).abs() < 1e-5, "{n}");
            let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert!((dot_f32_bytes(&bytes, &b) as f64 - want).abs() < 1e-5);
            let half: Vec<u8> = a
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let want: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, &y)| f32::from_bits(x.to_bits() & 0xffff_0000) as f64 * y as f64)
                .sum();
            assert!((dot_bf16(&half, &b) as f64 - want).abs() < 1e-5);
            assert_eq!(max(&a), a.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)));
        }
        // Multi-token BF16 dot matches single-token across all token counts 1..=8.
        let n = 137;
        let w = vals(n, 31, 1.0);
        let half: Vec<u8> = w
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let xs: Vec<Vec<f32>> = (0..8).map(|t| vals(n, 40 + t as u32, 1.0)).collect();
        let want: Vec<f32> = xs.iter().map(|x| dot_bf16(&half, x)).collect();
        for m in 1..=8 {
            let x_refs: Vec<&[f32]> = xs[..m].iter().map(Vec::as_slice).collect();
            let mut got = vec![0f32; m];
            dot_bf16_multi(&half, &x_refs, &mut got);
            for t in 0..m {
                assert!(
                    (got[t] - want[t]).abs() <= 1e-5 * want[t].abs().max(1.0),
                    "bf16 multi m={m} t={t}: {} vs {}",
                    got[t],
                    want[t]
                );
            }
        }
    }

    #[test]
    fn norm_matches_the_reference() {
        let (x, w) = (vals(200, 7, 3.0), vals(200, 8, 1.0));
        for w in [None, Some(&w[..])] {
            let (mut a, mut b) = (vec![0.0; 200], vec![0.0; 200]);
            rms_norm(&x, w, 1e-6, &mut a);
            crate::reference::rms_norm(&x, w, 1e-6, &mut b);
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() <= 3e-7 * b.abs(), "{a} {b}");
            }
        }
    }
}
