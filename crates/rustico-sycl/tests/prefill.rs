//! Correctness and micro-benchmark tests for S3.1 high-M ESIMD XMX/DPAS prefill kernels
//! (`cpp/prefill.cpp`, `librsycl_xl.so` `-doubleGRF`).

use std::time::Instant;

use rustico_sycl::{QuantType, SyclDevice};

fn gpu() -> Option<SyclDevice> {
    if rustico_sycl::is_stub() {
        eprintln!("host stub: no prefill kernels, skipped");
        return None;
    }
    let idx = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    SyclDevice::new(idx).ok()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 slice viewed as raw bytes for GPU upload.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn read_f32(b: &rustico_sycl::DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; 4 * n];
    b.read(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            u * scale
        })
        .collect()
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (b >> 13) & 0x3ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn make_q4_0_g128_blocks(
    n_expert: usize,
    rows: usize,
    cols: usize,
    seed: u64,
    g32: bool,
) -> Vec<u8> {
    let bpr = cols / 32;
    let mut out = vec![0u8; n_expert * rows * bpr * 18];
    let mut s = seed;
    let next_u = |st: &mut u64| -> u64 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *st
    };
    for e in 0..n_expert {
        for r in 0..rows {
            for b in 0..bpr {
                let off = ((e * rows + r) * bpr + b) * 18;
                // Same f16 scale across every 4 consecutive blocks when !g32 (W4G128).
                if g32 || b % 4 == 0 {
                    let sc = 0.01f32 + ((next_u(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 0.04;
                    let bits = f32_to_f16_bits(sc).to_le_bytes();
                    out[off] = bits[0];
                    out[off + 1] = bits[1];
                } else {
                    let prev = off - 18;
                    out[off] = out[prev];
                    out[off + 1] = out[prev + 1];
                }
                for k in 0..16 {
                    out[off + 2 + k] = (next_u(&mut s) >> 56) as u8;
                }
            }
        }
    }
    out
}

#[test]
fn dpas_i8_prefill_matches_decode_across_shapes() {
    let Some(dev) = gpu() else { return };
    let shapes = [
        (64usize, 2048usize, 256usize),
        (272, 2048, 17),
        (272, 2048, 65),
        (1024, 2048, 129),
        (2048, 2048, 64),
        (1024, 2176, 130), // tail cols % 128 != 0
    ];
    for &(rows, cols, tokens) in &shapes {
        let w_f32 = gen_f32(rows * cols, 0x1234 + rows as u64, 0.2);
        let x_f32 = gen_f32(tokens * cols, 0x5678 + tokens as u64, 0.5);
        let w_raw = dev.alloc(4 * w_f32.len()).unwrap();
        w_raw.write(f32_bytes(&w_f32)).unwrap();
        let n_pad = rows.div_ceil(16) * 16;
        let w_vnni = dev.alloc(n_pad * cols).unwrap();
        let w_sc = dev.alloc(4 * n_pad).unwrap();
        dev.repack_i8(QuantType::F32, &w_raw, &w_vnni, &w_sc, rows, cols, None)
            .unwrap();
        let x_buf = dev.alloc(4 * x_f32.len()).unwrap();
        x_buf.write(f32_bytes(&x_f32)).unwrap();
        let y_dec = dev.alloc(4 * tokens * rows).unwrap();
        let y_pf = dev.alloc(4 * tokens * rows).unwrap();

        dev.dpas_i8(&w_vnni, &w_sc, &x_buf, &y_dec, rows, cols, tokens, false)
            .unwrap();
        dev.dpas_i8_prefill(&w_vnni, &w_sc, &x_buf, &y_pf, rows, cols, tokens)
            .unwrap();

        let ref_y = read_f32(&y_dec, tokens * rows);
        let got_y = read_f32(&y_pf, tokens * rows);
        let mut max_err = 0.0f32;
        for (a, b) in ref_y.iter().zip(&got_y) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(
            max_err < 1e-4,
            "dpas_i8_prefill {rows}x{cols} M={tokens}: max_err={max_err}"
        );
    }

    // Micro-benchmark 12288 x 2048 at M = 256 (decode chunked vs prefill SLM XMX).
    let (rows, cols, tokens) = (12288, 2048, 256);
    let w_f32 = gen_f32(rows * cols, 0xBEEF, 0.1);
    let x_f32 = gen_f32(tokens * cols, 0xCAFE, 0.5);
    let w_raw = dev.alloc(4 * w_f32.len()).unwrap();
    w_raw.write(f32_bytes(&w_f32)).unwrap();
    let w_vnni = dev.alloc(rows * cols).unwrap();
    let w_sc = dev.alloc(4 * rows).unwrap();
    dev.repack_i8(QuantType::F32, &w_raw, &w_vnni, &w_sc, rows, cols, None)
        .unwrap();
    let x_buf = dev.alloc(4 * x_f32.len()).unwrap();
    x_buf.write(f32_bytes(&x_f32)).unwrap();
    let y_buf = dev.alloc(4 * tokens * rows).unwrap();

    for _ in 0..3 {
        dev.dpas_i8(&w_vnni, &w_sc, &x_buf, &y_buf, rows, cols, tokens, false)
            .unwrap();
    }
    dev.wait().unwrap();
    let t0 = Instant::now();
    for _ in 0..10 {
        dev.dpas_i8(&w_vnni, &w_sc, &x_buf, &y_buf, rows, cols, tokens, false)
            .unwrap();
    }
    dev.wait().unwrap();
    let dec_us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;

    for _ in 0..3 {
        dev.dpas_i8_prefill(&w_vnni, &w_sc, &x_buf, &y_buf, rows, cols, tokens)
            .unwrap();
    }
    dev.wait().unwrap();
    let t1 = Instant::now();
    for _ in 0..10 {
        dev.dpas_i8_prefill(&w_vnni, &w_sc, &x_buf, &y_buf, rows, cols, tokens)
            .unwrap();
    }
    dev.wait().unwrap();
    let pf_us = t1.elapsed().as_secs_f64() * 1e6 / 10.0;
    let flops = 2.0 * (rows as f64) * (cols as f64) * (tokens as f64);
    eprintln!(
        "dpas_i8 12288x2048 M=256: chunk8={dec_us:.1} us vs prefill_slm={pf_us:.1} us \
         ({:.2}x, {:.1} TFLOPS)",
        dec_us / pf_us,
        flops / (pf_us * 1e6)
    );
}

#[test]
fn hc_prefill_matches_decode() {
    let Some(dev) = gpu() else { return };
    let (ne, count, lr, n): (usize, usize, usize, usize) = (2048, 4, 256, 65);
    let width = ne * count;
    let down_rows = lr + count;
    let down_pad = down_rows.div_ceil(16) * 16;

    let wd = gen_f32(down_rows * width, 0x1111, 0.1);
    let wu = gen_f32(width * lr, 0x2222, 0.1);
    let xn = gen_f32(n * width, 0x3333, 0.5);

    let wd_raw = dev.alloc(4 * wd.len()).unwrap();
    wd_raw.write(f32_bytes(&wd)).unwrap();
    let wd_v = dev.alloc(down_pad * width).unwrap();
    let wd_sc = dev.alloc(4 * down_pad).unwrap();
    dev.repack_i8(
        QuantType::F32,
        &wd_raw,
        &wd_v,
        &wd_sc,
        down_rows,
        width,
        None,
    )
    .unwrap();

    let wu_raw = dev.alloc(4 * wu.len()).unwrap();
    wu_raw.write(f32_bytes(&wu)).unwrap();
    let wu_v = dev.alloc(width * lr).unwrap();
    let wu_sc = dev.alloc(4 * width).unwrap();
    dev.repack_i8(QuantType::F32, &wu_raw, &wu_v, &wu_sc, width, lr, None)
        .unwrap();

    let xn_buf = dev.alloc(4 * xn.len()).unwrap();
    xn_buf.write(f32_bytes(&xn)).unwrap();

    let (lo_d, inj_d, y_d) = (
        dev.alloc(4 * n * lr).unwrap(),
        dev.alloc(4 * n * count).unwrap(),
        dev.alloc(4 * n * ne).unwrap(),
    );
    let (lo_p, inj_p, y_p) = (
        dev.alloc(4 * n * lr).unwrap(),
        dev.alloc(4 * n * count).unwrap(),
        dev.alloc(4 * n * ne).unwrap(),
    );

    dev.hc_down_dpas(
        &wd_v,
        &wd_sc,
        &xn_buf,
        &lo_d,
        Some(&inj_d),
        down_rows,
        width,
        lr,
        count,
        n,
    )
    .unwrap();
    dev.hc_up_mix_dpas(&wu_v, &wu_sc, &lo_d, &xn_buf, &y_d, ne, count, lr, n)
        .unwrap();

    dev.hc_down_dpas_prefill(
        &wd_v,
        &wd_sc,
        &xn_buf,
        &lo_p,
        Some(&inj_p),
        down_rows,
        width,
        lr,
        count,
        n,
    )
    .unwrap();
    dev.hc_up_mix_dpas_prefill(&wu_v, &wu_sc, &lo_p, &xn_buf, &y_p, ne, count, lr, n)
        .unwrap();

    let check = |name: &str, a: &[f32], b: &[f32]| {
        let m = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(m < 1e-4, "hc_prefill {name}: max_err={m}");
    };
    check("lo2", &read_f32(&lo_d, n * lr), &read_f32(&lo_p, n * lr));
    check(
        "inj",
        &read_f32(&inj_d, n * count),
        &read_f32(&inj_p, n * count),
    );
    check("y", &read_f32(&y_d, n * ne), &read_f32(&y_p, n * ne));
}

#[test]
fn moe_prefill_matches_decode_w4g128_and_w4g32() {
    let Some(dev) = gpu() else { return };
    for g32 in [false, true] {
        let (ne_x, nu, h, inter, si, n): (usize, usize, usize, usize, usize, usize) =
            (64, 8, 512, 256, 256, 65);
        let s_per_g = if g32 { 4 } else { 1 };
        let (g_h, g_i) = (h / 128, inter / 128);
        let (tiles_i, tiles_h) = (inter / 16, h / 16);
        let gu_codes_off = 0usize;
        let gu_scales_off = g_h * (2 * tiles_i) * 1024;
        let dn_codes_off = (gu_scales_off + g_h * s_per_g * (2 * inter) * 2).div_ceil(1024) * 1024;
        let dn_scales_off = dn_codes_off + g_i * tiles_h * 1024;
        let expert_stride = (dn_scales_off + g_i * s_per_g * h * 2).div_ceil(4096) * 4096;

        let blobs = dev.alloc(ne_x * expert_stride).unwrap();
        let g_raw = make_q4_0_g128_blocks(ne_x, inter, h, 0xA1, g32);
        let u_raw = make_q4_0_g128_blocks(ne_x, inter, h, 0xB2, g32);
        let d_raw = make_q4_0_g128_blocks(ne_x, h, inter, 0xC3, g32);
        let tmp_g = dev.alloc(g_raw.len()).unwrap();
        tmp_g.write(&g_raw).unwrap();
        dev.repack_moe_q4_0(
            &tmp_g,
            &blobs,
            ne_x,
            inter,
            h,
            2 * inter,
            0,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
        )
        .unwrap();
        let tmp_u = dev.alloc(u_raw.len()).unwrap();
        tmp_u.write(&u_raw).unwrap();
        dev.repack_moe_q4_0(
            &tmp_u,
            &blobs,
            ne_x,
            inter,
            h,
            2 * inter,
            inter,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
        )
        .unwrap();
        let tmp_d = dev.alloc(d_raw.len()).unwrap();
        tmp_d.write(&d_raw).unwrap();
        dev.repack_moe_q4_0(
            &tmp_d,
            &blobs,
            ne_x,
            h,
            inter,
            h,
            0,
            g32,
            expert_stride,
            dn_codes_off,
            dn_scales_off,
        )
        .unwrap();

        let sgu_f = gen_f32(2 * si * h, 0xD4, 0.15);
        let sdn_f = gen_f32(h * si, 0xE5, 0.15);
        let gw_f = gen_f32(h, 0xF6, 0.2);
        let sgu_raw = dev.alloc(4 * sgu_f.len()).unwrap();
        sgu_raw.write(f32_bytes(&sgu_f)).unwrap();
        let sgu_w = dev.alloc(2 * si * h).unwrap();
        let sgu_sc = dev.alloc(4 * 2 * si).unwrap();
        dev.repack_i8(QuantType::F32, &sgu_raw, &sgu_w, &sgu_sc, 2 * si, h, None)
            .unwrap();
        let sdn_raw = dev.alloc(4 * sdn_f.len()).unwrap();
        sdn_raw.write(f32_bytes(&sdn_f)).unwrap();
        let sdn_w = dev.alloc(h * si).unwrap();
        let sdn_sc = dev.alloc(4 * h).unwrap();
        dev.repack_i8(QuantType::F32, &sdn_raw, &sdn_w, &sdn_sc, h, si, None)
            .unwrap();
        let gw_buf = dev.alloc(4 * h).unwrap();
        gw_buf.write(f32_bytes(&gw_f)).unwrap();

        let x_f = gen_f32(n * h, 0x9999, 0.4);
        let logits_f = gen_f32(n * ne_x, 0x8888, 2.0);
        let x_buf = dev.alloc(4 * x_f.len()).unwrap();
        x_buf.write(f32_bytes(&x_f)).unwrap();
        let logits_buf = dev.alloc(4 * logits_f.len()).unwrap();
        logits_buf.write(f32_bytes(&logits_f)).unwrap();

        // Reference via chunk-8 decode path.
        let y_ref_buf = dev.alloc(4 * n * h).unwrap();
        let route_buf = dev.alloc(4096).unwrap();
        let (wts_c, gl_c, h_c, o_c, sh_h_c, sh_o_c, xc, lc, yc) = (
            dev.alloc(4 * 8 * nu).unwrap(),
            dev.alloc(4 * 8).unwrap(),
            dev.alloc(4 * 8 * nu * inter).unwrap(),
            dev.alloc(4 * 8 * nu * h).unwrap(),
            dev.alloc(4 * 8 * si).unwrap(),
            dev.alloc(4 * 8 * h).unwrap(),
            dev.alloc(4 * 8 * h).unwrap(),
            dev.alloc(4 * 8 * ne_x).unwrap(),
            dev.alloc(4 * 8 * h).unwrap(),
        );
        for r0 in (0..n).step_by(8) {
            let mc = (n - r0).min(8);
            dev.copy(&x_buf, 4 * r0 * h, &xc, 0, 4 * mc * h).unwrap();
            dev.copy(&logits_buf, 4 * r0 * ne_x, &lc, 0, 4 * mc * ne_x)
                .unwrap();
            dev.moe_route_pack(
                &lc,
                &xc,
                Some(&gw_buf),
                &wts_c,
                &gl_c,
                &route_buf,
                ne_x,
                nu,
                h,
                mc,
            )
            .unwrap();
            dev.moe_dpas_gu(
                &xc,
                &blobs,
                Some((&sgu_w, &sgu_sc, si)),
                &route_buf,
                &h_c,
                &sh_h_c,
                mc,
                nu,
                h,
                inter,
                g32,
                expert_stride,
                gu_codes_off,
                gu_scales_off,
            )
            .unwrap();
            dev.moe_dpas_dn(
                &h_c,
                &sh_h_c,
                &blobs,
                Some((&sdn_w, &sdn_sc, si)),
                &route_buf,
                &o_c,
                &sh_o_c,
                mc,
                nu,
                h,
                inter,
                g32,
                expert_stride,
                dn_codes_off,
                dn_scales_off,
            )
            .unwrap();
            dev.moe_combine(&o_c, &wts_c, &sh_o_c, &gl_c, &yc, h, nu, true, mc)
                .unwrap();
            dev.copy(&yc, 0, &y_ref_buf, 4 * r0 * h, 4 * mc * h)
                .unwrap();
        }

        // Prefill full-batch path.
        let slots = n * nu;
        let (wts_p, gl_p, h_p, o_p, sh_gu_p, sh_h_p, sh_o_p, y_pf_buf) = (
            dev.alloc(4 * slots).unwrap(),
            dev.alloc(4 * n).unwrap(),
            dev.alloc(4 * slots * inter).unwrap(),
            dev.alloc(4 * slots * h).unwrap(),
            dev.alloc(4 * n * 2 * si).unwrap(),
            dev.alloc(4 * n * si).unwrap(),
            dev.alloc(4 * n * h).unwrap(),
            dev.alloc(4 * n * h).unwrap(),
        );
        let (ec, eo, se, sl, st, ss) = (
            dev.alloc(4 * ne_x).unwrap(),
            dev.alloc(4 * (ne_x + 1)).unwrap(),
            dev.alloc(4 * slots).unwrap(),
            dev.alloc(4 * slots).unwrap(),
            dev.alloc(4 * slots).unwrap(),
            dev.alloc(4 * slots).unwrap(),
        );
        let max_works = ne_x + slots.div_ceil(16);
        let work_buf = dev.alloc(4 * (1 + 3 * max_works)).unwrap();
        dev.moe_route_prefill(
            &logits_buf,
            &x_buf,
            Some(&gw_buf),
            &wts_p,
            &gl_p,
            &ec,
            &eo,
            &se,
            &sl,
            &st,
            &ss,
            &work_buf,
            ne_x,
            nu,
            h,
            n,
        )
        .unwrap();
        dev.moe_dpas_gu_prefill(
            &x_buf,
            &blobs,
            &work_buf,
            &st,
            &ss,
            &h_p,
            ne_x,
            n,
            nu,
            h,
            inter,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
        )
        .unwrap();
        dev.moe_dpas_dn_prefill(
            &h_p,
            &blobs,
            &work_buf,
            &ss,
            &o_p,
            ne_x,
            n,
            nu,
            h,
            inter,
            g32,
            expert_stride,
            dn_codes_off,
            dn_scales_off,
        )
        .unwrap();
        dev.dpas_i8_prefill(&sgu_w, &sgu_sc, &x_buf, &sh_gu_p, 2 * si, h, n)
            .unwrap();
        dev.swiglu_split(&sh_gu_p, &sh_h_p, n, si).unwrap();
        dev.dpas_i8_prefill(&sdn_w, &sdn_sc, &sh_h_p, &sh_o_p, h, si, n)
            .unwrap();
        dev.moe_combine(&o_p, &wts_p, &sh_o_p, &gl_p, &y_pf_buf, h, nu, true, n)
            .unwrap();

        let ref_y = read_f32(&y_ref_buf, n * h);
        let got_y = read_f32(&y_pf_buf, n * h);
        let max_err = ref_y
            .iter()
            .zip(&got_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "moe_prefill g32={g32}: max_err={max_err}");
    }
}

#[test]
fn qsa_attend_dense_prefill_matches_reference() {
    let Some(dev) = gpu() else { return };
    let (n_head, n_kv, hd) = (16usize, 2usize, 256usize);
    for &(pos0, n) in &[(0usize, 65usize), (37usize, 73usize)] {
        let total_kv = pos0 + n;
        let q = gen_f32(n * n_head * hd, 0x101 + pos0 as u64, 0.4);
        let kc = gen_f32(total_kv * n_kv * hd, 0x202 + pos0 as u64, 0.4);
        let vc = gen_f32(total_kv * n_kv * hd, 0x303 + pos0 as u64, 0.4);
        let gate = gen_f32(n * n_head * hd, 0x404 + pos0 as u64, 1.0);

        let q_b = dev.alloc(4 * q.len()).unwrap();
        q_b.write(f32_bytes(&q)).unwrap();
        let k_b = dev.alloc(4 * kc.len()).unwrap();
        k_b.write(f32_bytes(&kc)).unwrap();
        let v_b = dev.alloc(4 * vc.len()).unwrap();
        v_b.write(f32_bytes(&vc)).unwrap();
        let g_b = dev.alloc(4 * gate.len()).unwrap();
        g_b.write(f32_bytes(&gate)).unwrap();
        let o_ref = dev.alloc(4 * n * n_head * hd).unwrap();
        let o_pf = dev.alloc(4 * n * n_head * hd).unwrap();
        let stride = total_kv.next_multiple_of(32);
        let nsplit = SyclDevice::attend_splits(stride, n);
        let part = dev.alloc(4 * n * n_head * nsplit * (hd + 2)).unwrap();

        dev.qsa_attend_dense(
            &q_b, &k_b, &v_b, &g_b, &o_ref, &part, n_head, n_kv, hd, stride, nsplit, n, pos0,
        )
        .unwrap();
        dev.qsa_attend_dense_prefill(&q_b, &k_b, &v_b, &g_b, &o_pf, n_head, n_kv, hd, n, pos0)
            .unwrap();

        let r = read_f32(&o_ref, n * n_head * hd);
        let got = read_f32(&o_pf, n * n_head * hd);
        let max_err = r
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1.5e-2,
            "qsa_attend_dense_prefill pos0={pos0} n={n}: max_err={max_err}"
        );
    }

    // Micro-bench 512 tokens (dense causal) on B60.
    let (pos0, n) = (0usize, 512usize);
    let q = gen_f32(n * n_head * hd, 0x555, 0.3);
    let kc = gen_f32(n * n_kv * hd, 0x666, 0.3);
    let vc = gen_f32(n * n_kv * hd, 0x777, 0.3);
    let gate = gen_f32(n * n_head * hd, 0x888, 1.0);
    let q_b = dev.alloc(4 * q.len()).unwrap();
    q_b.write(f32_bytes(&q)).unwrap();
    let k_b = dev.alloc(4 * kc.len()).unwrap();
    k_b.write(f32_bytes(&kc)).unwrap();
    let v_b = dev.alloc(4 * vc.len()).unwrap();
    v_b.write(f32_bytes(&vc)).unwrap();
    let g_b = dev.alloc(4 * gate.len()).unwrap();
    g_b.write(f32_bytes(&gate)).unwrap();
    let o_b = dev.alloc(4 * n * n_head * hd).unwrap();
    let stride = 2048 + 64;
    let nsplit = SyclDevice::attend_splits(stride, n);
    let part = dev.alloc(4 * n * n_head * nsplit * (hd + 2)).unwrap();

    for _ in 0..2 {
        dev.qsa_attend_dense(
            &q_b, &k_b, &v_b, &g_b, &o_b, &part, n_head, n_kv, hd, stride, nsplit, n, pos0,
        )
        .unwrap();
    }
    dev.wait().unwrap();
    let t0 = Instant::now();
    for _ in 0..5 {
        dev.qsa_attend_dense(
            &q_b, &k_b, &v_b, &g_b, &o_b, &part, n_head, n_kv, hd, stride, nsplit, n, pos0,
        )
        .unwrap();
    }
    dev.wait().unwrap();
    let old_us = t0.elapsed().as_secs_f64() * 1e6 / 5.0;

    for _ in 0..2 {
        dev.qsa_attend_dense_prefill(&q_b, &k_b, &v_b, &g_b, &o_b, n_head, n_kv, hd, n, pos0)
            .unwrap();
    }
    dev.wait().unwrap();
    let t1 = Instant::now();
    for _ in 0..5 {
        dev.qsa_attend_dense_prefill(&q_b, &k_b, &v_b, &g_b, &o_b, n_head, n_kv, hd, n, pos0)
            .unwrap();
    }
    dev.wait().unwrap();
    let pf_us = t1.elapsed().as_secs_f64() * 1e6 / 5.0;
    eprintln!(
        "qsa_attend_dense n=512: scalar={old_us:.1} us vs flash_xmx={pf_us:.1} us ({:.2}x)",
        old_us / pf_us
    );
}

#[test]
fn dn_delta_prefill_matches_reference() {
    let Some(dev) = gpu() else { return };
    let (n_v, n_k, hd): (usize, usize, usize) = (32, 16, 128);
    let qk = n_k * hd;
    let vd = n_v * hd;
    let ch = 2 * qk + vd;
    let stride = ch + vd;
    let eps = 1e-6f32;

    for &n in &[65usize, 512usize] {
        // Generate L2-normalized Q/K and realistic V, Z, ba, dt_bias, negative a.
        let mut conv = gen_f32(n * ch, 0xA100 + n as u64, 0.3);
        for t in 0..n {
            for kh in 0..n_k {
                for base in [0usize, qk] {
                    let off = t * ch + base + kh * hd;
                    let norm = conv[off..off + hd]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        .sqrt()
                        .max(1e-6);
                    for v in &mut conv[off..off + hd] {
                        *v /= norm;
                    }
                }
            }
        }
        let ba = gen_f32(n * 2 * n_v, 0xB200 + n as u64, 1.5);
        let qkvz = gen_f32(n * stride, 0xC300 + n as u64, 0.5);
        let dt_bias = gen_f32(n_v, 0xD400, 0.5);
        let a: Vec<f32> = gen_f32(n_v, 0xE500, 0.4)
            .into_iter()
            .map(|v| -(v.abs() + 0.05))
            .collect();
        let norm_w = gen_f32(hd, 0xF600, 1.0);
        let ssm_init = gen_f32(n_v * hd * hd, 0x7700, 0.05);

        let conv_b = dev.alloc(4 * conv.len()).unwrap();
        conv_b.write(f32_bytes(&conv)).unwrap();
        let ba_b = dev.alloc(4 * ba.len()).unwrap();
        ba_b.write(f32_bytes(&ba)).unwrap();
        let qkvz_b = dev.alloc(4 * qkvz.len()).unwrap();
        qkvz_b.write(f32_bytes(&qkvz)).unwrap();
        let dt_b = dev.alloc(4 * dt_bias.len()).unwrap();
        dt_b.write(f32_bytes(&dt_bias)).unwrap();
        let a_b = dev.alloc(4 * a.len()).unwrap();
        a_b.write(f32_bytes(&a)).unwrap();
        let nw_b = dev.alloc(4 * norm_w.len()).unwrap();
        nw_b.write(f32_bytes(&norm_w)).unwrap();

        let ssm_ref = dev.alloc(4 * ssm_init.len()).unwrap();
        ssm_ref.write(f32_bytes(&ssm_init)).unwrap();
        let ssm_pf = dev.alloc(4 * ssm_init.len()).unwrap();
        ssm_pf.write(f32_bytes(&ssm_init)).unwrap();
        let out_ref = dev.alloc(4 * n * vd).unwrap();
        let out_pf = dev.alloc(4 * n * vd).unwrap();

        dev.dn_delta_norm_gate(
            Some(&conv_b),
            Some(&ba_b),
            Some(&qkvz_b),
            &dt_b,
            &a_b,
            Some(&nw_b),
            &ssm_ref,
            Some(&out_ref),
            None,
            n,
            n_v,
            n_k,
            hd,
            ch,
            qk,
            stride,
            eps,
            None,
            true,
        )
        .unwrap();
        dev.dn_delta_norm_gate_prefill(
            &conv_b, &ba_b, &qkvz_b, &dt_b, &a_b, &nw_b, &ssm_pf, &out_pf, n, n_v, n_k, hd, ch, qk,
            stride, eps,
        )
        .unwrap();

        let o_r = read_f32(&out_ref, n * vd);
        let o_p = read_f32(&out_pf, n * vd);
        let s_r = read_f32(&ssm_ref, n_v * hd * hd);
        let s_p = read_f32(&ssm_pf, n_v * hd * hd);
        let max_o = o_r
            .iter()
            .zip(&o_p)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_s = s_r
            .iter()
            .zip(&s_p)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_o < 2e-2 && max_s < 2e-2,
            "dn_delta_prefill n={n}: max_o={max_o}, max_s={max_s}"
        );

        if n == 512 {
            for _ in 0..2 {
                dev.dn_delta_norm_gate(
                    Some(&conv_b),
                    Some(&ba_b),
                    Some(&qkvz_b),
                    &dt_b,
                    &a_b,
                    Some(&nw_b),
                    &ssm_ref,
                    Some(&out_ref),
                    None,
                    n,
                    n_v,
                    n_k,
                    hd,
                    ch,
                    qk,
                    stride,
                    eps,
                    None,
                    true,
                )
                .unwrap();
            }
            dev.wait().unwrap();
            let t0 = Instant::now();
            for _ in 0..5 {
                dev.dn_delta_norm_gate(
                    Some(&conv_b),
                    Some(&ba_b),
                    Some(&qkvz_b),
                    &dt_b,
                    &a_b,
                    Some(&nw_b),
                    &ssm_ref,
                    Some(&out_ref),
                    None,
                    n,
                    n_v,
                    n_k,
                    hd,
                    ch,
                    qk,
                    stride,
                    eps,
                    None,
                    true,
                )
                .unwrap();
            }
            dev.wait().unwrap();
            let old_us = t0.elapsed().as_secs_f64() * 1e6 / 5.0;

            for _ in 0..2 {
                dev.dn_delta_norm_gate_prefill(
                    &conv_b, &ba_b, &qkvz_b, &dt_b, &a_b, &nw_b, &ssm_pf, &out_pf, n, n_v, n_k, hd,
                    ch, qk, stride, eps,
                )
                .unwrap();
            }
            dev.wait().unwrap();
            let t1 = Instant::now();
            for _ in 0..5 {
                dev.dn_delta_norm_gate_prefill(
                    &conv_b, &ba_b, &qkvz_b, &dt_b, &a_b, &nw_b, &ssm_pf, &out_pf, n, n_v, n_k, hd,
                    ch, qk, stride, eps,
                )
                .unwrap();
            }
            dev.wait().unwrap();
            let pf_us = t1.elapsed().as_secs_f64() * 1e6 / 5.0;
            eprintln!(
                "dn_delta_norm_gate n=512: sequential={old_us:.1} us vs chunked_wy_xmx={pf_us:.1} us \
                 ({:.2}x, max_o={max_o:.4}, max_s={max_s:.4})",
                old_us / pf_us
            );
        }
    }
}
