//! End-to-end prefill == decode tests for `Lfm2Gpu` (`lfm2`, `lfm2moe`) and
//! `Inkling2Gpu` (`inkling2`, `inkling2_loop`) on `CpuBackend`.

use rustico_cpu::CpuBackend;
use rustico_gguf::{GgmlType, GgufModel, Value, ValueType, writer::GgufWriter};
use rustico_model::inkling2::Inkling2Config;
use rustico_model::lfm2::Lfm2Config;
use rustico_model::moe_arch::GeneralMoeConfig;
use rustico_model::qwen35moe::Qwen35MoeConfig;
use rustico_model::universal::inkling2::Inkling2Gpu;
use rustico_model::universal::lfm2::Lfm2Gpu;
use rustico_model::universal::moe::GeneralMoeGpu;
use rustico_model::universal::qwen35moe::Qwen35MoeGpu;

fn f32_bytes(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = ((s as i64 as f64) / (i64::MAX as f64)) as f32 * scale;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn ones_bytes(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&1.0f32.to_le_bytes());
    }
    out
}

fn add_t(w: &mut GgufWriter, name: impl Into<String>, dims: &[u64], data: Vec<u8>) {
    w.add_tensor(name, dims, GgmlType::F32, data).unwrap();
}

fn build_toy_lfm2(arch: &str) -> Vec<u8> {
    let e = 16usize;
    let ff = 24usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 4usize;
    let vocab = 12usize;
    let l_cache = 3usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let is_moe = arch == "lfm2moe";

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String(arch.into()))
        .add_kv(format!("{arch}.block_count"), Value::U32(2))
        .add_kv(format!("{arch}.embedding_length"), Value::U32(e as u32))
        .add_kv(format!("{arch}.feed_forward_length"), Value::U32(ff as u32))
        .add_kv(
            format!("{arch}.attention.head_count"),
            Value::U32(nh as u32),
        )
        .add_kv(
            format!("{arch}.attention.head_count_kv"),
            Value::Array(ValueType::U32, vec![Value::U32(0), Value::U32(nkv as u32)]),
        )
        .add_kv(
            format!("{arch}.attention.key_length"),
            Value::U32(hd as u32),
        )
        .add_kv(format!("{arch}.context_length"), Value::U32(64))
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        )
        .add_kv(format!("{arch}.rope.freq_base"), Value::F32(10000.0))
        .add_kv(
            format!("{arch}.shortconv.l_cache"),
            Value::U32(l_cache as u32),
        )
        .add_kv(format!("{arch}.vocab_size"), Value::U32(vocab as u32));
    if is_moe {
        w.add_kv(format!("{arch}.leading_dense_block_count"), Value::U32(1))
            .add_kv(format!("{arch}.expert_count"), Value::U32(n_exp as u32))
            .add_kv(
                format!("{arch}.expert_used_count"),
                Value::U32(n_used as u32),
            )
            .add_kv(
                format!("{arch}.expert_feed_forward_length"),
                Value::U32(ff as u32),
            )
            .add_kv(format!("{arch}.expert_gating_func"), Value::U32(2));
    }

    add_t(
        &mut w,
        "token_embd.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 1, 0.2),
    );
    add_t(&mut w, "token_embd_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "output.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 2, 0.2),
    );

    for il in 0..2usize {
        add_t(
            &mut w,
            format!("blk.{il}.attn_norm.weight"),
            &[e as u64],
            ones_bytes(e),
        );
        add_t(
            &mut w,
            format!("blk.{il}.ffn_norm.weight"),
            &[e as u64],
            ones_bytes(e),
        );
        if il == 0 {
            add_t(
                &mut w,
                format!("blk.{il}.shortconv.in_proj.weight"),
                &[e as u64, (3 * e) as u64],
                f32_bytes(e * 3 * e, 10 + il as u64, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.shortconv.conv.weight"),
                &[l_cache as u64, e as u64],
                f32_bytes(l_cache * e, 20 + il as u64, 0.2),
            );
            add_t(
                &mut w,
                format!("blk.{il}.shortconv.out_proj.weight"),
                &[e as u64, e as u64],
                f32_bytes(e * e, 30 + il as u64, 0.15),
            );
        } else {
            add_t(
                &mut w,
                format!("blk.{il}.attn_q_norm.weight"),
                &[hd as u64],
                ones_bytes(hd),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_k_norm.weight"),
                &[hd as u64],
                ones_bytes(hd),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_q.weight"),
                &[e as u64, (nh * hd) as u64],
                f32_bytes(e * nh * hd, 40, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_k.weight"),
                &[e as u64, (nkv * hd) as u64],
                f32_bytes(e * nkv * hd, 41, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_v.weight"),
                &[e as u64, (nkv * hd) as u64],
                f32_bytes(e * nkv * hd, 42, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_output.weight"),
                &[(nh * hd) as u64, e as u64],
                f32_bytes(nh * hd * e, 43, 0.15),
            );
        }
        if is_moe && il >= 1 {
            add_t(
                &mut w,
                format!("blk.{il}.ffn_gate_inp.weight"),
                &[e as u64, n_exp as u64],
                f32_bytes(e * n_exp, 50, 0.2),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_exp_probs_b.bias"),
                &[n_exp as u64],
                f32_bytes(n_exp, 51, 0.05),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_gate_exps.weight"),
                &[e as u64, ff as u64, n_exp as u64],
                f32_bytes(e * ff * n_exp, 52, 0.1),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_up_exps.weight"),
                &[e as u64, ff as u64, n_exp as u64],
                f32_bytes(e * ff * n_exp, 53, 0.1),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_down_exps.weight"),
                &[ff as u64, e as u64, n_exp as u64],
                f32_bytes(ff * e * n_exp, 54, 0.1),
            );
        } else {
            add_t(
                &mut w,
                format!("blk.{il}.ffn_gate.weight"),
                &[e as u64, ff as u64],
                f32_bytes(e * ff, 60 + il as u64, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_up.weight"),
                &[e as u64, ff as u64],
                f32_bytes(e * ff, 70 + il as u64, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_down.weight"),
                &[ff as u64, e as u64],
                f32_bytes(ff * e, 80 + il as u64, 0.15),
            );
        }
    }
    w.to_bytes()
}

fn build_toy_inkling2(looped: bool) -> Vec<u8> {
    let arch = if looped { "inkling2_loop" } else { "inkling2" };
    let n_phys = if looped { 3usize } else { 2usize };
    let e = 16usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 4usize;
    let n_rel = 4usize;
    let n_swa = 4usize;
    let n_rel_ext = 8usize;
    let n_conv = 3usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let ff = 12usize;
    let vocab_pad = 16usize;
    let vocab_unpad = 12usize;
    let gate_rank = 4usize;

    let swa_pattern: Vec<Value> = (0..n_phys).map(|i| Value::Bool(i % 2 == 0)).collect();

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String(arch.into()))
        .add_kv(format!("{arch}.block_count"), Value::U32(n_phys as u32))
        .add_kv(format!("{arch}.embedding_length"), Value::U32(e as u32))
        .add_kv(
            format!("{arch}.attention.head_count"),
            Value::U32(nh as u32),
        )
        .add_kv(
            format!("{arch}.attention.head_count_kv"),
            Value::U32(nkv as u32),
        )
        .add_kv(
            format!("{arch}.attention.key_length"),
            Value::U32(hd as u32),
        )
        .add_kv(format!("{arch}.context_length"), Value::U32(64))
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        )
        .add_kv(format!("{arch}.attention.qk_clip"), Value::F32(4.0))
        .add_kv(format!("{arch}.attn_res.block_size"), Value::U32(1))
        .add_kv(
            format!("{arch}.shortconv.l_cache"),
            Value::U32(n_conv as u32),
        )
        .add_kv(
            format!("{arch}.attention.relative_length"),
            Value::U32(n_rel as u32),
        )
        .add_kv(
            format!("{arch}.attention.relative_extent"),
            Value::U32(n_rel_ext as u32),
        )
        .add_kv(format!("{arch}.attention.relative_clip"), Value::F32(4.0))
        .add_kv(format!("{arch}.attention.log_scale_floor"), Value::U32(2))
        .add_kv(format!("{arch}.attention.log_scale_alpha"), Value::F32(0.1))
        .add_kv(format!("{arch}.vocab_size"), Value::U32(vocab_pad as u32))
        .add_kv(
            format!("{arch}.vocab_size_unpadded"),
            Value::U32(vocab_unpad as u32),
        )
        .add_kv(
            format!("{arch}.attention.sliding_window"),
            Value::U32(n_swa as u32),
        )
        .add_kv(
            format!("{arch}.attention.sliding_window_pattern"),
            Value::Array(ValueType::Bool, swa_pattern),
        )
        .add_kv(format!("{arch}.expert_count"), Value::U32(n_exp as u32))
        .add_kv(
            format!("{arch}.expert_used_count"),
            Value::U32(n_used as u32),
        )
        .add_kv(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(ff as u32),
        )
        .add_kv(format!("{arch}.activation.situ_beta"), Value::F32(2.0))
        .add_kv(
            format!("{arch}.activation.situ_linear_beta"),
            Value::F32(2.0),
        )
        .add_kv(format!("{arch}.expert_weights_scale"), Value::F32(1.0))
        .add_kv(format!("{arch}.final_logit_softcapping"), Value::F32(30.0));

    if looped {
        w.add_kv(format!("{arch}.loop.start"), Value::U32(1))
            .add_kv(format!("{arch}.loop.end"), Value::U32(2))
            .add_kv(format!("{arch}.loop.count"), Value::U32(2))
            .add_kv(
                format!("{arch}.loop.gate_rank"),
                Value::U32(gate_rank as u32),
            );
    }

    add_t(
        &mut w,
        "token_embd.weight",
        &[e as u64, vocab_pad as u64],
        f32_bytes(e * vocab_pad, 1, 0.2),
    );
    add_t(&mut w, "token_embd_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "output.weight",
        &[e as u64, vocab_pad as u64],
        f32_bytes(e * vocab_pad, 2, 0.2),
    );
    add_t(&mut w, "output_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "output_res_query.weight",
        &[e as u64],
        f32_bytes(e, 3, 0.2),
    );

    for i in 0..n_phys {
        let is_swa = i % 2 == 0;
        let extent = if is_swa { n_swa } else { n_rel_ext };
        let b = (i as u64 + 1) * 100;
        add_t(
            &mut w,
            format!("blk.{i}.attn_q.weight"),
            &[e as u64, (nh * hd) as u64],
            f32_bytes(e * nh * hd, b + 1, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_k.weight"),
            &[e as u64, (nkv * hd) as u64],
            f32_bytes(e * nkv * hd, b + 2, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_v.weight"),
            &[e as u64, (nkv * hd) as u64],
            f32_bytes(e * nkv * hd, b + 3, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_output.weight"),
            &[(nh * hd) as u64, e as u64],
            f32_bytes(nh * hd * e, b + 4, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_gate.weight"),
            &[e as u64, (nh * hd) as u64],
            f32_bytes(e * nh * hd, b + 5, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_q_clip.weight"),
            &[hd as u64, nh as u64],
            ones_bytes(hd * nh),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_sink_proj.weight"),
            &[e as u64, nh as u64],
            f32_bytes(e * nh, b + 6, 0.1),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_rel.weight"),
            &[e as u64, (n_rel * nh) as u64],
            f32_bytes(e * n_rel * nh, b + 7, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_rel_bias.weight"),
            &[n_rel as u64, extent as u64],
            f32_bytes(n_rel * extent, b + 8, 0.1),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_rel_clip.weight"),
            &[n_rel as u64, nh as u64],
            ones_bytes(n_rel * nh),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_k_conv.weight"),
            &[n_conv as u64, (nkv * hd) as u64],
            f32_bytes(n_conv * nkv * hd, b + 9, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_v_conv.weight"),
            &[n_conv as u64, (nkv * hd) as u64],
            f32_bytes(n_conv * nkv * hd, b + 10, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.attn_post_conv.weight"),
            &[n_conv as u64, e as u64],
            f32_bytes(n_conv * e, b + 11, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{i}.ffn_post_conv.weight"),
            &[n_conv as u64, e as u64],
            f32_bytes(n_conv * e, b + 12, 0.15),
        );

        if is_swa {
            add_t(
                &mut w,
                format!("blk.{i}.attn_norm.weight"),
                &[e as u64],
                ones_bytes(e),
            );
        } else {
            add_t(
                &mut w,
                format!("blk.{i}.attn_q_inp_norm.weight"),
                &[e as u64],
                ones_bytes(e),
            );
            add_t(
                &mut w,
                format!("blk.{i}.attn_k_inp_norm.weight"),
                &[e as u64],
                ones_bytes(e),
            );
            add_t(
                &mut w,
                format!("blk.{i}.attn_v_inp_norm.weight"),
                &[e as u64],
                ones_bytes(e),
            );
            add_t(
                &mut w,
                format!("blk.{i}.attn_k_conv_proj.weight"),
                &[e as u64, (n_conv * nkv) as u64],
                f32_bytes(e * n_conv * nkv, b + 13, 0.1),
            );
            add_t(
                &mut w,
                format!("blk.{i}.attn_v_conv_proj.weight"),
                &[e as u64, (n_conv * nkv) as u64],
                f32_bytes(e * n_conv * nkv, b + 14, 0.1),
            );
        }
        if i > 0 {
            let nq = if is_swa { 1 } else { 3 };
            add_t(
                &mut w,
                format!("blk.{i}.attn_res_query.weight"),
                &[e as u64, nq as u64],
                f32_bytes(e * nq, b + 15, 0.2),
            );
        }
        add_t(
            &mut w,
            format!("blk.{i}.ffn_res_query.weight"),
            &[e as u64],
            f32_bytes(e, b + 16, 0.2),
        );
        add_t(
            &mut w,
            format!("blk.{i}.ffn_norm.weight"),
            &[e as u64],
            ones_bytes(e),
        );
        add_t(
            &mut w,
            format!("blk.{i}.ffn_gate_inp.weight"),
            &[e as u64, n_exp as u64],
            f32_bytes(e * n_exp, b + 17, 0.2),
        );
        add_t(
            &mut w,
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[e as u64, (2 * ff) as u64, n_exp as u64],
            f32_bytes(e * 2 * ff * n_exp, b + 18, 0.1),
        );
        add_t(
            &mut w,
            format!("blk.{i}.ffn_down_exps.weight"),
            &[ff as u64, e as u64, n_exp as u64],
            f32_bytes(ff * e * n_exp, b + 19, 0.1),
        );
    }

    if looped {
        let il = 1usize;
        add_t(
            &mut w,
            format!("blk.{il}.loop_msg_query.weight"),
            &[e as u64, 4],
            f32_bytes(e * 4, 900, 0.2),
        );
        for (ci, c) in ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"]
            .iter()
            .enumerate()
        {
            let s = 910 + ci as u64 * 3;
            add_t(
                &mut w,
                format!("blk.{il}.loop_{c}_down.weight"),
                &[(2 * e) as u64, gate_rank as u64],
                f32_bytes(2 * e * gate_rank, s, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.loop_{c}_gain.weight"),
                &[gate_rank as u64, e as u64],
                f32_bytes(gate_rank * e, s + 1, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.loop_{c}_forget.weight"),
                &[gate_rank as u64, e as u64],
                f32_bytes(gate_rank * e, s + 2, 0.15),
            );
        }
    }

    w.to_bytes()
}

#[test]
fn toy_lfm2_and_lfm2moe_prefill_equals_decode() {
    let prompt = [1u32, 3, 5, 7, 2];
    for arch in ["lfm2", "lfm2moe"] {
        let path =
            std::env::temp_dir().join(format!("rustico-toy-{arch}-{}.gguf", std::process::id()));
        std::fs::write(&path, build_toy_lfm2(arch)).unwrap();
        let m = GgufModel::open(&path).unwrap();
        let cfg = Lfm2Config::from_header(m.header()).unwrap();
        cfg.validate_tensors(&m).unwrap();
        let mut net = Lfm2Gpu::new(CpuBackend::new(), cfg, &m, 32).unwrap();

        let mut st_batch = net.new_state();
        let batch = net.forward(&mut st_batch, &prompt, true).unwrap().unwrap();

        let mut st_seq = net.new_state();
        let mut seq = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            if let Some(l) = net
                .forward(&mut st_seq, &[tok], i + 1 == prompt.len())
                .unwrap()
            {
                seq = l;
            }
        }
        let _ = std::fs::remove_file(&path);
        let max_diff = batch
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "{arch}: prefill vs decode max_diff={max_diff}"
        );
    }
}

#[test]
fn toy_inkling2_and_inkling2_loop_prefill_equals_decode() {
    let prompt = [1u32, 4, 2, 7, 5];
    for looped in [false, true] {
        let name = if looped { "inkling2_loop" } else { "inkling2" };
        let path =
            std::env::temp_dir().join(format!("rustico-toy-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, build_toy_inkling2(looped)).unwrap();
        let m = GgufModel::open(&path).unwrap();
        let cfg = Inkling2Config::from_header(m.header()).unwrap();
        cfg.validate_tensors(&m).unwrap();
        let mut net = Inkling2Gpu::new(CpuBackend::new(), cfg, &m, 32).unwrap();

        let mut st_batch = net.new_state();
        let batch = net.forward(&mut st_batch, &prompt, true).unwrap().unwrap();
        assert_eq!(batch.len(), 12);

        let mut st_seq = net.new_state();
        let mut seq = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            if let Some(l) = net
                .forward(&mut st_seq, &[tok], i + 1 == prompt.len())
                .unwrap()
            {
                seq = l;
            }
        }
        let _ = std::fs::remove_file(&path);
        let max_diff = batch
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "{name}: prefill vs decode max_diff={max_diff}"
        );
    }
}

fn build_toy_qwen35moe(fused_exps: bool) -> Vec<u8> {
    let arch = "qwen35moe";
    let e = 16usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 4usize;
    let vocab = 12usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let ff_exp = 16usize;
    let ff_shexp = 16usize;
    let d_conv = 3usize;
    let nk = 2usize;
    let nv = 4usize;
    let hk = 4usize;
    let hv = 4usize;
    let d_inner = nv * hv;
    let conv_dim = 2 * nk * hk + d_inner;

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String(arch.into()))
        .add_kv(format!("{arch}.block_count"), Value::U32(2))
        .add_kv(format!("{arch}.embedding_length"), Value::U32(e as u32))
        .add_kv(
            format!("{arch}.attention.head_count"),
            Value::U32(nh as u32),
        )
        .add_kv(
            format!("{arch}.attention.head_count_kv"),
            Value::U32(nkv as u32),
        )
        .add_kv(
            format!("{arch}.attention.key_length"),
            Value::U32(hd as u32),
        )
        .add_kv(format!("{arch}.context_length"), Value::U32(64))
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        )
        .add_kv(format!("{arch}.rope.freq_base"), Value::F32(10000.0))
        .add_kv(
            format!("{arch}.rope.dimension_count"),
            Value::U32(hd as u32),
        )
        .add_kv(format!("{arch}.ssm.conv_kernel"), Value::U32(d_conv as u32))
        .add_kv(format!("{arch}.ssm.inner_size"), Value::U32(d_inner as u32))
        .add_kv(format!("{arch}.ssm.state_size"), Value::U32(hk as u32))
        .add_kv(format!("{arch}.ssm.time_step_rank"), Value::U32(nv as u32))
        .add_kv(format!("{arch}.ssm.group_count"), Value::U32(nk as u32))
        .add_kv(
            format!("{arch}.attention.recurrent_layers"),
            Value::Array(ValueType::Bool, vec![Value::Bool(true), Value::Bool(false)]),
        )
        .add_kv(format!("{arch}.expert_count"), Value::U32(n_exp as u32))
        .add_kv(
            format!("{arch}.expert_used_count"),
            Value::U32(n_used as u32),
        )
        .add_kv(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(ff_exp as u32),
        )
        .add_kv(
            format!("{arch}.expert_shared_feed_forward_length"),
            Value::U32(ff_shexp as u32),
        )
        .add_kv(format!("{arch}.vocab_size"), Value::U32(vocab as u32));

    add_t(
        &mut w,
        "token_embd.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 1, 0.2),
    );
    add_t(&mut w, "output_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "output.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 2, 0.2),
    );

    for il in 0..2usize {
        let b = (il as u64 + 1) * 200;
        add_t(
            &mut w,
            format!("blk.{il}.attn_norm.weight"),
            &[e as u64],
            ones_bytes(e),
        );
        add_t(
            &mut w,
            format!("blk.{il}.post_attention_norm.weight"),
            &[e as u64],
            ones_bytes(e),
        );
        if il == 0 {
            add_t(
                &mut w,
                format!("blk.{il}.attn_qkv.weight"),
                &[e as u64, conv_dim as u64],
                f32_bytes(e * conv_dim, b + 1, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_gate.weight"),
                &[e as u64, d_inner as u64],
                f32_bytes(e * d_inner, b + 2, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ssm_conv1d.weight"),
                &[d_conv as u64, conv_dim as u64],
                f32_bytes(d_conv * conv_dim, b + 3, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ssm_dt.bias"),
                &[nv as u64],
                f32_bytes(nv, b + 4, 0.1),
            );
            let mut neg_a = Vec::with_capacity(nv * 4);
            for _ in 0..nv {
                neg_a.extend_from_slice(&(-0.5f32).to_le_bytes());
            }
            add_t(&mut w, format!("blk.{il}.ssm_a"), &[nv as u64], neg_a);
            add_t(
                &mut w,
                format!("blk.{il}.ssm_beta.weight"),
                &[e as u64, nv as u64],
                f32_bytes(e * nv, b + 5, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ssm_alpha.weight"),
                &[e as u64, nv as u64],
                f32_bytes(e * nv, b + 6, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ssm_norm.weight"),
                &[hv as u64],
                ones_bytes(hv),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ssm_out.weight"),
                &[d_inner as u64, e as u64],
                f32_bytes(d_inner * e, b + 7, 0.15),
            );
        } else {
            add_t(
                &mut w,
                format!("blk.{il}.attn_q.weight"),
                &[e as u64, (2 * nh * hd) as u64],
                f32_bytes(e * 2 * nh * hd, b + 1, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_k.weight"),
                &[e as u64, (nkv * hd) as u64],
                f32_bytes(e * nkv * hd, b + 2, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_v.weight"),
                &[e as u64, (nkv * hd) as u64],
                f32_bytes(e * nkv * hd, b + 3, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_output.weight"),
                &[(nh * hd) as u64, e as u64],
                f32_bytes(nh * hd * e, b + 4, 0.15),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_q_norm.weight"),
                &[hd as u64],
                ones_bytes(hd),
            );
            add_t(
                &mut w,
                format!("blk.{il}.attn_k_norm.weight"),
                &[hd as u64],
                ones_bytes(hd),
            );
        }
        add_t(
            &mut w,
            format!("blk.{il}.ffn_gate_inp.weight"),
            &[e as u64, n_exp as u64],
            f32_bytes(e * n_exp, b + 10, 0.2),
        );
        if fused_exps {
            add_t(
                &mut w,
                format!("blk.{il}.ffn_gate_up_exps.weight"),
                &[e as u64, (2 * ff_exp) as u64, n_exp as u64],
                f32_bytes(e * 2 * ff_exp * n_exp, b + 11, 0.1),
            );
        } else {
            add_t(
                &mut w,
                format!("blk.{il}.ffn_gate_exps.weight"),
                &[e as u64, ff_exp as u64, n_exp as u64],
                f32_bytes(e * ff_exp * n_exp, b + 11, 0.1),
            );
            add_t(
                &mut w,
                format!("blk.{il}.ffn_up_exps.weight"),
                &[e as u64, ff_exp as u64, n_exp as u64],
                f32_bytes(e * ff_exp * n_exp, b + 12, 0.1),
            );
        }
        add_t(
            &mut w,
            format!("blk.{il}.ffn_down_exps.weight"),
            &[ff_exp as u64, e as u64, n_exp as u64],
            f32_bytes(ff_exp * e * n_exp, b + 13, 0.1),
        );
        add_t(
            &mut w,
            format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[e as u64],
            f32_bytes(e, b + 14, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{il}.ffn_gate_shexp.weight"),
            &[e as u64, ff_shexp as u64],
            f32_bytes(e * ff_shexp, b + 15, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{il}.ffn_up_shexp.weight"),
            &[e as u64, ff_shexp as u64],
            f32_bytes(e * ff_shexp, b + 16, 0.15),
        );
        add_t(
            &mut w,
            format!("blk.{il}.ffn_down_shexp.weight"),
            &[ff_shexp as u64, e as u64],
            f32_bytes(ff_shexp * e, b + 17, 0.15),
        );
    }
    w.to_bytes()
}

#[test]
fn toy_qwen35moe_native_and_fused_prefill_equals_decode() {
    let prompt = [1u32, 4, 2, 7, 5];
    for fused in [false, true] {
        let tag = if fused { "fused" } else { "native" };
        let path = std::env::temp_dir().join(format!(
            "rustico-toy-qwen35moe-{tag}-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, build_toy_qwen35moe(fused)).unwrap();
        let m = GgufModel::open(&path).unwrap();
        let cfg = Qwen35MoeConfig::from_header(m.header()).unwrap();
        cfg.validate_tensors(&m).unwrap();
        let mut net = Qwen35MoeGpu::new(CpuBackend::new(), cfg, &m, 32).unwrap();

        let mut st_batch = net.new_state();
        let batch = net.forward(&mut st_batch, &prompt, true).unwrap().unwrap();
        let mut st_seq = net.new_state();
        let mut seq = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            if let Some(l) = net
                .forward(&mut st_seq, &[tok], i + 1 == prompt.len())
                .unwrap()
            {
                seq = l;
            }
        }
        let _ = std::fs::remove_file(&path);
        let max_diff = batch
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "qwen35moe ({tag}): prefill vs decode max_diff={max_diff}"
        );
    }
}

#[test]
fn toy_qwen3moe_native_backend_moe_prefill_equals_decode() {
    let arch = "qwen3moe";
    let e = 16usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 4usize;
    let vocab = 12usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let ff = 16usize;
    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String(arch.into()))
        .add_kv(format!("{arch}.block_count"), Value::U32(1))
        .add_kv(format!("{arch}.embedding_length"), Value::U32(e as u32))
        .add_kv(format!("{arch}.feed_forward_length"), Value::U32(ff as u32))
        .add_kv(
            format!("{arch}.attention.head_count"),
            Value::U32(nh as u32),
        )
        .add_kv(
            format!("{arch}.attention.head_count_kv"),
            Value::U32(nkv as u32),
        )
        .add_kv(
            format!("{arch}.attention.key_length"),
            Value::U32(hd as u32),
        )
        .add_kv(format!("{arch}.context_length"), Value::U32(64))
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        )
        .add_kv(format!("{arch}.rope.freq_base"), Value::F32(10000.0))
        .add_kv(format!("{arch}.expert_count"), Value::U32(n_exp as u32))
        .add_kv(
            format!("{arch}.expert_used_count"),
            Value::U32(n_used as u32),
        )
        .add_kv(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(ff as u32),
        )
        .add_kv(format!("{arch}.vocab_size"), Value::U32(vocab as u32));
    add_t(
        &mut w,
        "token_embd.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 1, 0.2),
    );
    add_t(&mut w, "output_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "output.weight",
        &[e as u64, vocab as u64],
        f32_bytes(e * vocab, 2, 0.2),
    );
    add_t(&mut w, "blk.0.attn_norm.weight", &[e as u64], ones_bytes(e));
    add_t(&mut w, "blk.0.ffn_norm.weight", &[e as u64], ones_bytes(e));
    add_t(
        &mut w,
        "blk.0.attn_q.weight",
        &[e as u64, (nh * hd) as u64],
        f32_bytes(e * nh * hd, 3, 0.15),
    );
    add_t(
        &mut w,
        "blk.0.attn_k.weight",
        &[e as u64, (nkv * hd) as u64],
        f32_bytes(e * nkv * hd, 4, 0.15),
    );
    add_t(
        &mut w,
        "blk.0.attn_v.weight",
        &[e as u64, (nkv * hd) as u64],
        f32_bytes(e * nkv * hd, 5, 0.15),
    );
    add_t(
        &mut w,
        "blk.0.attn_output.weight",
        &[(nh * hd) as u64, e as u64],
        f32_bytes(nh * hd * e, 6, 0.15),
    );
    add_t(
        &mut w,
        "blk.0.attn_q_norm.weight",
        &[hd as u64],
        ones_bytes(hd),
    );
    add_t(
        &mut w,
        "blk.0.attn_k_norm.weight",
        &[hd as u64],
        ones_bytes(hd),
    );
    add_t(
        &mut w,
        "blk.0.ffn_gate_inp.weight",
        &[e as u64, n_exp as u64],
        f32_bytes(e * n_exp, 7, 0.2),
    );
    add_t(
        &mut w,
        "blk.0.ffn_gate_exps.weight",
        &[e as u64, ff as u64, n_exp as u64],
        f32_bytes(e * ff * n_exp, 8, 0.1),
    );
    add_t(
        &mut w,
        "blk.0.ffn_up_exps.weight",
        &[e as u64, ff as u64, n_exp as u64],
        f32_bytes(e * ff * n_exp, 9, 0.1),
    );
    add_t(
        &mut w,
        "blk.0.ffn_down_exps.weight",
        &[ff as u64, e as u64, n_exp as u64],
        f32_bytes(ff * e * n_exp, 10, 0.1),
    );

    let path = std::env::temp_dir().join(format!(
        "rustico-toy-qwen3moe-gpu-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, w.to_bytes()).unwrap();
    let m = GgufModel::open(&path).unwrap();
    let cfg = GeneralMoeConfig::from_header(m.header()).unwrap();
    cfg.validate_tensors(&m).unwrap();
    let mut net = GeneralMoeGpu::new(CpuBackend::new(), cfg, &m, 32).unwrap();

    let prompt = [1u32, 3, 5, 7];
    let mut st_batch = net.new_state();
    let batch = net.forward(&mut st_batch, &prompt, true).unwrap().unwrap();
    let mut st_seq = net.new_state();
    let mut seq = Vec::new();
    for (i, &tok) in prompt.iter().enumerate() {
        if let Some(l) = net
            .forward(&mut st_seq, &[tok], i + 1 == prompt.len())
            .unwrap()
        {
            seq = l;
        }
    }
    let _ = std::fs::remove_file(&path);
    let max_diff = batch
        .iter()
        .zip(&seq)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "qwen3moe GPU native moe: max_diff={max_diff}"
    );
}
