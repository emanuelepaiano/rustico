//! Synthetic end-to-end tests for `rustico-deepseek41` (config, mHC, CSA, MoE, and `--ple` Engram).

use std::path::Path;

use rustico_deepseek41::{DeepSeek41Config, DeepSeek41Cpu, PleTable};
use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgmlType, GgufFile, GgufModel, Value, ValueType};

fn det_f32(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..len)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn build_synthetic_pair(ple_scale: f32) -> (GgufModel, GgufFile) {
    // 4-layer mini DeepSeek-V4.1:
    //   layer 0: pure sliding window (compress_ratio=0)
    //   layer 1: Engram (--ple) + sliding window (compress_ratio=0)
    //   layer 2: KV source + 2x temporal compressor + indexer + candidate source (compress_ratio=2)
    //   layer 3: shared-KV consumer + 2nd-level candidate indexer (compress_ratio=2)
    let n_layer = 4usize;
    let n_vocab = 32usize;
    let d = 16usize;
    let nh = 4usize;
    let hd = 8usize;
    let rd = 4usize;
    let q_rank = 8usize;
    let o_groups = 2usize;
    let o_rank = 6usize;
    let win = 4usize;
    let ih = 2usize;
    let id = 8usize;
    let hc = 4usize;
    let mix_hc = (2 + hc) * hc;
    let ne = 6usize;
    let topk_e = 2usize;
    let ff = 12usize;

    // PLE Engram config (1 layer = layer 1, ngram_size=3 -> 2-gram & 3-gram, 2 heads -> 4 cols)
    let ple_head_dim = 8usize;
    let ple_primes = [11u64, 13, 17, 19];
    let ple_offsets = [0u64, 11, 24, 41];
    let ple_total_rows = 60usize;
    let ple_cols = 4usize;

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String("deepseek41".into()));
    w.add_kv("deepseek41.block_count", Value::U32(n_layer as u32));
    w.add_kv("deepseek41.context_length", Value::U32(64));
    w.add_kv("deepseek41.embedding_length", Value::U32(d as u32));
    w.add_kv("deepseek41.attention.head_count", Value::U32(nh as u32));
    w.add_kv("deepseek41.attention.head_count_kv", Value::U32(1));
    w.add_kv("deepseek41.attention.key_length", Value::U32(hd as u32));
    w.add_kv("deepseek41.attention.value_length", Value::U32(hd as u32));
    w.add_kv("deepseek41.rope.dimension_count", Value::U32(rd as u32));
    w.add_kv(
        "deepseek41.attention.q_lora_rank",
        Value::U32(q_rank as u32),
    );
    w.add_kv(
        "deepseek41.attention.output_lora_rank",
        Value::U32(o_rank as u32),
    );
    w.add_kv(
        "deepseek41.attention.output_group_count",
        Value::U32(o_groups as u32),
    );
    w.add_kv(
        "deepseek41.attention.sliding_window",
        Value::U32(win as u32),
    );
    w.add_kv(
        "deepseek41.attention.layer_norm_rms_epsilon",
        Value::F32(1e-6),
    );
    w.add_kv("deepseek41.rope.freq_base", Value::F32(10000.0));
    w.add_kv(
        "deepseek41.attention.compress_rope_freq_base",
        Value::F32(160000.0),
    );
    w.add_kv(
        "deepseek41.rope.scaling.original_context_length",
        Value::U32(32),
    );
    w.add_kv("deepseek41.rope.scaling.factor", Value::F32(2.0));
    w.add_kv(
        "deepseek41.attention.compress_ratios",
        Value::Array(
            ValueType::I32,
            vec![Value::I32(0), Value::I32(0), Value::I32(2), Value::I32(2)],
        ),
    );
    w.add_kv(
        "deepseek41.attention.kv_source_layers",
        Value::Array(ValueType::U32, vec![Value::U32(2)]),
    );
    w.add_kv(
        "deepseek41.attention.indexer.source_layers",
        Value::Array(ValueType::U32, vec![Value::U32(2), Value::U32(3)]),
    );
    w.add_kv(
        "deepseek41.attention.indexer.head_count",
        Value::U32(ih as u32),
    );
    w.add_kv(
        "deepseek41.attention.indexer.key_length",
        Value::U32(id as u32),
    );
    w.add_kv("deepseek41.attention.indexer.top_k", Value::U32(4));
    w.add_kv(
        "deepseek41.attention.indexer.candidate_source_layer",
        Value::I32(2),
    );
    w.add_kv(
        "deepseek41.attention.indexer.candidate_block_size",
        Value::U32(2),
    );
    w.add_kv(
        "deepseek41.attention.indexer.candidate_top_k_blocks",
        Value::U32(2),
    );
    w.add_kv("deepseek41.hyper_connection.count", Value::U32(hc as u32));
    w.add_kv(
        "deepseek41.hyper_connection.sinkhorn_iterations",
        Value::U32(10),
    );
    w.add_kv("deepseek41.hyper_connection.epsilon", Value::F32(1e-6));
    w.add_kv("deepseek41.expert_count", Value::U32(ne as u32));
    w.add_kv("deepseek41.expert_used_count", Value::U32(topk_e as u32));
    w.add_kv("deepseek41.expert_shared_count", Value::U32(1));
    w.add_kv(
        "deepseek41.expert_feed_forward_length",
        Value::U32(ff as u32),
    );
    w.add_kv("deepseek41.expert_gating_func", Value::U32(4));
    w.add_kv("deepseek41.expert_weights_scale", Value::F32(1.5));
    w.add_kv("deepseek41.expert_weights_norm", Value::Bool(true));
    w.add_kv(
        "deepseek41.swiglu_clamp_exp",
        Value::Array(ValueType::F32, vec![Value::F32(10.0); n_layer]),
    );
    w.add_kv(
        "deepseek41.swiglu_clamp_shexp",
        Value::Array(ValueType::F32, vec![Value::F32(10.0); n_layer]),
    );
    // PLE Engram metadata
    w.add_kv(
        "deepseek41.ple.layers",
        Value::Array(ValueType::U32, vec![Value::U32(1)]),
    );
    w.add_kv("deepseek41.ple.ngram_size", Value::U32(3));
    w.add_kv("deepseek41.ple.heads_per_ngram", Value::U32(2));
    w.add_kv(
        "deepseek41.embedding_length_per_layer_input",
        Value::U32(ple_head_dim as u32),
    );
    w.add_kv(
        "deepseek41.ple.layer_multipliers",
        Value::Array(
            ValueType::U64,
            vec![Value::U64(131), Value::U64(257), Value::U64(521)],
        ),
    );
    w.add_kv(
        "deepseek41.ple.head_offsets",
        Value::Array(
            ValueType::U64,
            ple_offsets.iter().map(|&v| Value::U64(v)).collect(),
        ),
    );
    w.add_kv(
        "deepseek41.ple.head_vocab_sizes",
        Value::Array(
            ValueType::U64,
            ple_primes.iter().map(|&v| Value::U64(v)).collect(),
        ),
    );
    w.add_kv("deepseek41.engram.pad_token_id", Value::U32(2));
    w.add_kv(
        "deepseek41.engram.token_map",
        Value::Array(
            ValueType::I32,
            (0..n_vocab as i32).map(Value::I32).collect(),
        ),
    );

    fn add(w: &mut GgufWriter, name: String, dims: Vec<u64>, seed: usize, scale: f32) {
        let n: usize = dims.iter().map(|&v| v as usize).product();
        w.add_tensor(
            name,
            &dims,
            GgmlType::F32,
            bytes_f32(&det_f32(seed, n, scale)),
        )
        .unwrap();
    }
    fn add_ones(w: &mut GgufWriter, name: String, len: usize) {
        w.add_tensor(
            name,
            &[len as u64],
            GgmlType::F32,
            bytes_f32(&vec![1.0; len]),
        )
        .unwrap();
    }

    add(
        &mut w,
        "token_embd.weight".into(),
        vec![d as u64, n_vocab as u64],
        1,
        0.2,
    );
    add_ones(&mut w, "output_norm.weight".into(), d);
    add(
        &mut w,
        "output.weight".into(),
        vec![d as u64, n_vocab as u64],
        2,
        0.2,
    );

    for il in 0..n_layer {
        let s = 100 + il * 50;
        add_ones(&mut w, format!("blk.{il}.attn_norm.weight"), d);
        add_ones(&mut w, format!("blk.{il}.ffn_norm.weight"), d);
        add(
            &mut w,
            format!("blk.{il}.attn_q_a.weight"),
            vec![d as u64, q_rank as u64],
            s + 1,
            0.15,
        );
        add_ones(&mut w, format!("blk.{il}.attn_q_a_norm.weight"), q_rank);
        add(
            &mut w,
            format!("blk.{il}.attn_q_b.weight"),
            vec![q_rank as u64, (nh * hd) as u64],
            s + 2,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.attn_kv.weight"),
            vec![d as u64, hd as u64],
            s + 3,
            0.15,
        );
        add_ones(&mut w, format!("blk.{il}.attn_kv_a_norm.weight"), hd);
        add(
            &mut w,
            format!("blk.{il}.attn_sinks.weight"),
            vec![nh as u64],
            s + 4,
            0.1,
        );
        add(
            &mut w,
            format!("blk.{il}.attn_output_a.weight"),
            vec![(nh * hd / o_groups) as u64, o_rank as u64, o_groups as u64],
            s + 5,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.attn_output_b.weight"),
            vec![(o_groups * o_rank) as u64, d as u64],
            s + 6,
            0.15,
        );

        // mHC weights
        for sub in ["attn", "ffn"] {
            let ss = if sub == "attn" { s + 10 } else { s + 20 };
            add(
                &mut w,
                format!("blk.{il}.hc_{sub}_fn.weight"),
                vec![(hc * d) as u64, mix_hc as u64],
                ss,
                0.05,
            );
            add(
                &mut w,
                format!("blk.{il}.hc_{sub}_base.weight"),
                vec![mix_hc as u64],
                ss + 1,
                0.1,
            );
            add(
                &mut w,
                format!("blk.{il}.hc_{sub}_scale.weight"),
                vec![3],
                ss + 2,
                0.1,
            );
        }

        // MoE weights
        add(
            &mut w,
            format!("blk.{il}.ffn_gate_inp.weight"),
            vec![d as u64, ne as u64],
            s + 30,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.exp_probs_b.bias"),
            vec![ne as u64],
            s + 31,
            0.05,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_gate_exps.weight"),
            vec![d as u64, ff as u64, ne as u64],
            s + 32,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_up_exps.weight"),
            vec![d as u64, ff as u64, ne as u64],
            s + 33,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![ff as u64, d as u64, ne as u64],
            s + 34,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_gate_shexp.weight"),
            vec![d as u64, ff as u64],
            s + 35,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_up_shexp.weight"),
            vec![d as u64, ff as u64],
            s + 36,
            0.15,
        );
        add(
            &mut w,
            format!("blk.{il}.ffn_down_shexp.weight"),
            vec![ff as u64, d as u64],
            s + 37,
            0.15,
        );

        if il == 1 {
            add(
                &mut w,
                format!("blk.{il}.engram_gate.weight"),
                vec![d as u64, hc as u64],
                s + 40,
                0.5,
            );
            add(
                &mut w,
                format!("blk.{il}.engram_kv.weight"),
                vec![(ple_cols * ple_head_dim) as u64, ((hc + 1) * d) as u64],
                s + 41,
                0.2,
            );
        }
        if il == 2 {
            add(
                &mut w,
                format!("blk.{il}.attn_compressor_kv.weight"),
                vec![d as u64, hd as u64],
                s + 42,
                0.15,
            );
            add(
                &mut w,
                format!("blk.{il}.attn_compressor_gate.weight"),
                vec![d as u64, hd as u64],
                s + 43,
                0.15,
            );
            add_ones(&mut w, format!("blk.{il}.attn_compressor_norm.weight"), hd);
            add(
                &mut w,
                format!("blk.{il}.indexer.attn_k.weight"),
                vec![hd as u64, id as u64],
                s + 44,
                0.15,
            );
            add_ones(&mut w, format!("blk.{il}.indexer.k_norm.weight"), id);
        }
        if il == 2 || il == 3 {
            add(
                &mut w,
                format!("blk.{il}.indexer.attn_q_b.weight"),
                vec![q_rank as u64, (ih * id) as u64],
                s + 45,
                0.15,
            );
            add(
                &mut w,
                format!("blk.{il}.indexer.proj.weight"),
                vec![d as u64, ih as u64],
                s + 46,
                0.15,
            );
        }
    }

    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let uid = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let model_path = tmp_dir.join(format!(
        "ds41_synth_model_{pid}_{uid}_{}.gguf",
        (ple_scale * 1000.0) as u32
    ));
    let ple_path = tmp_dir.join(format!(
        "ds41_synth_ple_{pid}_{uid}_{}.gguf",
        (ple_scale * 1000.0) as u32
    ));
    std::fs::write(&model_path, w.to_bytes()).unwrap();

    let mut pw = GgufWriter::new();
    pw.add_kv("general.architecture", Value::String("deepseek41".into()));
    pw.add_tensor(
        "per_layer_token_embd.weight",
        &[ple_head_dim as u64, ple_total_rows as u64],
        GgmlType::F32,
        bytes_f32(&det_f32(999, ple_head_dim * ple_total_rows, ple_scale)),
    )
    .unwrap();
    std::fs::write(&ple_path, pw.to_bytes()).unwrap();

    let model = GgufModel::open(&model_path).unwrap();
    let ple_file = GgufFile::open(&ple_path).unwrap();
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&ple_path);
    (model, ple_file)
}

#[test]
fn synthetic_prefill_matches_incremental_decode() {
    let (model, ple_file) = build_synthetic_pair(0.3);
    let cfg = DeepSeek41Config::from_header(model.header()).unwrap();
    let ple_tbl = PleTable::from_gguf(&ple_file, cfg.ple.as_ref().unwrap()).unwrap();
    let engine = DeepSeek41Cpu::new(cfg, &model, Some(ple_tbl), 32).unwrap();

    let tokens = [3u32, 7, 11, 5, 19, 2];

    // Full 6-token prefill
    let mut st_full = engine.new_state();
    let logits_full = engine.forward(&mut st_full, &tokens).unwrap();
    assert_eq!(st_full.pos(), 6);
    assert!(logits_full.iter().all(|v| v.is_finite()));
    let max_ref = logits_full.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        max_ref > 1e-3,
        "expected non-trivial logits, got max={max_ref}"
    );

    // Prefill 4 tokens, then decode 1 + 1 tokens incrementally
    let mut st_inc = engine.new_state();
    let _ = engine.forward(&mut st_inc, &tokens[..4]).unwrap();
    let _ = engine.forward(&mut st_inc, &tokens[4..5]).unwrap();
    let logits_inc = engine.forward(&mut st_inc, &tokens[5..6]).unwrap();
    assert_eq!(st_inc.pos(), 6);

    let max_diff = logits_full
        .iter()
        .zip(&logits_inc)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "prefill vs incremental decode diverged: max_diff={max_diff} (max_ref={max_ref})"
    );
}

#[test]
fn synthetic_ple_engram_affects_logits() {
    let (model_a, ple_a) = build_synthetic_pair(0.0);
    let (model_b, ple_b) = build_synthetic_pair(0.5);
    let cfg_a = DeepSeek41Config::from_header(model_a.header()).unwrap();
    let cfg_b = DeepSeek41Config::from_header(model_b.header()).unwrap();
    let tbl_a = PleTable::from_gguf(&ple_a, cfg_a.ple.as_ref().unwrap()).unwrap();
    let tbl_b = PleTable::from_gguf(&ple_b, cfg_b.ple.as_ref().unwrap()).unwrap();
    let eng_a = DeepSeek41Cpu::new(cfg_a, &model_a, Some(tbl_a), 32).unwrap();
    let eng_b = DeepSeek41Cpu::new(cfg_b, &model_b, Some(tbl_b), 32).unwrap();

    let tokens = [4u32, 9, 15, 21];
    let mut sa = eng_a.new_state();
    let mut sb = eng_b.new_state();
    let la = eng_a.forward(&mut sa, &tokens).unwrap();
    let lb = eng_b.forward(&mut sb, &tokens).unwrap();
    let diff = la
        .iter()
        .zip(&lb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff > 1e-3,
        "PLE Engram table had no effect on logits: diff={diff}"
    );
}

#[test]
fn real_shard1_header_parses_if_present() {
    let path = Path::new(
        "/home/lele/.gemini/antigravity/brain/2a751384-16be-4d45-b9fd-8777a3a4d9bc/scratch/ds41-shard1.gguf",
    );
    if !path.exists() {
        return;
    }
    let f = GgufFile::open(path).unwrap();
    let cfg = DeepSeek41Config::from_header(&f.header).unwrap();
    assert_eq!(cfg.n_layer, 40);
    assert_eq!(cfg.n_embd, 5120);
    assert_eq!(cfg.n_vocab, 129280);
    assert_eq!(cfg.ctx_len, 1_048_576);
    assert_eq!(cfg.n_head, 64);
    assert_eq!(cfg.n_head_kv, 1);
    assert_eq!(cfg.head_dim, 512);
    assert_eq!(cfg.qk_rope_head_dim, 64);
    assert_eq!(cfg.q_lora_rank, 1280);
    assert_eq!(cfg.o_lora_rank, 1024);
    assert_eq!(cfg.o_groups, 8);
    assert_eq!(cfg.sliding_window, 128);
    assert_eq!(cfg.hc_mult, 4);
    assert_eq!(cfg.n_expert, 384);
    assert_eq!(cfg.n_expert_used, 6);
    assert_eq!(cfg.moe_ff, 2304);
    assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
    assert_eq!(cfg.index_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(cfg.candidate_source_layer, Some(20));
    let ple = cfg.ple.as_ref().unwrap();
    assert_eq!(ple.layers, vec![1, 14]);
    assert_eq!(ple.ngram_size, 4);
    assert_eq!(ple.heads_per_ngram, 8);
    assert_eq!(ple.head_dim, 256);
    assert_eq!(ple.token_map.len(), 129280);
}

#[test]
fn backend_gpu_engine_matches_cpu_reference_full_and_offloaded() {
    use rustico_cpu::CpuBackend;
    use rustico_deepseek41::DeepSeek41Gpu;

    let (model, ple_file) = build_synthetic_pair(0.3);
    let cfg = DeepSeek41Config::from_header(model.header()).unwrap();
    let ple_ref = PleTable::from_gguf(&ple_file, cfg.ple.as_ref().unwrap()).unwrap();
    let cpu = DeepSeek41Cpu::new(cfg.clone(), &model, Some(ple_ref), 32).unwrap();

    let tokens = [3u32, 7, 11, 5, 19, 2];
    let mut st_cpu = cpu.new_state();
    let logits_cpu = cpu.forward(&mut st_cpu, &tokens).unwrap();

    // 1. Full VRAM cache (`vram_budget = None` -> all experts on device)
    let ple_full = PleTable::from_gguf(&ple_file, cfg.ple.as_ref().unwrap()).unwrap();
    let mut gpu_full = DeepSeek41Gpu::new(
        CpuBackend::new(),
        cfg.clone(),
        &model,
        Some(ple_full),
        32,
        None,
    )
    .unwrap();
    assert_eq!(gpu_full.max_vram_experts_per_layer(), cfg.n_expert);
    let mut st_full = gpu_full.new_state();
    let logits_full = gpu_full.forward(&mut st_full, &tokens).unwrap();
    assert!(gpu_full.gpu_expert_hits > 0 && gpu_full.cpu_expert_runs == 0);
    let diff_full = logits_cpu
        .iter()
        .zip(&logits_full)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_full < 1e-4,
        "full-VRAM GPU diverged from CPU: {diff_full}"
    );

    // 2. Zero-expert VRAM budget (`vram_budget = Some(0)` -> dense on device, experts on CPU)
    let ple_off = PleTable::from_gguf(&ple_file, cfg.ple.as_ref().unwrap()).unwrap();
    let mut gpu_off = DeepSeek41Gpu::new(
        CpuBackend::new(),
        cfg.clone(),
        &model,
        Some(ple_off),
        32,
        Some(0),
    )
    .unwrap();
    assert_eq!(gpu_off.max_vram_experts_per_layer(), 0);
    let mut st_off = gpu_off.new_state();
    let _ = gpu_off.forward(&mut st_off, &tokens[..4]).unwrap();
    let _ = gpu_off.forward(&mut st_off, &tokens[4..5]).unwrap();
    let logits_off = gpu_off.forward(&mut st_off, &tokens[5..6]).unwrap();
    assert!(gpu_off.gpu_expert_hits == 0 && gpu_off.cpu_expert_runs > 0);
    let diff_off = logits_cpu
        .iter()
        .zip(&logits_off)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_off < 1e-4,
        "offloaded GPU diverged from CPU: {diff_off}"
    );
}
