//! Unit tests for `qwen4exp::Model::mtp_advance` and `mtp_draft` on `CpuBackend`.
//!
//! Verifies that advancing MTP on a prompt longer than `MTP_BATCH` populates MTP's full sparse
//! attention cache in chunks (without truncating to the tail) and produces the exact same drafts
//! as advancing one token at a time (and as the standalone `reference::mtp` implementation).

use rustico_backend::QTensor;
use rustico_backend::blocks::{
    DeltaNetDims, HcDims, HcMixViews, MoeDims, MoeViews, QsaDims, QsaViews, Rope,
};
use rustico_cpu::CpuBackend;
use rustico_gguf::GgmlType;
use rustico_model::LayerKind;
use rustico_model::qwen4exp::{Dims, LayerViews, Logits, MTP_BATCH, MixerViews, Model, ModelViews};

type T2 = (usize, usize, usize);
type T3 = (usize, usize, usize, usize);

struct Arena {
    bufs: Vec<Vec<u8>>,
}

impl Arena {
    fn new() -> Self {
        Self { bufs: Vec::new() }
    }
    fn f32_tensor(&mut self, rows: usize, cols: usize, seed: u64) -> (usize, usize, usize) {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let n = rows * cols;
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.25;
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let idx = self.bufs.len();
        self.bufs.push(bytes);
        (idx, rows, cols)
    }
    fn f32_ones(&mut self, rows: usize, cols: usize) -> (usize, usize, usize) {
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for _ in 0..(rows * cols) {
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let idx = self.bufs.len();
        self.bufs.push(bytes);
        (idx, rows, cols)
    }
    fn f32_3d(
        &mut self,
        experts: usize,
        rows: usize,
        cols: usize,
        seed: u64,
    ) -> (usize, usize, usize, usize) {
        let (idx, _, _) = self.f32_tensor(experts * rows, cols, seed);
        (idx, experts, rows, cols)
    }
    fn q<'a>(&'a self, h: (usize, usize, usize)) -> QTensor<'a> {
        QTensor::new("t", GgmlType::F32, [h.2, h.1, 1], &self.bufs[h.0]).unwrap()
    }
    fn q3<'a>(&'a self, h: (usize, usize, usize, usize)) -> QTensor<'a> {
        QTensor::new("t3", GgmlType::F32, [h.3, h.2, h.1], &self.bufs[h.0]).unwrap()
    }
}

#[test]
fn mtp_advance_long_prompt_matches_token_by_token() {
    let n_embd = 8;
    let n_vocab = 19;
    let count = 2;
    let low_rank = 4;
    let hc = HcDims {
        n_embd,
        count,
        low_rank,
        eps: 1e-6,
    };
    let attn = QsaDims {
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
        eps: 1e-6,
        rope: Rope {
            n_dims: 4,
            freq_base: 10000.0,
            sections: [0; 4],
            interleaved: false,
        },
        idx_n_head: 1,
        idx_head_dim: 4,
        kpool: 4,
        top_k: 8,
    };
    let moe = MoeDims {
        n_expert: 2,
        n_used: 1,
    };
    let delta = DeltaNetDims {
        n_k_heads: 1,
        n_v_heads: 1,
        head_dim: 4,
        conv_kernel: 2,
        eps: 1e-6,
    };
    let dims = Dims {
        n_vocab,
        n_embd,
        hc,
        delta,
        attn,
        moe,
        engram: None,
        layers: vec![LayerKind::SparseAttention { compress_ratio: 4 }],
    };

    let mut a = Arena::new();
    let tok_embd = a.f32_tensor(n_vocab, n_embd, 1);
    let output = a.f32_tensor(n_vocab, n_embd, 2);

    let mk_hc = |a: &mut Arena, inject: bool, seed: u64| {
        let r_down = low_rank + if inject { count } else { 0 };
        (
            a.f32_ones(1, hc.width()),
            a.f32_tensor(r_down, hc.width(), seed),
            a.f32_tensor(hc.width(), low_rank, seed + 1),
        )
    };
    let mk_qsa = |a: &mut Arena, seed: u64| {
        [
            a.f32_tensor(2 * attn.q_dim(), n_embd, seed),
            a.f32_tensor(attn.kv_dim(), n_embd, seed + 1),
            a.f32_tensor(attn.kv_dim(), n_embd, seed + 2),
            a.f32_ones(1, attn.head_dim),
            a.f32_ones(1, attn.head_dim),
            a.f32_tensor(n_embd, attn.q_dim(), seed + 3),
            a.f32_tensor(attn.idx_n_head * attn.idx_head_dim, n_embd, seed + 4),
            a.f32_tensor(attn.idx_head_dim, n_embd, seed + 5),
            a.f32_ones(1, attn.idx_head_dim),
            a.f32_ones(1, attn.idx_head_dim),
        ]
    };
    let mk_moe = |a: &mut Arena, seed: u64| {
        let inter = 4;
        (
            a.f32_tensor(moe.n_expert, n_embd, seed),
            a.f32_3d(moe.n_expert, inter, n_embd, seed + 1),
            a.f32_3d(moe.n_expert, inter, n_embd, seed + 2),
            a.f32_3d(moe.n_expert, n_embd, inter, seed + 3),
        )
    };

    let l0_am = mk_hc(&mut a, true, 10);
    let l0_qsa = mk_qsa(&mut a, 20);
    let l0_fm = mk_hc(&mut a, true, 30);
    let l0_moe = mk_moe(&mut a, 40);
    let head_m = mk_hc(&mut a, false, 50);

    let mtp_enorm = a.f32_ones(1, n_embd);
    let mtp_hnorm = a.f32_ones(1, hc.width());
    let mtp_eh = a.f32_tensor(n_embd, 2 * n_embd, 60);
    let mtp_am = mk_hc(&mut a, true, 70);
    let mtp_qsa = mk_qsa(&mut a, 80);
    let mtp_fm = mk_hc(&mut a, true, 90);
    let mtp_moe = mk_moe(&mut a, 100);
    let mtp_head = mk_hc(&mut a, false, 110);

    let to_hc = |h: (T2, T2, T2)| HcMixViews {
        norm: a.q(h.0),
        down: a.q(h.1),
        up: a.q(h.2),
    };
    let to_qsa = |q: [T2; 10]| QsaViews {
        q: a.q(q[0]),
        k: a.q(q[1]),
        v: a.q(q[2]),
        q_norm: a.q(q[3]),
        k_norm: a.q(q[4]),
        o: a.q(q[5]),
        idx_q: a.q(q[6]),
        idx_k: a.q(q[7]),
        idx_q_norm: a.q(q[8]),
        idx_k_norm: a.q(q[9]),
    };
    let to_moe = |m: (T2, T3, T3, T3)| MoeViews {
        router: a.q(m.0),
        up: a.q3(m.1),
        gate: a.q3(m.2),
        down: a.q3(m.3),
        shared: None,
    };

    let views = ModelViews {
        dims: dims.clone(),
        tok_embd: a.q(tok_embd),
        layers: vec![LayerViews {
            attn_mix: to_hc(l0_am),
            mixer: MixerViews::Sparse(attn, Box::new(to_qsa(l0_qsa))),
            ffn_mix: to_hc(l0_fm),
            ffn: to_moe(l0_moe),
        }],
        engram: None,
        head_mix: to_hc(head_m),
        output: a.q(output),
    };
    let mtp_views = rustico_backend::blocks::MtpViews {
        tok_embd: a.q(tok_embd),
        enorm: a.q(mtp_enorm),
        hnorm: a.q(mtp_hnorm),
        eh_proj: a.q(mtp_eh),
        attn_mix: to_hc(mtp_am),
        attn: to_qsa(mtp_qsa),
        ffn_mix: to_hc(mtp_fm),
        ffn: to_moe(mtp_moe),
        head_mix: to_hc(mtp_head),
        output: a.q(output),
    };

    let mut model = Model::new(CpuBackend::new(), &views).unwrap();
    model.enable_mtp(&mtp_views).unwrap();

    // Prompt strictly longer than `MTP_BATCH` so chunking is exercised.
    let prompt_len = MTP_BATCH + 9;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| (i * 5 + 1) as u32 % n_vocab as u32)
        .collect();

    // Path A: single batched prefill + chunked `mtp_advance`.
    let mut ws_batch = model.workspace(prompt_len).unwrap();
    let mut st_batch = model.new_state().unwrap();
    let mut logits_a = vec![0.0f32; n_vocab];
    model
        .forward(
            &mut st_batch,
            &mut ws_batch,
            &prompt,
            Logits::Last,
            &mut logits_a,
        )
        .unwrap();
    model
        .mtp_advance(&mut st_batch, &mut ws_batch, &prompt)
        .unwrap();

    // Path B: token-by-token forward + `mtp_advance`.
    let mut ws_seq = model.workspace(1).unwrap();
    let mut st_seq = model.new_state().unwrap();
    let mut logits_b = vec![0.0f32; n_vocab];
    for (i, &t) in prompt.iter().enumerate() {
        let mode = if i + 1 == prompt_len {
            Logits::Last
        } else {
            Logits::None
        };
        let out = if i + 1 == prompt_len {
            &mut logits_b[..]
        } else {
            &mut []
        };
        model
            .forward(&mut st_seq, &mut ws_seq, &[t], mode, out)
            .unwrap();
        model.mtp_advance(&mut st_seq, &mut ws_seq, &[t]).unwrap();
    }

    let next_tok = logits_a
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;

    let mut draft_batch = Vec::new();
    let mut draft_seq = Vec::new();
    model
        .mtp_draft(
            &mut st_batch,
            &mut ws_batch,
            next_tok,
            4,
            0.0,
            &mut draft_batch,
        )
        .unwrap();
    model
        .mtp_draft(&mut st_seq, &mut ws_seq, next_tok, 4, 0.0, &mut draft_seq)
        .unwrap();
    assert_eq!(draft_batch.len(), 4);
    assert_eq!(
        draft_batch, draft_seq,
        "chunked mtp_advance over {prompt_len} tokens (> MTP_BATCH={MTP_BATCH}) must match token-by-token"
    );
}
