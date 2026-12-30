//! Safe wrappers of the block kernels of `cpp/blocks.cpp`. Every call enqueues on the in-order
//! queue and returns at once; `SyclDevice::wait` (or a read) waits. Buffers are checked against
//! the sizes the kernel will touch before the call: a wrong size is an error, not a device fault.

use std::ffi::{c_int, c_void};

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

/// Up to this many tokens [`SyclDevice::attend_splits`] gives every token the full split (the
/// speculative verification batches stay below it).
pub const ATTEND_SPLIT_TOKENS: usize = 32;

unsafe extern "C" {
    fn rsycl_hc_combine_norm_q8(
        c: *mut RawCtx,
        n: c_int,
        ne: c_int,
        count: c_int,
        eps: f32,
        res: *mut f32,
        out: *const f32,
        inject: *const f32,
        w: *const f32,
        xn: *mut f32,
    ) -> c_int;
    fn rsycl_hc_combine_norm(
        c: *mut RawCtx,
        n: c_int,
        ne: c_int,
        count: c_int,
        eps: f32,
        res: *mut f32,
        out: *const f32,
        inject: *const f32,
        w: *const f32,
        xn: *mut f32,
    ) -> c_int;
    fn rsycl_hc_low_q8(
        c: *mut RawCtx,
        n: c_int,
        count: c_int,
        low_rank: c_int,
        x: *const f32,
        lo2: *mut f32,
        inj: *mut f32,
    ) -> c_int;
    fn rsycl_mmvq_on(c: *mut RawCtx) -> c_int;
    fn rsycl_gemm(
        c: *mut RawCtx,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_gemm_ids(
        c: *mut RawCtx,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        perm: *const u32,
        offs: *const u32,
        rows: c_int,
        cols: c_int,
        max_count: c_int,
        xdiv: c_int,
        n_expert: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_repack_i8(
        c: *mut RawCtx,
        ty: c_int,
        w_src: *const c_void,
        w_dst: *mut i8,
        scale_dst: *mut f32,
        rows: c_int,
        cols: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_dpas_i8(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
        stream_l2: c_int,
    ) -> c_int;
    fn rsycl_hc_down_dpas(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        xn: *const f32,
        lo2: *mut f32,
        inj_out: *mut f32,
        rows: c_int,
        cols: c_int,
        low_rank: c_int,
        count: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_repack_bf16(
        c: *mut RawCtx,
        ty: c_int,
        w_src: *const c_void,
        w_dst: *mut c_void,
        rows: c_int,
        cols: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_dpas_bf16(
        c: *mut RawCtx,
        w_vnni: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_hc_up_mix_dpas(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        lo2: *const f32,
        xn: *const f32,
        y: *mut f32,
        ne: c_int,
        count: c_int,
        low_rank: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_repack_moe_q4_0(
        c: *mut RawCtx,
        src_q4_0: *const c_void,
        dst_blobs: *mut c_void,
        n_expert: c_int,
        rows: c_int,
        cols: c_int,
        dst_total_rows: c_int,
        dst_row_off: c_int,
        g32: c_int,
        expert_stride: usize,
        codes_off: usize,
        scales_off: usize,
    ) -> c_int;
    fn rsycl_moe_route_pack(
        c: *mut RawCtx,
        logits: *const f32,
        x: *const f32,
        shared_gate_w: *const f32,
        wts: *mut f32,
        gl: *mut f32,
        route_buf: *mut c_void,
        n_expert: c_int,
        n_used: c_int,
        n_embd: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_moe_dpas_gu(
        c: *mut RawCtx,
        x: *const f32,
        blobs: *const c_void,
        sgu_w: *const i8,
        sgu_sc: *const f32,
        route_buf: *const c_void,
        h_out: *mut f32,
        sh_h_out: *mut f32,
        n: c_int,
        n_used: c_int,
        h: c_int,
        i: c_int,
        si: c_int,
        has_shared: c_int,
        g32: c_int,
        expert_stride: usize,
        gu_codes_off: usize,
        gu_scales_off: usize,
    ) -> c_int;
    fn rsycl_moe_dpas_dn(
        c: *mut RawCtx,
        h_in: *const f32,
        sh_h_in: *const f32,
        blobs: *const c_void,
        sdn_w: *const i8,
        sdn_sc: *const f32,
        route_buf: *const c_void,
        out: *mut f32,
        sh_out: *mut f32,
        n: c_int,
        n_used: c_int,
        h: c_int,
        i: c_int,
        si: c_int,
        has_shared: c_int,
        g32: c_int,
        expert_stride: usize,
        dn_codes_off: usize,
        dn_scales_off: usize,
    ) -> c_int;
    fn rsycl_repack_lm_head_w4(
        c: *mut RawCtx,
        ty: c_int,
        w_src: *const c_void,
        codes_dst: *mut c_void,
        scales_dst: *mut c_void,
        rows: c_int,
        cols: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_lm_head_w4_tilemax(
        c: *mut RawCtx,
        codes: *const c_void,
        scales: *const c_void,
        x: *const f32,
        tile_max: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_lm_head_top_tiles(
        c: *mut RawCtx,
        tile_max: *const f32,
        top_tiles: *mut u32,
        tiles: c_int,
        top_t: c_int,
        rows: c_int,
    ) -> c_int;
    fn rsycl_lm_head_rescore_argmax(
        c: *mut RawCtx,
        ty: c_int,
        w_raw: *const c_void,
        x: *const f32,
        top_tiles: *const u32,
        part_vals: *mut f32,
        part_ids: *mut u32,
        out_pairs: *mut u32,
        rows: c_int,
        cols: c_int,
        top_t: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_lm_head_rescore_cands(
        c: *mut RawCtx,
        ty: c_int,
        w_raw: *const c_void,
        x: *const f32,
        top_tiles: *const u32,
        out_pairs: *mut u32,
        rows: c_int,
        cols: c_int,
        top_t: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_lm_head_w4_draft_argmax(
        c: *mut RawCtx,
        codes: *const c_void,
        scales: *const c_void,
        x: *const f32,
        part_vals: *mut f32,
        part_ids: *mut u32,
        out_pairs: *mut u32,
        rows: c_int,
        cols: c_int,
        draft_tiles: c_int,
        special_tile0: c_int,
        special_tiles: c_int,
    ) -> c_int;
    fn rsycl_lm_head_w4_draft_topk(
        c: *mut RawCtx,
        codes: *const c_void,
        scales: *const c_void,
        x: *const f32,
        tile_max: *mut f32,
        top_tiles: *mut u32,
        out_pairs: *mut u32,
        rows: c_int,
        cols: c_int,
        draft_tiles: c_int,
        special_tile0: c_int,
        special_tiles: c_int,
        top_t: c_int,
    ) -> c_int;
    fn rsycl_moe_sort(
        c: *mut RawCtx,
        ids: *const u32,
        perm: *mut u32,
        offs: *mut u32,
        act: *mut u32,
        slots: c_int,
        n_expert: c_int,
    ) -> c_int;
    fn rsycl_copy(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_zero(c: *mut RawCtx, dst: *mut c_void, n: usize) -> c_int;
    fn rsycl_rms_norm(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: c_int,
        ncols: c_int,
        w_rows: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_swiglu(c: *mut RawCtx, g: *const f32, u: *const f32, o: *mut f32, n: c_int) -> c_int;
    fn rsycl_situ_split(
        c: *mut RawCtx,
        gu: *const f32,
        o: *mut f32,
        slots: c_int,
        ff: c_int,
        beta: f32,
        lb: f32,
    ) -> c_int;
    fn rsycl_rope(
        c: *mut RawCtx,
        x: *mut f32,
        pos: *const i32,
        tokens: c_int,
        heads: c_int,
        head_dim: c_int,
        n_dims: c_int,
        theta_scale: f32,
        s0: c_int,
        s1: c_int,
        s2: c_int,
        s3: c_int,
        interleaved: c_int,
    ) -> c_int;
    fn rsycl_hc(
        c: *mut RawCtx,
        mode: c_int,
        n: c_int,
        ne: c_int,
        count: c_int,
        low_rank: c_int,
        down_rows: c_int,
        x: *const f32,
        y: *const f32,
        o: *mut f32,
        o2: *mut f32,
    ) -> c_int;
    fn rsycl_dn_conv(
        c: *mut RawCtx,
        qkvz: *const f32,
        w: *const f32,
        st: *mut f32,
        o: *mut f32,
        n: c_int,
        ch: c_int,
        stride: c_int,
        k: c_int,
        snap: *mut f32,
    ) -> c_int;
    fn rsycl_dn_l2(
        c: *mut RawCtx,
        x: *mut f32,
        heads: c_int,
        hd: c_int,
        ch: c_int,
        eps: f32,
        n: c_int,
    ) -> c_int;
    fn rsycl_dn_delta(
        c: *mut RawCtx,
        conv: *const f32,
        ba: *const f32,
        dt_bias: *const f32,
        a: *const f32,
        ssm: *mut f32,
        o: *mut f32,
        n: c_int,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        ch: c_int,
        qk: c_int,
        prev_conv: *const f32,
        prev_ba: *const f32,
        prev_n: c_int,
        write_ssm: c_int,
    ) -> c_int;
    fn rsycl_dn_conv_l2(
        c: *mut RawCtx,
        qkvz: *const f32,
        w: *const f32,
        st: *mut f32,
        o: *mut f32,
        log_conv: *mut f32,
        n: c_int,
        ch: c_int,
        stride: c_int,
        k: c_int,
        qk_heads: c_int,
        hd: c_int,
        eps: f32,
        snap: *mut f32,
    ) -> c_int;
    fn rsycl_dn_delta_norm_gate(
        c: *mut RawCtx,
        conv: *const f32,
        ba: *const f32,
        qkvz: *const f32,
        dt_bias: *const f32,
        a: *const f32,
        norm_w: *const f32,
        ssm: *mut f32,
        normed: *mut f32,
        log_ba: *mut f32,
        n: c_int,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        ch: c_int,
        qk: c_int,
        stride: c_int,
        eps: f32,
        prev_conv: *const f32,
        prev_ba: *const f32,
        prev_n: c_int,
        write_ssm: c_int,
    ) -> c_int;
    fn rsycl_dn_gate(
        c: *mut RawCtx,
        y: *mut f32,
        z: *const f32,
        n: c_int,
        vd: c_int,
        stride: c_int,
        off: c_int,
    ) -> c_int;
    fn rsycl_qsa_split(
        c: *mut RawCtx,
        qg: *const f32,
        w: *const f32,
        q: *mut f32,
        gate: *mut f32,
        n_head: c_int,
        hd: c_int,
        eps: f32,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_prep(
        c: *mut RawCtx,
        qg: *const f32,
        q_norm: *const f32,
        kvi: *const f32,
        k_norm: *const f32,
        pos: *const i32,
        q: *mut f32,
        gate: *mut f32,
        k_dst: *mut f32,
        v_dst: *mut f32,
        raw_dst: *mut f32,
        n_head: c_int,
        n_kv: c_int,
        hd: c_int,
        ihd: c_int,
        kvi_stride: c_int,
        pos0: c_int,
        n_dims: c_int,
        theta_scale: f32,
        s0: c_int,
        s1: c_int,
        s2: c_int,
        s3: c_int,
        interleaved: c_int,
        eps: f32,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_pool(
        c: *mut RawCtx,
        raw: *const f32,
        w: *const f32,
        o: *mut f32,
        first: c_int,
        kpool: c_int,
        ihd: c_int,
        eps: f32,
        blocks: c_int,
    ) -> c_int;
    fn rsycl_qsa_scores(
        c: *mut RawCtx,
        q: *const f32,
        pooled: *const f32,
        scores: *mut f32,
        pos0: c_int,
        idx_heads: c_int,
        ihd: c_int,
        kpool: c_int,
        nbmax: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_scores_prefill(
        c: *mut RawCtx,
        q: *const f32,
        pooled: *const f32,
        scores: *mut f32,
        pos0: c_int,
        idx_heads: c_int,
        ihd: c_int,
        kpool: c_int,
        nbmax: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_select(
        c: *mut RawCtx,
        scores: *mut f32,
        cells: *mut u32,
        count: *mut u32,
        pos0: c_int,
        kpool: c_int,
        top_k: c_int,
        nbmax: c_int,
        stride: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_attend(
        c: *mut RawCtx,
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        cells: *const u32,
        count: *const u32,
        gate: *const f32,
        o: *mut f32,
        part: *mut f32,
        n_head: c_int,
        n_kv: c_int,
        hd: c_int,
        stride: c_int,
        nsplit: c_int,
        n: c_int,
        dense_pos0: c_int,
    ) -> c_int;
    fn rsycl_moe_route(
        c: *mut RawCtx,
        logits: *const f32,
        ids: *mut u32,
        wts: *mut f32,
        n_expert: c_int,
        n_used: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_topk_parts(
        c: *mut RawCtx,
        x: *const f32,
        vals: *mut f32,
        ids: *mut u32,
        cols: c_int,
        rows: c_int,
        chunk: c_int,
        k: c_int,
    ) -> c_int;
    fn rsycl_argmax_rows(
        c: *mut RawCtx,
        x: *const f32,
        part_vals: *mut f32,
        part_ids: *mut u32,
        out_pairs: *mut u32,
        cols: c_int,
        rows: c_int,
        chunk: c_int,
    ) -> c_int;
    fn rsycl_matvec_ids(
        c: *mut RawCtx,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        ids: *const u32,
        rows: c_int,
        cols: c_int,
        slots: c_int,
        xdiv: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_mmvq_sorted(
        c: *mut RawCtx,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        perm: *const u32,
        offs: *const u32,
        act: *const u32,
        rows: c_int,
        cols: c_int,
        slots: c_int,
        xdiv: c_int,
        n_expert: c_int,
        max_count: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_moe_combine(
        c: *mut RawCtx,
        o: *const f32,
        wts: *const f32,
        sh: *const f32,
        gl: *const f32,
        y: *mut f32,
        n_embd: c_int,
        n_used: c_int,
        has_shared: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_eg_gate(
        c: *mut RawCtx,
        key: *const f32,
        res: *const f32,
        wk: *const f32,
        wq: *const f32,
        gate: *mut f32,
        ne: c_int,
        count: c_int,
        eps: f32,
        n: c_int,
    ) -> c_int;
    fn rsycl_eg_mul(
        c: *mut RawCtx,
        value: *const f32,
        gate: *const f32,
        o: *mut f32,
        n: c_int,
        ne: c_int,
        count: c_int,
    ) -> c_int;
    fn rsycl_eg_conv(
        c: *mut RawCtx,
        x: *const f32,
        gated: *const f32,
        w: *const f32,
        hist: *mut f32,
        res: *mut f32,
        n: c_int,
        width: c_int,
        k: c_int,
        h: c_int,
        dil: c_int,
        snap: *mut f32,
    ) -> c_int;
    fn rsycl_dpas_i8_prefill(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_hc_down_dpas_prefill(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        xn: *const f32,
        lo2: *mut f32,
        inj_out: *mut f32,
        rows: c_int,
        cols: c_int,
        low_rank: c_int,
        count: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_hc_up_mix_dpas_prefill(
        c: *mut RawCtx,
        w_vnni: *const i8,
        scale: *const f32,
        lo2: *const f32,
        xn: *const f32,
        y: *mut f32,
        ne: c_int,
        count: c_int,
        low_rank: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_swiglu_split(
        c: *mut RawCtx,
        gu: *const f32,
        h_out: *mut f32,
        tokens: c_int,
        inter: c_int,
    ) -> c_int;
    fn rsycl_moe_route_prefill(
        c: *mut RawCtx,
        logits: *const f32,
        x: *const f32,
        shared_gate_w: *const f32,
        wts: *mut f32,
        gl: *mut f32,
        exp_counts: *mut u32,
        exp_offsets: *mut u32,
        slot_exp: *mut u32,
        slot_local: *mut u32,
        sorted_tok: *mut u32,
        sorted_slot: *mut u32,
        work_buf: *mut u32,
        n_expert: c_int,
        n_used: c_int,
        hidden: c_int,
        tokens: c_int,
    ) -> c_int;
    fn rsycl_moe_dpas_gu_prefill(
        c: *mut RawCtx,
        x: *const f32,
        blobs: *const c_void,
        work_buf: *const u32,
        sorted_tok: *const u32,
        sorted_slot: *const u32,
        h_bf16_out: *mut c_void,
        max_works: c_int,
        tokens: c_int,
        h: c_int,
        inter: c_int,
        g32: c_int,
        expert_stride: usize,
        gu_codes_off: usize,
        gu_scales_off: usize,
    ) -> c_int;
    fn rsycl_moe_dpas_dn_prefill(
        c: *mut RawCtx,
        h_bf16_in: *const c_void,
        blobs: *const c_void,
        work_buf: *const u32,
        sorted_slot: *const u32,
        out_buf: *mut f32,
        max_works: c_int,
        h: c_int,
        inter: c_int,
        g32: c_int,
        expert_stride: usize,
        dn_codes_off: usize,
        dn_scales_off: usize,
    ) -> c_int;
    fn rsycl_qsa_attend_dense_prefill(
        c: *mut RawCtx,
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        o: *mut f32,
        n_head: c_int,
        n_kv: c_int,
        hd: c_int,
        n: c_int,
        dense_pos0: c_int,
    ) -> c_int;
    fn rsycl_qsa_union(
        c: *mut RawCtx,
        cells: *const u32,
        count: *const u32,
        un: *mut u32,
        pos0: c_int,
        kpool: c_int,
        stride: c_int,
        un_stride: c_int,
        n: c_int,
    ) -> c_int;
    fn rsycl_qsa_attend_sparse_prefill(
        c: *mut RawCtx,
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        un: *const u32,
        gate: *const f32,
        o: *mut f32,
        n_head: c_int,
        n_kv: c_int,
        hd: c_int,
        un_stride: c_int,
        kpool: c_int,
        n: c_int,
        pos0: c_int,
    ) -> c_int;
    fn rsycl_dn_delta_norm_gate_prefill(
        c: *mut RawCtx,
        conv: *const f32,
        ba: *const f32,
        qkvz: *const f32,
        dt_bias: *const f32,
        a: *const f32,
        norm_w: *const f32,
        ssm: *mut f32,
        normed: *mut f32,
        n: c_int,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        ch: c_int,
        qk: c_int,
        stride: c_int,
        eps: f32,
    ) -> c_int;
}

pub(crate) fn ci(v: usize) -> c_int {
    c_int::try_from(v).expect("kernel dimension fits in an int")
}

/// `b` holds at least `floats` f32.
pub(crate) fn need(b: &DeviceBuf, floats: usize, what: &str) -> Result<()> {
    if b.bytes < 4 * floats {
        return Err(SyclError::Shape(format!(
            "{what}: buffer of {} bytes, {} needed",
            b.bytes,
            4 * floats
        )));
    }
    Ok(())
}

pub(crate) fn f(b: &DeviceBuf) -> *const f32 {
    b.ptr as *const f32
}
pub(crate) fn fm(b: &DeviceBuf) -> *mut f32 {
    b.ptr as *mut f32
}
fn um(b: &DeviceBuf) -> *mut u32 {
    b.ptr as *mut u32
}

impl SyclDevice {
    pub(crate) fn c(&self) -> *mut RawCtx {
        self.ctx.0
    }

    /// Device to device copy of `bytes` from `src + src_off` to `dst + dst_off`.
    pub fn copy(
        &self,
        src: &DeviceBuf,
        src_off: usize,
        dst: &DeviceBuf,
        dst_off: usize,
        bytes: usize,
    ) -> Result<()> {
        if src_off + bytes > src.bytes || dst_off + bytes > dst.bytes {
            return Err(SyclError::Shape("copy out of range".into()));
        }
        // SAFETY: ranges checked; both buffers belong to this context.
        chk("copy", unsafe {
            rsycl_copy(
                self.c(),
                dst.ptr.cast::<u8>().add(dst_off).cast(),
                src.ptr.cast::<u8>().add(src_off).cast(),
                bytes,
            )
        })
    }

    pub fn zero(&self, dst: &DeviceBuf) -> Result<()> {
        // SAFETY: clears the whole allocation.
        chk("zero", unsafe { rsycl_zero(self.c(), dst.ptr, dst.bytes) })
    }

    /// `y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w[r % w_rows]` over `rows` rows of `ncols`
    /// (`w` is `None`: no scale). `x` and `y` may be the same buffer.
    pub fn rms_norm(
        &self,
        x: &DeviceBuf,
        w: Option<(&DeviceBuf, usize)>,
        y: &DeviceBuf,
        rows: usize,
        ncols: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, rows * ncols, "rms_norm x")?;
        need(y, rows * ncols, "rms_norm y")?;
        let (wp, wr) = match w {
            Some((b, w_rows)) => {
                need(b, w_rows * ncols, "rms_norm w")?;
                (f(b), w_rows)
            }
            None => (f(x), 0),
        };
        // SAFETY: sizes checked above.
        chk("rms_norm", unsafe {
            rsycl_rms_norm(self.c(), f(x), wp, fm(y), ci(rows), ci(ncols), ci(wr), eps)
        })
    }

    pub fn swiglu(&self, g: &DeviceBuf, u: &DeviceBuf, o: &DeviceBuf, n: usize) -> Result<()> {
        need(g, n, "swiglu g")?;
        need(u, n, "swiglu u")?;
        need(o, n, "swiglu o")?;
        // SAFETY: sizes checked above.
        chk("swiglu", unsafe {
            rsycl_swiglu(self.c(), f(g), f(u), fm(o), ci(n))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn situ_split(
        &self,
        gu: &DeviceBuf,
        o: &DeviceBuf,
        slots: usize,
        ff: usize,
        beta: f32,
        lb: f32,
    ) -> Result<()> {
        need(gu, slots * 2 * ff, "situ_split gu")?;
        need(o, slots * ff, "situ_split o")?;
        // SAFETY: sizes checked above.
        chk("situ_split", unsafe {
            rsycl_situ_split(self.c(), f(gu), fm(o), ci(slots), ci(ff), beta, lb)
        })
    }

    /// NeoX / multimodal RoPE in place (`rope` is `(n_dims, theta_scale, sections, interleaved)`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &DeviceBuf,
        pos: &DeviceBuf,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        n_dims: usize,
        theta_scale: f32,
        sections: [i32; 4],
        interleaved: bool,
    ) -> Result<()> {
        need(x, tokens * heads * head_dim, "rope x")?;
        need(pos, 4 * tokens, "rope pos")?;
        // SAFETY: sizes checked above.
        chk("rope", unsafe {
            rsycl_rope(
                self.c(),
                fm(x),
                pos.ptr as *const i32,
                ci(tokens),
                ci(heads),
                ci(head_dim),
                ci(n_dims),
                theta_scale,
                sections[0],
                sections[1],
                sections[2],
                sections[3],
                c_int::from(interleaved),
            )
        })
    }

    /// One elementwise step of the hyper-connections (`mode`: see `hc.comp`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc(
        &self,
        mode: i32,
        n: usize,
        ne: usize,
        count: usize,
        low_rank: usize,
        down_rows: usize,
        x: &DeviceBuf,
        y: &DeviceBuf,
        o: &DeviceBuf,
        o2: &DeviceBuf,
    ) -> Result<()> {
        // SAFETY: the kernel indexes by the counts above; callers size the buffers as the Vulkan
        // backend does (checked in the backend's `hc_op`).
        chk("hc", unsafe {
            rsycl_hc(
                self.c(),
                mode,
                ci(n),
                ci(ne),
                ci(count),
                ci(low_rank),
                ci(down_rows),
                f(x),
                f(y),
                fm(o),
                fm(o2),
            )
        })
    }

    /// Whether the integer-dot matvec is on (the fused hyper-connection kernels below only pay off then).
    pub fn mmvq_on(&self) -> bool {
        // SAFETY: `ctx` is live; reads a flag.
        unsafe { rsycl_mmvq_on(self.c()) != 0 }
    }

    /// Fused hyper-connection combine + mixer norm: `res[t][s] += out[t] * 2σ(inject[t][s])`, then
    /// `xn = rms_norm(res) * w[s]` over the `n · count` rows of `ne`, and the q8_1 copy of `xn` registered
    /// as the kept input of the matvec that follows (the caller releases it with `release_q8`). The same
    /// bits as `hc` mode 4 followed by `rms_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_q8(
        &self,
        n: usize,
        ne: usize,
        count: usize,
        eps: f32,
        res: &DeviceBuf,
        out: &DeviceBuf,
        inject: &DeviceBuf,
        w: &DeviceBuf,
        xn: &DeviceBuf,
    ) -> Result<()> {
        need(res, n * count * ne, "hc_combine_norm res")?;
        need(out, n * ne, "hc_combine_norm out")?;
        need(inject, n * count, "hc_combine_norm inject")?;
        need(w, count * ne, "hc_combine_norm w")?;
        need(xn, n * count * ne, "hc_combine_norm xn")?;
        // SAFETY: sizes checked above; `res` and `xn` are distinct buffers.
        chk("hc_combine_norm_q8", unsafe {
            rsycl_hc_combine_norm_q8(
                self.c(),
                ci(n),
                ci(ne),
                ci(count),
                eps,
                fm(res),
                f(out),
                f(inject),
                f(w),
                fm(xn),
            )
        })
    }

    /// Fused low-rank step of a layer mixer (`hc` mode 2 and the copy of its scatter logits): `lo2` gets
    /// `silu(x / count)` of the `low_rank` first down outputs, `inj` the `count` last ones (`/ count`),
    /// and the q8_1 copy of `lo2` is registered as the kept input of the up matvec.
    pub fn hc_low_q8(
        &self,
        n: usize,
        count: usize,
        low_rank: usize,
        x: &DeviceBuf,
        lo2: &DeviceBuf,
        inj: &DeviceBuf,
    ) -> Result<()> {
        need(x, n * (low_rank + count), "hc_low x")?;
        need(lo2, n * low_rank, "hc_low lo2")?;
        need(inj, n * count, "hc_low inj")?;
        // SAFETY: sizes checked above.
        chk("hc_low_q8", unsafe {
            rsycl_hc_low_q8(
                self.c(),
                ci(n),
                ci(count),
                ci(low_rank),
                f(x),
                fm(lo2),
                fm(inj),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_conv(
        &self,
        qkvz: &DeviceBuf,
        w: &DeviceBuf,
        st: &DeviceBuf,
        o: &DeviceBuf,
        n: usize,
        ch: usize,
        stride: usize,
        k: usize,
        snap: Option<&DeviceBuf>,
    ) -> Result<()> {
        if k == 0 || k > 8 {
            return Err(SyclError::Shape(format!("DeltaNet conv kernel {k}")));
        }
        need(qkvz, n * stride, "dn_conv qkvz")?;
        need(w, ch * k, "dn_conv w")?;
        need(st, ch * (k - 1), "dn_conv state")?;
        need(o, n * ch, "dn_conv o")?;
        if let Some(sn) = snap {
            need(sn, n * ch * (k - 1), "dn_conv snapshots")?;
        }
        // SAFETY: sizes checked above.
        chk("dn_conv", unsafe {
            rsycl_dn_conv(
                self.c(),
                f(qkvz),
                f(w),
                fm(st),
                fm(o),
                ci(n),
                ci(ch),
                ci(stride),
                ci(k),
                snap.map_or(std::ptr::null_mut(), fm),
            )
        })
    }

    pub fn dn_l2(
        &self,
        x: &DeviceBuf,
        heads: usize,
        hd: usize,
        ch: usize,
        eps: f32,
        n: usize,
    ) -> Result<()> {
        need(x, n * ch, "dn_l2 x")?;
        // SAFETY: sizes checked above.
        chk("dn_l2", unsafe {
            rsycl_dn_l2(self.c(), fm(x), ci(heads), ci(hd), ci(ch), eps, ci(n))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dn_delta(
        &self,
        conv: Option<&DeviceBuf>,
        ba: Option<&DeviceBuf>,
        dt_bias: &DeviceBuf,
        a: &DeviceBuf,
        ssm: &DeviceBuf,
        o: Option<&DeviceBuf>,
        n: usize,
        n_v: usize,
        n_k: usize,
        hd: usize,
        ch: usize,
        qk: usize,
        prev: Option<(&DeviceBuf, &DeviceBuf, usize)>,
        write_ssm: bool,
    ) -> Result<()> {
        if hd % 32 != 0 || hd > 256 {
            return Err(SyclError::Shape(format!("DeltaNet head_dim {hd}")));
        }
        need(ssm, n_v * hd * hd, "dn_delta ssm")?;
        if n > 0 {
            let (cv, bb, oo) = (
                conv.ok_or_else(|| SyclError::Shape("dn_delta missing conv".into()))?,
                ba.ok_or_else(|| SyclError::Shape("dn_delta missing ba".into()))?,
                o.ok_or_else(|| SyclError::Shape("dn_delta missing o".into()))?,
            );
            need(cv, n * ch, "dn_delta conv")?;
            need(bb, n * 2 * n_v, "dn_delta ba")?;
            need(oo, n * n_v * hd, "dn_delta o")?;
        }
        let (pconv, pba, pn) = match prev {
            Some((pc, pb, k)) if k > 0 => {
                need(pc, k * ch, "dn_delta prev_conv")?;
                need(pb, k * 2 * n_v, "dn_delta prev_ba")?;
                (f(pc), f(pb), k)
            }
            _ => (std::ptr::null(), std::ptr::null(), 0),
        };
        if n == 0 && pn == 0 {
            return Ok(());
        }
        // SAFETY: sizes checked above; `dt_bias` and `a` hold `n_v` values (set by the backend).
        chk("dn_delta", unsafe {
            rsycl_dn_delta(
                self.c(),
                conv.map_or(std::ptr::null(), f),
                ba.map_or(std::ptr::null(), f),
                f(dt_bias),
                f(a),
                fm(ssm),
                o.map_or(std::ptr::null_mut(), fm),
                ci(n),
                ci(n_v),
                ci(n_k),
                ci(hd),
                ci(ch),
                ci(qk),
                pconv,
                pba,
                ci(pn),
                c_int::from(write_ssm),
            )
        })
    }

    pub fn dn_gate(
        &self,
        y: &DeviceBuf,
        z: &DeviceBuf,
        n: usize,
        vd: usize,
        stride: usize,
        off: usize,
    ) -> Result<()> {
        need(y, n * vd, "dn_gate y")?;
        need(z, n * stride, "dn_gate z")?;
        // SAFETY: sizes checked above.
        chk("dn_gate", unsafe {
            rsycl_dn_gate(self.c(), fm(y), f(z), ci(n), ci(vd), ci(stride), ci(off))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_split(
        &self,
        qg: &DeviceBuf,
        w: &DeviceBuf,
        q: &DeviceBuf,
        gate: &DeviceBuf,
        n_head: usize,
        hd: usize,
        eps: f32,
        n: usize,
    ) -> Result<()> {
        need(qg, n * n_head * 2 * hd, "qsa_split qg")?;
        need(w, hd, "qsa_split w")?;
        need(q, n * n_head * hd, "qsa_split q")?;
        need(gate, n * n_head * hd, "qsa_split gate")?;
        // SAFETY: sizes checked above.
        chk("qsa_split", unsafe {
            rsycl_qsa_split(
                self.c(),
                f(qg),
                f(w),
                fm(q),
                fm(gate),
                ci(n_head),
                ci(hd),
                eps,
                ci(n),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_pool(
        &self,
        raw: &DeviceBuf,
        w: &DeviceBuf,
        o: &DeviceBuf,
        first: usize,
        kpool: usize,
        ihd: usize,
        eps: f32,
        blocks: usize,
    ) -> Result<()> {
        if ihd > 256 {
            return Err(SyclError::Shape(format!("indexer head dim {ihd}")));
        }
        need(raw, (first + blocks) * kpool * ihd, "qsa_pool raw")?;
        need(w, ihd, "qsa_pool w")?;
        need(o, blocks * ihd, "qsa_pool o")?;
        // SAFETY: sizes checked above.
        chk("qsa_pool", unsafe {
            rsycl_qsa_pool(
                self.c(),
                f(raw),
                f(w),
                fm(o),
                ci(first),
                ci(kpool),
                ci(ihd),
                eps,
                ci(blocks),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_scores(
        &self,
        q: &DeviceBuf,
        pooled: &DeviceBuf,
        scores: &DeviceBuf,
        pos0: usize,
        idx_heads: usize,
        ihd: usize,
        kpool: usize,
        nbmax: usize,
        n: usize,
    ) -> Result<()> {
        need(q, n * idx_heads * ihd, "qsa_scores q")?;
        need(pooled, nbmax * ihd, "qsa_scores pooled")?;
        need(scores, n * nbmax, "qsa_scores scores")?;
        // SAFETY: sizes checked above.
        chk("qsa_scores", unsafe {
            rsycl_qsa_scores(
                self.c(),
                f(q),
                f(pooled),
                fm(scores),
                ci(pos0),
                ci(idx_heads),
                ci(ihd),
                ci(kpool),
                ci(nbmax),
                ci(n),
            )
        })
    }

    /// [`Self::qsa_scores`] for prefill (4 indexer heads of 128): the same f32 scores, many tokens per
    /// read of the pooled keys.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_scores_prefill(
        &self,
        q: &DeviceBuf,
        pooled: &DeviceBuf,
        scores: &DeviceBuf,
        pos0: usize,
        idx_heads: usize,
        ihd: usize,
        kpool: usize,
        nbmax: usize,
        n: usize,
    ) -> Result<()> {
        need(q, n * idx_heads * ihd, "qsa_scores_pf q")?;
        need(pooled, nbmax * ihd, "qsa_scores_pf pooled")?;
        need(scores, n * nbmax, "qsa_scores_pf scores")?;
        // SAFETY: sizes checked above.
        chk("qsa_scores_pf", unsafe {
            rsycl_qsa_scores_prefill(
                self.c(),
                f(q),
                f(pooled),
                fm(scores),
                ci(pos0),
                ci(idx_heads),
                ci(ihd),
                ci(kpool),
                ci(nbmax),
                ci(n),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select(
        &self,
        scores: &DeviceBuf,
        cells: &DeviceBuf,
        count: &DeviceBuf,
        pos0: usize,
        kpool: usize,
        top_k: usize,
        nbmax: usize,
        stride: usize,
        n: usize,
    ) -> Result<()> {
        if kpool > 256 {
            return Err(SyclError::Shape(format!("kpool {kpool}")));
        }
        need(scores, n * nbmax, "qsa_select scores")?;
        need(cells, n * stride, "qsa_select cells")?;
        need(count, n, "qsa_select count")?;
        // SAFETY: sizes checked above.
        chk("qsa_select", unsafe {
            rsycl_qsa_select(
                self.c(),
                fm(scores),
                um(cells),
                um(count),
                ci(pos0),
                ci(kpool),
                ci(top_k),
                ci(nbmax),
                ci(stride),
                ci(n),
            )
        })
    }

    /// Parts per token of [`Self::qsa_attend`] for `n` tokens and `stride` cells at most: one per
    /// 32 cells up to `ATTEND_SPLIT_TOKENS` tokens (decode and speculative verification split
    /// alike, so a token gives the same bits), then fewer as the tokens alone fill the device.
    pub fn attend_splits(stride: usize, n: usize) -> usize {
        let full = stride.div_ceil(32).clamp(1, 1024);
        if n <= ATTEND_SPLIT_TOKENS {
            full
        } else {
            (256 / n).clamp(1, full)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attend(
        &self,
        q: &DeviceBuf,
        kc: &DeviceBuf,
        vc: &DeviceBuf,
        cells: &DeviceBuf,
        count: &DeviceBuf,
        gate: &DeviceBuf,
        o: &DeviceBuf,
        part: &DeviceBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        stride: usize,
        nsplit: usize,
        n: usize,
    ) -> Result<()> {
        if hd > 256
            || hd % 32 != 0
            || n_kv == 0
            || n_head / n_kv > 8
            || !(1..=1024).contains(&nsplit)
        {
            return Err(SyclError::Shape(format!(
                "attention dims hd {hd}, heads {n_head}/{n_kv}, {nsplit} parts"
            )));
        }
        need(part, n * n_head * nsplit * (hd + 2), "qsa_attend part")?;
        need(q, n * n_head * hd, "qsa_attend q")?;
        need(gate, n * n_head * hd, "qsa_attend gate")?;
        need(o, n * n_head * hd, "qsa_attend o")?;
        need(cells, n * stride, "qsa_attend cells")?;
        need(count, n, "qsa_attend count")?;
        // SAFETY: sizes checked above; the cache rows named by `cells` exist (the backend grew
        // the cache to hold every position).
        chk("qsa_attend", unsafe {
            rsycl_qsa_attend(
                self.c(),
                f(q),
                f(kc),
                f(vc),
                um(cells),
                um(count),
                f(gate),
                fm(o),
                fm(part),
                ci(n_head),
                ci(n_kv),
                ci(hd),
                ci(stride),
                ci(nsplit),
                ci(n),
                -1,
            )
        })
    }

    /// S2.2 dense attention (`pos0 + n <= top_k`): skips `cells`/`count` and attends `0..pos0 + t`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attend_dense(
        &self,
        q: &DeviceBuf,
        kc: &DeviceBuf,
        vc: &DeviceBuf,
        gate: &DeviceBuf,
        o: &DeviceBuf,
        part: &DeviceBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        stride: usize,
        nsplit: usize,
        n: usize,
        pos0: usize,
    ) -> Result<()> {
        if hd > 256
            || hd % 32 != 0
            || n_kv == 0
            || n_head / n_kv > 8
            || !(1..=1024).contains(&nsplit)
        {
            return Err(SyclError::Shape(format!(
                "attention dims hd {hd}, heads {n_head}/{n_kv}, {nsplit} parts"
            )));
        }
        need(part, n * n_head * nsplit * (hd + 2), "qsa_attend part")?;
        need(q, n * n_head * hd, "qsa_attend q")?;
        need(gate, n * n_head * hd, "qsa_attend gate")?;
        need(o, n * n_head * hd, "qsa_attend o")?;
        let kvd = n_kv * hd;
        need(kc, (pos0 + n) * kvd, "qsa_attend kc")?;
        need(vc, (pos0 + n) * kvd, "qsa_attend vc")?;
        // SAFETY: sizes checked above; dense mode attends `0..pos0 + t`.
        chk("qsa_attend_dense", unsafe {
            rsycl_qsa_attend(
                self.c(),
                f(q),
                f(kc),
                f(vc),
                std::ptr::null(),
                std::ptr::null(),
                f(gate),
                fm(o),
                fm(part),
                ci(n_head),
                ci(n_kv),
                ci(hd),
                ci(stride),
                ci(nsplit),
                ci(n),
                ci(pos0),
            )
        })
    }

    /// S2.2 fused QSA prep (`qsa_split + rope(q) + rms_norm+rope(k)->st.k + copy(v)->st.v + copy(iraw)->st.raw`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep(
        &self,
        qg: &DeviceBuf,
        q_norm: &DeviceBuf,
        kvi: &DeviceBuf,
        k_norm: &DeviceBuf,
        pos: &DeviceBuf,
        q: &DeviceBuf,
        gate: &DeviceBuf,
        k_dst: &DeviceBuf,
        v_dst: &DeviceBuf,
        raw_dst: &DeviceBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        ihd: usize,
        pos0: usize,
        n_dims: usize,
        theta_scale: f32,
        sections: [i32; 4],
        interleaved: bool,
        eps: f32,
        n: usize,
    ) -> Result<()> {
        let kvd = n_kv * hd;
        let kvi_stride = 2 * kvd + ihd;
        need(qg, n * n_head * 2 * hd, "qsa_prep qg")?;
        need(q_norm, hd, "qsa_prep q_norm")?;
        need(kvi, n * kvi_stride, "qsa_prep kvi")?;
        need(k_norm, hd, "qsa_prep k_norm")?;
        need(pos, 4 * n, "qsa_prep pos")?;
        need(q, n * n_head * hd, "qsa_prep q")?;
        need(gate, n * n_head * hd, "qsa_prep gate")?;
        need(k_dst, (pos0 + n) * kvd, "qsa_prep k_dst")?;
        need(v_dst, (pos0 + n) * kvd, "qsa_prep v_dst")?;
        need(raw_dst, (pos0 + n) * ihd, "qsa_prep raw_dst")?;
        // SAFETY: sizes checked above.
        chk("qsa_prep", unsafe {
            rsycl_qsa_prep(
                self.c(),
                f(qg),
                f(q_norm),
                f(kvi),
                f(k_norm),
                pos.ptr as *const i32,
                fm(q),
                fm(gate),
                fm(k_dst),
                fm(v_dst),
                fm(raw_dst),
                ci(n_head),
                ci(n_kv),
                ci(hd),
                ci(ihd),
                ci(kvi_stride),
                ci(pos0),
                ci(n_dims),
                theta_scale,
                sections[0],
                sections[1],
                sections[2],
                sections[3],
                c_int::from(interleaved),
                eps,
                ci(n),
            )
        })
    }

    pub fn moe_route(
        &self,
        logits: &DeviceBuf,
        ids: &DeviceBuf,
        wts: &DeviceBuf,
        n_expert: usize,
        n_used: usize,
        n: usize,
    ) -> Result<()> {
        if n_expert > 1024 || n_used > 256 {
            return Err(SyclError::Shape(format!("router {n_expert} / {n_used}")));
        }
        need(logits, n * n_expert, "moe_route logits")?;
        need(ids, n * n_used, "moe_route ids")?;
        need(wts, n * n_used, "moe_route wts")?;
        // SAFETY: sizes checked above.
        chk("moe_route", unsafe {
            rsycl_moe_route(
                self.c(),
                f(logits),
                um(ids),
                fm(wts),
                ci(n_expert),
                ci(n_used),
                ci(n),
            )
        })
    }

    /// Per row of `x` (`rows × cols`) and chunk `p` of `chunk` columns (`cols.div_ceil(chunk)`
    /// chunks): the `k ≤ 32` best of the chunk into `vals` / `ids` at `(row × chunks + p) × k`,
    /// best first, ties to the lower column; unused slots get id `u32::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_parts(
        &self,
        x: &DeviceBuf,
        vals: &DeviceBuf,
        ids: &DeviceBuf,
        cols: usize,
        rows: usize,
        chunk: usize,
        k: usize,
    ) -> Result<()> {
        if k == 0 || k > 32 || chunk == 0 {
            return Err(SyclError::Shape(format!(
                "top-k {k} over chunks of {chunk}"
            )));
        }
        let parts = cols.div_ceil(chunk);
        need(x, rows * cols, "topk x")?;
        need(vals, rows * parts * k, "topk vals")?;
        need(ids, rows * parts * k, "topk ids")?;
        // SAFETY: sizes checked above.
        chk("topk_parts", unsafe {
            rsycl_topk_parts(
                self.c(),
                f(x),
                fm(vals),
                um(ids),
                ci(cols),
                ci(rows),
                ci(chunk),
                ci(k),
            )
        })
    }

    /// Per row of `x` (`rows × cols`): argmax (ties to lower column) reduced completely on device.
    /// `out_pairs` receives `rows` packed `(u32 id, u32 f32_bits)` pairs (8 bytes/row) so the host
    /// fetches all rows in a single tiny D2H transfer.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows(
        &self,
        x: &DeviceBuf,
        part_vals: &DeviceBuf,
        part_ids: &DeviceBuf,
        out_pairs: &DeviceBuf,
        cols: usize,
        rows: usize,
        chunk: usize,
    ) -> Result<()> {
        if cols == 0 || rows == 0 || chunk == 0 {
            return Err(SyclError::Shape(format!(
                "argmax {rows}×{cols} over chunks of {chunk}"
            )));
        }
        let parts = cols.div_ceil(chunk);
        need(x, rows * cols, "argmax x")?;
        need(part_vals, rows * parts, "argmax part_vals")?;
        need(part_ids, rows * parts, "argmax part_ids")?;
        need(out_pairs, rows * 2, "argmax out_pairs")?;
        // SAFETY: sizes checked above.
        chk("argmax_rows", unsafe {
            rsycl_argmax_rows(
                self.c(),
                f(x),
                fm(part_vals),
                um(part_ids),
                um(out_pairs),
                ci(cols),
                ci(rows),
                ci(chunk),
            )
        })
    }

    /// `y[s] = W[ids[s]] x[s / xdiv]` for `slots` slots (`w`: stacked `rows × cols` matrices).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ids(
        &self,
        ty: crate::QuantType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        ids: &DeviceBuf,
        rows: usize,
        cols: usize,
        slots: usize,
        xdiv: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (bytes, vals) = ty.block();
        if cols % vals != 0 || xdiv == 0 {
            return Err(SyclError::Shape(format!("matvec_ids cols {cols}")));
        }
        if ty.needs_tables() && tables.is_none() {
            return Err(SyclError::Shape(format!("{ty:?} needs the IQ tables")));
        }
        need(x, slots.div_ceil(xdiv) * cols, "matvec_ids x")?;
        need(y, slots * rows, "matvec_ids y")?;
        need(ids, slots, "matvec_ids ids")?;
        if w.bytes < rows * cols / vals * bytes {
            return Err(SyclError::Shape("matvec_ids weights".into()));
        }
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // every slot reads its expert's matrix (one token: 8 distinct experts)
        let name = crate::prof::shaped(ty.kernel_names().1, rows, cols);
        crate::prof::weights(name, slots * rows * cols / vals * bytes);
        // SAFETY: sizes checked above; the expert ids come from the router (< n_expert), whose
        // matrices are all in `w`.
        chk(name, unsafe {
            rsycl_matvec_ids(
                self.c(),
                ty as c_int,
                w.ptr,
                f(x),
                fm(y),
                um(ids),
                ci(rows),
                ci(cols),
                ci(slots),
                ci(xdiv),
                tab,
            )
        })
    }

    /// [`SyclDevice::matvec_ids`] on slots grouped by [`SyclDevice::moe_sort`] (`perm`, `offs`, `act`):
    /// each expert's matrix is read once for up to 8 of its slots, with the same bits per slot.
    /// `max_count` bounds the slots of one expert. `Ok(false)` when `ty` has no integer-dot form
    /// (call `matvec_ids`).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_sorted(
        &self,
        ty: crate::QuantType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        perm: &DeviceBuf,
        offs: &DeviceBuf,
        act: &DeviceBuf,
        rows: usize,
        cols: usize,
        slots: usize,
        xdiv: usize,
        n_expert: usize,
        max_count: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<bool> {
        let (bytes, vals) = ty.block();
        if cols % vals != 0 || xdiv == 0 || max_count == 0 {
            return Err(SyclError::Shape(format!("matvec_sorted cols {cols}")));
        }
        if ty.needs_tables() && tables.is_none() {
            return Err(SyclError::Shape(format!("{ty:?} needs the IQ tables")));
        }
        need(x, slots.div_ceil(xdiv) * cols, "matvec_sorted x")?;
        need(y, slots * rows, "matvec_sorted y")?;
        need(perm, slots, "matvec_sorted perm")?;
        need(offs, n_expert + 1, "matvec_sorted offs")?;
        need(act, slots.min(n_expert), "matvec_sorted act")?;
        if w.bytes < n_expert * rows * cols / vals * bytes {
            return Err(SyclError::Shape("matvec_sorted weights".into()));
        }
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // the experts read are not known on the host: no weight bytes are charged
        let name = crate::prof::shaped(
            crate::prof::tagged(ty.kernel_names().1, "sorted"),
            rows,
            cols,
        );
        // SAFETY: sizes checked above; perm and offs come from moe_sort over `slots` ids below
        // n_expert, whose matrices are all in `w`.
        let rc = unsafe {
            rsycl_mmvq_sorted(
                self.c(),
                ty as c_int,
                w.ptr,
                f(x),
                fm(y),
                um(perm),
                um(offs),
                um(act),
                ci(rows),
                ci(cols),
                ci(slots),
                ci(xdiv),
                ci(n_expert),
                ci(max_count),
                tab,
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        chk(name, rc).map(|()| true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        o: &DeviceBuf,
        wts: &DeviceBuf,
        sh: &DeviceBuf,
        gl: &DeviceBuf,
        y: &DeviceBuf,
        n_embd: usize,
        n_used: usize,
        has_shared: bool,
        n: usize,
    ) -> Result<()> {
        need(o, n * n_used * n_embd, "moe_combine o")?;
        need(wts, n * n_used, "moe_combine wts")?;
        need(y, n * n_embd, "moe_combine y")?;
        if has_shared {
            need(sh, n * n_embd, "moe_combine shared")?;
            need(gl, n, "moe_combine gate")?;
        }
        // SAFETY: sizes checked above.
        chk("moe_combine", unsafe {
            rsycl_moe_combine(
                self.c(),
                f(o),
                f(wts),
                f(sh),
                f(gl),
                fm(y),
                ci(n_embd),
                ci(n_used),
                c_int::from(has_shared),
                ci(n),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eg_gate(
        &self,
        key: &DeviceBuf,
        res: &DeviceBuf,
        wk: &DeviceBuf,
        wq: &DeviceBuf,
        gate: &DeviceBuf,
        ne: usize,
        count: usize,
        eps: f32,
        n: usize,
    ) -> Result<()> {
        need(key, n * count * ne, "eg_gate key")?;
        need(res, n * count * ne, "eg_gate res")?;
        need(wk, count * ne, "eg_gate wk")?;
        need(wq, count * ne, "eg_gate wq")?;
        need(gate, n * count, "eg_gate gate")?;
        // SAFETY: sizes checked above.
        chk("eg_gate", unsafe {
            rsycl_eg_gate(
                self.c(),
                f(key),
                f(res),
                f(wk),
                f(wq),
                fm(gate),
                ci(ne),
                ci(count),
                eps,
                ci(n),
            )
        })
    }

    pub fn eg_mul(
        &self,
        value: &DeviceBuf,
        gate: &DeviceBuf,
        o: &DeviceBuf,
        n: usize,
        ne: usize,
        count: usize,
    ) -> Result<()> {
        need(value, n * ne, "eg_mul value")?;
        need(gate, n * count, "eg_mul gate")?;
        need(o, n * ne * count, "eg_mul o")?;
        // SAFETY: sizes checked above.
        chk("eg_mul", unsafe {
            rsycl_eg_mul(self.c(), f(value), f(gate), fm(o), ci(n), ci(ne), ci(count))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eg_conv(
        &self,
        x: &DeviceBuf,
        gated: &DeviceBuf,
        w: &DeviceBuf,
        hist: &DeviceBuf,
        res: &DeviceBuf,
        n: usize,
        width: usize,
        k: usize,
        h: usize,
        dil: usize,
        snap: Option<&DeviceBuf>,
    ) -> Result<()> {
        if h > 32 || k > 8 {
            return Err(SyclError::Shape(format!("Engram conv {k} / {h}")));
        }
        need(x, n * width, "eg_conv x")?;
        need(gated, n * width, "eg_conv gated")?;
        need(w, width * k, "eg_conv w")?;
        need(hist, width * h, "eg_conv hist")?;
        need(res, n * width, "eg_conv res")?;
        if let Some(sn) = snap {
            need(sn, n * width * h, "eg_conv snapshots")?;
        }
        // SAFETY: sizes checked above.
        chk("eg_conv", unsafe {
            rsycl_eg_conv(
                self.c(),
                f(x),
                f(gated),
                f(w),
                fm(hist),
                fm(res),
                ci(n),
                ci(width),
                ci(k),
                ci(h),
                ci(dil),
                snap.map_or(std::ptr::null_mut(), fm),
            )
        })
    }
}

impl SyclDevice {
    /// Tiled product for the prefill: same result as [`SyclDevice::matvec`] for many tokens. `cols`
    /// must be a multiple of 32 (and of the type's block); check [`gemm_ok`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        ty: crate::QuantType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (bytes, vals) = ty.block();
        if !gemm_ok(ty, cols) || (ty.needs_tables() && tables.is_none()) {
            return Err(SyclError::Shape(format!("gemm {ty:?} cols {cols}")));
        }
        if w.bytes < rows * cols / vals * bytes {
            return Err(SyclError::Shape("gemm weights".into()));
        }
        need(x, tokens * cols, "gemm x")?;
        need(y, tokens * rows, "gemm y")?;
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk(ty.kernel_names().2, unsafe {
            rsycl_gemm(
                self.c(),
                ty as c_int,
                w.ptr,
                f(x),
                fm(y),
                ci(rows),
                ci(cols),
                ci(tokens),
                tab,
            )
        })
    }

    /// Sorts `slots` expert ids (each `< n_expert`) into `perm` (slots grouped by expert) and
    /// `offs` (`n_expert + 1` offsets); `act` (`min(slots, n_expert)` entries), when given, gets the
    /// experts that have slots, in order, then `u32::MAX` (for [`SyclDevice::matvec_sorted`]).
    pub fn moe_sort(
        &self,
        ids: &DeviceBuf,
        perm: &DeviceBuf,
        offs: &DeviceBuf,
        act: Option<&DeviceBuf>,
        slots: usize,
        n_expert: usize,
    ) -> Result<()> {
        if n_expert == 0 || n_expert > 1024 {
            return Err(SyclError::Shape(format!("moe_sort {n_expert} experts")));
        }
        need(ids, slots, "moe_sort ids")?;
        need(perm, slots, "moe_sort perm")?;
        need(offs, n_expert + 1, "moe_sort offs")?;
        if let Some(a) = act {
            need(a, slots.min(n_expert), "moe_sort act")?;
        }
        // SAFETY: sizes checked above.
        chk("moe_sort", unsafe {
            rsycl_moe_sort(
                self.c(),
                um(ids),
                um(perm),
                um(offs),
                act.map_or(std::ptr::null_mut(), um),
                ci(slots),
                ci(n_expert),
            )
        })
    }

    /// Expert-indexed tiled product on slots grouped by [`SyclDevice::moe_sort`]: slot `s` reads
    /// row `s / xdiv` of `x` and writes row `s` of `y`. `batch` bounds the slots of one expert.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ids(
        &self,
        ty: crate::QuantType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        perm: &DeviceBuf,
        offs: &DeviceBuf,
        rows: usize,
        cols: usize,
        batch: usize,
        slots: usize,
        xdiv: usize,
        n_expert: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (bytes, vals) = ty.block();
        if !gemm_ok(ty, cols) || xdiv == 0 || (ty.needs_tables() && tables.is_none()) {
            return Err(SyclError::Shape(format!("gemm_ids {ty:?} cols {cols}")));
        }
        if w.bytes < n_expert * rows * cols / vals * bytes {
            return Err(SyclError::Shape("gemm_ids weights".into()));
        }
        need(x, slots.div_ceil(xdiv) * cols, "gemm_ids x")?;
        need(y, slots * rows, "gemm_ids y")?;
        need(perm, slots, "gemm_ids perm")?;
        need(offs, n_expert + 1, "gemm_ids offs")?;
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above; `perm`/`offs` come from `moe_sort` on ids < n_expert.
        chk(ty.kernel_names().3, unsafe {
            rsycl_gemm_ids(
                self.c(),
                ty as c_int,
                w.ptr,
                f(x),
                fm(y),
                perm.ptr as *const u32,
                offs.ptr as *const u32,
                ci(rows),
                ci(cols),
                ci(batch),
                ci(xdiv),
                ci(n_expert),
                tab,
            )
        })
    }

    /// Repacks a GGUF matrix (`rows × cols`) on the device into per-row symmetric int8 VNNI
    /// `[128 k × 16 n]` tiles (`n_pad = rows.div_ceil(16) * 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn repack_i8(
        &self,
        ty: crate::QuantType,
        w_src: &DeviceBuf,
        w_dst: &DeviceBuf,
        scale_dst: &DeviceBuf,
        rows: usize,
        cols: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (bytes, vals) = ty.block();
        if rows == 0 || cols == 0 || cols % 16 != 0 || cols % vals != 0 {
            return Err(SyclError::Shape(format!("repack_i8 {ty:?} {rows}×{cols}")));
        }
        if ty.needs_tables() && tables.is_none() {
            return Err(SyclError::Shape(format!("{ty:?} needs IQ tables")));
        }
        let n_pad = rows.div_ceil(16) * 16;
        if w_src.bytes < rows * cols / vals * bytes
            || w_dst.bytes < n_pad * cols
            || scale_dst.bytes < 4 * n_pad
        {
            return Err(SyclError::Shape("repack_i8 buffer too small".into()));
        }
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk("repack_i8", unsafe {
            rsycl_repack_i8(
                self.c(),
                ty as c_int,
                w_src.ptr,
                w_dst.ptr as *mut i8,
                fm(scale_dst),
                ci(rows),
                ci(cols),
                tab,
            )
        })
    }

    /// ESIMD `xmx::dpas<8, M>` bf16 matmul on repacked int8 VNNI weights (`tokens` rows of f32 `x`
    /// -> `y`). Bit-identical per row across `tokens = 1..=8`.
    #[allow(clippy::too_many_arguments)]
    pub fn dpas_i8(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
        stream_l2: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || tokens == 0 || cols % 16 != 0 {
            return Err(SyclError::Shape(format!("dpas_i8 {rows}×{cols}×{tokens}")));
        }
        let n_pad = rows.div_ceil(16) * 16;
        if w_vnni.bytes < n_pad * cols || scale.bytes < 4 * n_pad {
            return Err(SyclError::Shape("dpas_i8 weight buffer too small".into()));
        }
        need(x, tokens * cols, "dpas_i8 x")?;
        need(y, tokens * rows, "dpas_i8 y")?;
        let name = crate::prof::shaped("dpas_i8", rows, cols);
        crate::prof::weights(name, n_pad * cols + 4 * n_pad);
        // SAFETY: sizes checked above.
        chk(name, unsafe {
            rsycl_dpas_i8(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(x),
                fm(y),
                ci(rows),
                ci(cols),
                ci(tokens),
                c_int::from(stream_l2),
            )
        })
    }

    /// Repacks a GGUF matrix (`rows × cols`, e.g. F32 router) into bf16 VNNI `[128 k × 16 n]` tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_bf16(
        &self,
        ty: crate::QuantType,
        w_src: &DeviceBuf,
        w_dst: &DeviceBuf,
        rows: usize,
        cols: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let n_pad = rows.div_ceil(16) * 16;
        if w_dst.bytes < 2 * n_pad * cols {
            return Err(SyclError::Shape("repack_bf16 dst too small".into()));
        }
        let tp = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk("repack_bf16", unsafe {
            rsycl_repack_bf16(
                self.c(),
                ty as c_int,
                w_src.ptr,
                w_dst.ptr,
                ci(rows),
                ci(cols),
                tp,
            )
        })
    }

    /// ESIMD `xmx::dpas<8, M>` bf16 matmul on VNNI bf16 weights (bit-identical across M = 1..8).
    pub fn dpas_bf16(
        &self,
        w_vnni: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        let n_pad = rows.div_ceil(16) * 16;
        if w_vnni.bytes < 2 * n_pad * cols {
            return Err(SyclError::Shape("dpas_bf16 w_vnni too small".into()));
        }
        need(x, tokens * cols, "dpas_bf16 x")?;
        need(y, tokens * rows, "dpas_bf16 y")?;
        // SAFETY: sizes checked above.
        chk("dpas_bf16", unsafe {
            rsycl_dpas_bf16(
                self.c(),
                w_vnni.ptr,
                f(x),
                fm(y),
                ci(rows),
                ci(cols),
                ci(tokens),
            )
        })
    }

    /// Repacks a stacked Q4_0 expert matrix (`n_expert × rows × cols`) into contiguous per-expert
    /// W4 VNNI blobs (`g32 = false`: W4G128 lossless for AutoRound; `g32 = true`: W4G32 lossless).
    #[allow(clippy::too_many_arguments)]
    pub fn repack_moe_q4_0(
        &self,
        src_q4_0: &DeviceBuf,
        dst_blobs: &DeviceBuf,
        n_expert: usize,
        rows: usize,
        cols: usize,
        dst_total_rows: usize,
        dst_row_off: usize,
        g32: bool,
        expert_stride: usize,
        codes_off: usize,
        scales_off: usize,
    ) -> Result<()> {
        if rows % 16 != 0 || cols % 128 != 0 || dst_total_rows % 16 != 0 || dst_row_off % 16 != 0 {
            return Err(SyclError::Shape(format!(
                "repack_moe_q4_0 {n_expert}×{rows}×{cols}"
            )));
        }
        if src_q4_0.bytes < n_expert * rows * (cols / 32) * 18
            || dst_blobs.bytes < n_expert * expert_stride
        {
            return Err(SyclError::Shape("repack_moe_q4_0 buffer too small".into()));
        }
        // SAFETY: sizes checked above.
        chk("repack_moe_q4_0", unsafe {
            rsycl_repack_moe_q4_0(
                self.c(),
                src_q4_0.ptr,
                dst_blobs.ptr,
                ci(n_expert),
                ci(rows),
                ci(cols),
                ci(dst_total_rows),
                ci(dst_row_off),
                c_int::from(g32),
                expert_stride,
                codes_off,
                scales_off,
            )
        })
    }

    /// Single-WG softmax + top-k + unique active-expert table (+ optional shared `gate_inp` dot).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_pack(
        &self,
        logits: &DeviceBuf,
        x: &DeviceBuf,
        shared_gate_w: Option<&DeviceBuf>,
        wts: &DeviceBuf,
        gl: &DeviceBuf,
        route_buf: &DeviceBuf,
        n_expert: usize,
        n_used: usize,
        n_embd: usize,
        n: usize,
    ) -> Result<()> {
        need(logits, n * n_expert, "moe_route_pack logits")?;
        need(x, n * n_embd, "moe_route_pack x")?;
        need(wts, n * n_used, "moe_route_pack wts")?;
        if let Some(gw) = shared_gate_w {
            need(gw, n_embd, "moe_route_pack shared_gate_w")?;
            need(gl, n, "moe_route_pack gl")?;
        }
        if route_buf.bytes < 4096 {
            return Err(SyclError::Shape("moe_route_pack route_buf < 4096".into()));
        }
        // SAFETY: sizes checked above.
        chk("moe_route_pack", unsafe {
            rsycl_moe_route_pack(
                self.c(),
                f(logits),
                f(x),
                shared_gate_w.map_or(std::ptr::null(), f),
                fm(wts),
                shared_gate_w.map_or(std::ptr::null_mut(), |_| fm(gl)),
                route_buf.ptr,
                ci(n_expert),
                ci(n_used),
                ci(n_embd),
                ci(n),
            )
        })
    }

    /// Fused MoE `gate + up + SwiGLU` ESIMD DPAS (routed W4 + shared RepackI8 in one launch).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dpas_gu(
        &self,
        x: &DeviceBuf,
        blobs: &DeviceBuf,
        shared: Option<(&DeviceBuf, &DeviceBuf, usize)>,
        route_buf: &DeviceBuf,
        h_out: &DeviceBuf,
        sh_h_out: &DeviceBuf,
        n: usize,
        n_used: usize,
        h: usize,
        i: usize,
        g32: bool,
        expert_stride: usize,
        gu_codes_off: usize,
        gu_scales_off: usize,
    ) -> Result<()> {
        let (sgu_w, sgu_sc, si, has_shared) = match shared {
            Some((w, sc, si)) => (w.ptr as *const i8, f(sc), si, 1),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        need(x, n * h, "moe_dpas_gu x")?;
        need(h_out, n * n_used * i, "moe_dpas_gu h_out")?;
        if has_shared != 0 {
            need(sh_h_out, n * si, "moe_dpas_gu sh_h_out")?;
        }
        // SAFETY: sizes checked above; route_buf produced by `moe_route_pack`.
        chk("moe_dpas_gu", unsafe {
            rsycl_moe_dpas_gu(
                self.c(),
                f(x),
                blobs.ptr,
                sgu_w,
                sgu_sc,
                route_buf.ptr,
                fm(h_out),
                if has_shared != 0 {
                    fm(sh_h_out)
                } else {
                    std::ptr::null_mut()
                },
                ci(n),
                ci(n_used),
                ci(h),
                ci(i),
                ci(si),
                has_shared,
                c_int::from(g32),
                expert_stride,
                gu_codes_off,
                gu_scales_off,
            )
        })
    }

    /// Fused MoE `down` ESIMD DPAS (routed W4 + shared RepackI8 in one launch).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dpas_dn(
        &self,
        h_in: &DeviceBuf,
        sh_h_in: &DeviceBuf,
        blobs: &DeviceBuf,
        shared: Option<(&DeviceBuf, &DeviceBuf, usize)>,
        route_buf: &DeviceBuf,
        out: &DeviceBuf,
        sh_out: &DeviceBuf,
        n: usize,
        n_used: usize,
        h: usize,
        i: usize,
        g32: bool,
        expert_stride: usize,
        dn_codes_off: usize,
        dn_scales_off: usize,
    ) -> Result<()> {
        let (sdn_w, sdn_sc, si, has_shared) = match shared {
            Some((w, sc, si)) => (w.ptr as *const i8, f(sc), si, 1),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        need(h_in, n * n_used * i, "moe_dpas_dn h_in")?;
        need(out, n * n_used * h, "moe_dpas_dn out")?;
        if has_shared != 0 {
            need(sh_h_in, n * si, "moe_dpas_dn sh_h_in")?;
            need(sh_out, n * h, "moe_dpas_dn sh_out")?;
        }
        // SAFETY: sizes checked above; route_buf produced by `moe_route_pack`.
        chk("moe_dpas_dn", unsafe {
            rsycl_moe_dpas_dn(
                self.c(),
                f(h_in),
                if has_shared != 0 {
                    f(sh_h_in)
                } else {
                    std::ptr::null()
                },
                blobs.ptr,
                sdn_w,
                sdn_sc,
                route_buf.ptr,
                fm(out),
                if has_shared != 0 {
                    fm(sh_out)
                } else {
                    std::ptr::null_mut()
                },
                ci(n),
                ci(n_used),
                ci(h),
                ci(i),
                ci(si),
                has_shared,
                c_int::from(g32),
                expert_stride,
                dn_codes_off,
                dn_scales_off,
            )
        })
    }

    /// Fused HC combine + per-stream RMSNorm into `xn` (no q8_1 side-effects, S2.3).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm(
        &self,
        n: usize,
        ne: usize,
        count: usize,
        eps: f32,
        res: &DeviceBuf,
        out: &DeviceBuf,
        inject: &DeviceBuf,
        w: &DeviceBuf,
        xn: &DeviceBuf,
    ) -> Result<()> {
        let width = count * ne;
        need(res, n * width, "hc_combine_norm res")?;
        need(out, n * ne, "hc_combine_norm out")?;
        need(inject, n * count, "hc_combine_norm inject")?;
        need(w, width, "hc_combine_norm w")?;
        need(xn, n * width, "hc_combine_norm xn")?;
        // SAFETY: sizes checked above.
        chk("hc_combine_norm", unsafe {
            rsycl_hc_combine_norm(
                self.c(),
                ci(n),
                ci(ne),
                ci(count),
                eps,
                fm(res),
                f(out),
                f(inject),
                f(w),
                fm(xn),
            )
        })
    }

    /// Fused HC `down` projection (`DpasI8`) + `/count` + SiLU -> `lo2` + optional `inject` store.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_dpas(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        xn: &DeviceBuf,
        lo2: &DeviceBuf,
        inj_out: Option<&DeviceBuf>,
        rows: usize,
        cols: usize,
        low_rank: usize,
        count: usize,
        tokens: usize,
    ) -> Result<()> {
        let n_pad = rows.div_ceil(16) * 16;
        if w_vnni.bytes < n_pad * cols {
            return Err(SyclError::Shape("hc_down_dpas w_vnni too small".into()));
        }
        need(scale, n_pad, "hc_down_dpas scale")?;
        need(xn, tokens * cols, "hc_down_dpas xn")?;
        need(lo2, tokens * low_rank, "hc_down_dpas lo2")?;
        if let Some(inj) = inj_out {
            need(inj, tokens * count, "hc_down_dpas inj_out")?;
        }
        // SAFETY: sizes checked above.
        chk("hc_down_dpas", unsafe {
            rsycl_hc_down_dpas(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(xn),
                fm(lo2),
                inj_out.map_or(std::ptr::null_mut(), fm),
                ci(rows),
                ci(cols),
                ci(low_rank),
                ci(count),
                ci(tokens),
            )
        })
    }

    /// Fused HC `up` projection (`DpasI8`) + sigmoid gate + stream mix directly into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix_dpas(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        lo2: &DeviceBuf,
        xn: &DeviceBuf,
        y: &DeviceBuf,
        ne: usize,
        count: usize,
        low_rank: usize,
        tokens: usize,
    ) -> Result<()> {
        let width = count * ne;
        if w_vnni.bytes < width * low_rank {
            return Err(SyclError::Shape("hc_up_mix_dpas w_vnni too small".into()));
        }
        need(scale, width, "hc_up_mix_dpas scale")?;
        need(lo2, tokens * low_rank, "hc_up_mix_dpas lo2")?;
        need(xn, tokens * width, "hc_up_mix_dpas xn")?;
        need(y, tokens * ne, "hc_up_mix_dpas y")?;
        // SAFETY: sizes checked above.
        chk("hc_up_mix_dpas", unsafe {
            rsycl_hc_up_mix_dpas(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(lo2),
                f(xn),
                fm(y),
                ci(ne),
                ci(count),
                ci(low_rank),
                ci(tokens),
            )
        })
    }

    /// Repacks a large vocabulary head matrix into W4G128 VNNI `[128 k × 16 n]` tiles for S2.4 shortlist.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_lm_head_w4(
        &self,
        ty: crate::QuantType,
        w_src: &DeviceBuf,
        codes_dst: &DeviceBuf,
        scales_dst: &DeviceBuf,
        rows: usize,
        cols: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let n_pad = rows.div_ceil(16) * 16;
        let groups = cols / 128;
        let need_codes = groups * (n_pad / 16) * 1024;
        let need_scales = groups * n_pad * 2;
        if codes_dst.bytes < need_codes || scales_dst.bytes < need_scales {
            return Err(SyclError::Shape("repack_lm_head_w4 dst too small".into()));
        }
        let tp = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk("repack_lm_head_w4", unsafe {
            rsycl_repack_lm_head_w4(
                self.c(),
                ty as c_int,
                w_src.ptr,
                codes_dst.ptr,
                scales_dst.ptr,
                ci(rows),
                ci(cols),
                tp,
            )
        })
    }

    /// S2.4 Stage 1: ESIMD W4G128 DPAS computing per-tile maxima (`tokens × ceil(rows/16)` floats).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_w4_tilemax(
        &self,
        codes: &DeviceBuf,
        scales: &DeviceBuf,
        x: &DeviceBuf,
        tile_max: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        let tiles = rows.div_ceil(16);
        need(x, tokens * cols, "lm_head_w4_tilemax x")?;
        need(tile_max, tokens * tiles, "lm_head_w4_tilemax tile_max")?;
        // SAFETY: sizes checked above.
        chk("lm_head_w4_tilemax", unsafe {
            rsycl_lm_head_w4_tilemax(
                self.c(),
                codes.ptr,
                scales.ptr,
                f(x),
                fm(tile_max),
                ci(rows),
                ci(cols),
                ci(tokens),
            )
        })
    }

    /// S2.4 Stage 2: selects top-`top_t` candidate tiles per row from `tile_max`.
    pub fn lm_head_top_tiles(
        &self,
        tile_max: &DeviceBuf,
        top_tiles: &DeviceBuf,
        tiles: usize,
        top_t: usize,
        rows: usize,
    ) -> Result<()> {
        need(tile_max, rows * tiles, "lm_head_top_tiles tile_max")?;
        need(top_tiles, rows * top_t, "lm_head_top_tiles top_tiles")?;
        // SAFETY: sizes checked above.
        chk("lm_head_top_tiles", unsafe {
            rsycl_lm_head_top_tiles(
                self.c(),
                f(tile_max),
                um(top_tiles),
                ci(tiles),
                ci(top_t),
                ci(rows),
            )
        })
    }

    /// S2.4 Stage 3: exact rescore on the `top_t` candidate tiles and GPU argmax into `(id, val_bits)`.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rescore_argmax(
        &self,
        ty: crate::QuantType,
        w_raw: &DeviceBuf,
        x: &DeviceBuf,
        top_tiles: &DeviceBuf,
        part_vals: &DeviceBuf,
        part_ids: &DeviceBuf,
        out_pairs: &DeviceBuf,
        rows: usize,
        cols: usize,
        top_t: usize,
        tokens: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        need(x, tokens * cols, "lm_head_rescore_argmax x")?;
        need(
            top_tiles,
            tokens * top_t,
            "lm_head_rescore_argmax top_tiles",
        )?;
        need(
            part_vals,
            tokens * top_t,
            "lm_head_rescore_argmax part_vals",
        )?;
        need(part_ids, tokens * top_t, "lm_head_rescore_argmax part_ids")?;
        need(out_pairs, 2 * tokens, "lm_head_rescore_argmax out_pairs")?;
        let tp = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk("lm_head_rescore_argmax", unsafe {
            rsycl_lm_head_rescore_argmax(
                self.c(),
                ty as c_int,
                w_raw.ptr,
                f(x),
                top_tiles.ptr as *const u32,
                fm(part_vals),
                um(part_ids),
                um(out_pairs),
                ci(rows),
                ci(cols),
                ci(top_t),
                ci(tokens),
                tp,
            )
        })
    }

    /// Exact original-weight rescore of all `top_t * 16` candidates per token row into packed
    /// `(id, val_bits)` pairs (for two-stage `matmul_top_k` sampling).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rescore_cands(
        &self,
        ty: crate::QuantType,
        w_raw: &DeviceBuf,
        x: &DeviceBuf,
        top_tiles: &DeviceBuf,
        out_pairs: &DeviceBuf,
        rows: usize,
        cols: usize,
        top_t: usize,
        tokens: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        need(x, tokens * cols, "lm_head_rescore_cands x")?;
        need(top_tiles, tokens * top_t, "lm_head_rescore_cands top_tiles")?;
        need(
            out_pairs,
            tokens * top_t * 16 * 2,
            "lm_head_rescore_cands out_pairs",
        )?;
        let tp = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        // SAFETY: sizes checked above.
        chk("lm_head_rescore_cands", unsafe {
            rsycl_lm_head_rescore_cands(
                self.c(),
                ty as c_int,
                w_raw.ptr,
                f(x),
                top_tiles.ptr as *const u32,
                um(out_pairs),
                ci(rows),
                ci(cols),
                ci(top_t),
                ci(tokens),
                tp,
            )
        })
    }

    /// V1 fast 1-stage W4G128 draft argmax over `draft_tiles` + `special_tiles` (M = 1, 0 Q6_K rescore).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_w4_draft_argmax(
        &self,
        codes: &DeviceBuf,
        scales: &DeviceBuf,
        x: &DeviceBuf,
        part_vals: &DeviceBuf,
        part_ids: &DeviceBuf,
        out_pairs: &DeviceBuf,
        rows: usize,
        cols: usize,
        draft_tiles: usize,
        special_tile0: usize,
        special_tiles: usize,
    ) -> Result<()> {
        let total_tiles = draft_tiles + special_tiles;
        need(x, cols, "lm_head_w4_draft_argmax x")?;
        need(part_vals, total_tiles, "lm_head_w4_draft_argmax part_vals")?;
        need(part_ids, total_tiles, "lm_head_w4_draft_argmax part_ids")?;
        need(out_pairs, 2, "lm_head_w4_draft_argmax out_pairs")?;
        // SAFETY: sizes checked above; tile ranges validated on C++ side.
        chk("lm_head_w4_draft_argmax", unsafe {
            rsycl_lm_head_w4_draft_argmax(
                self.c(),
                codes.ptr,
                scales.ptr,
                f(x),
                fm(part_vals),
                um(part_ids),
                um(out_pairs),
                ci(rows),
                ci(cols),
                ci(draft_tiles),
                ci(special_tile0),
                ci(special_tiles),
            )
        })
    }

    /// V1 fast 1-stage W4G128 draft top-k over `draft_tiles` + `special_tiles` (M = 1, 0 Q6_K rescore).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_w4_draft_topk(
        &self,
        codes: &DeviceBuf,
        scales: &DeviceBuf,
        x: &DeviceBuf,
        tile_max: &DeviceBuf,
        top_tiles: &DeviceBuf,
        out_pairs: &DeviceBuf,
        rows: usize,
        cols: usize,
        draft_tiles: usize,
        special_tile0: usize,
        special_tiles: usize,
        top_t: usize,
    ) -> Result<()> {
        let total_tiles = draft_tiles + special_tiles;
        need(x, cols, "lm_head_w4_draft_topk x")?;
        need(tile_max, total_tiles, "lm_head_w4_draft_topk tile_max")?;
        need(top_tiles, top_t, "lm_head_w4_draft_topk top_tiles")?;
        need(out_pairs, top_t * 16 * 2, "lm_head_w4_draft_topk out_pairs")?;
        // SAFETY: sizes checked above; tile ranges validated on C++ side.
        chk("lm_head_w4_draft_topk", unsafe {
            rsycl_lm_head_w4_draft_topk(
                self.c(),
                codes.ptr,
                scales.ptr,
                f(x),
                fm(tile_max),
                um(top_tiles),
                um(out_pairs),
                ci(rows),
                ci(cols),
                ci(draft_tiles),
                ci(special_tile0),
                ci(special_tiles),
                ci(top_t),
            )
        })
    }

    /// S2.1 fused DeltaNet conv1d + SiLU + per-head L2 norm on Q/K (+ optional snap & log_conv write).
    #[allow(clippy::too_many_arguments)]
    pub fn dn_conv_l2(
        &self,
        qkvz: &DeviceBuf,
        w: &DeviceBuf,
        st: &DeviceBuf,
        o: &DeviceBuf,
        log_conv: Option<&DeviceBuf>,
        n: usize,
        ch: usize,
        stride: usize,
        k: usize,
        qk_heads: usize,
        hd: usize,
        eps: f32,
        snap: Option<&DeviceBuf>,
    ) -> Result<()> {
        need(qkvz, n * stride, "dn_conv_l2 qkvz")?;
        need(w, ch * k, "dn_conv_l2 w")?;
        need(st, ch * (k - 1), "dn_conv_l2 st")?;
        need(o, n * ch, "dn_conv_l2 o")?;
        if let Some(lc) = log_conv {
            need(lc, n * ch, "dn_conv_l2 log_conv")?;
        }
        if let Some(s) = snap {
            need(s, n * ch * (k - 1), "dn_conv_l2 snap")?;
        }
        // SAFETY: sizes checked above.
        chk("dn_conv_l2", unsafe {
            rsycl_dn_conv_l2(
                self.c(),
                f(qkvz),
                f(w),
                fm(st),
                fm(o),
                log_conv.map_or(std::ptr::null_mut(), fm),
                ci(n),
                ci(ch),
                ci(stride),
                ci(k),
                ci(qk_heads),
                ci(hd),
                eps,
                snap.map_or(std::ptr::null_mut(), fm),
            )
        })
    }

    /// S2.1 fused DeltaNet lazy recurrence + RMSNorm + sigmoid(z) gate (+ optional log_ba copy).
    #[allow(clippy::too_many_arguments)]
    pub fn dn_delta_norm_gate(
        &self,
        conv: Option<&DeviceBuf>,
        ba: Option<&DeviceBuf>,
        qkvz: Option<&DeviceBuf>,
        dt_bias: &DeviceBuf,
        a: &DeviceBuf,
        norm_w: Option<&DeviceBuf>,
        ssm: &DeviceBuf,
        normed: Option<&DeviceBuf>,
        log_ba: Option<&DeviceBuf>,
        n: usize,
        n_v: usize,
        n_k: usize,
        hd: usize,
        ch: usize,
        qk: usize,
        stride: usize,
        eps: f32,
        prev: Option<(&DeviceBuf, &DeviceBuf, usize)>,
        write_ssm: bool,
    ) -> Result<()> {
        if n > 0 {
            need(conv.expect("conv"), n * ch, "dn_delta_norm_gate conv")?;
            need(ba.expect("ba"), n * 2 * n_v, "dn_delta_norm_gate ba")?;
            need(qkvz.expect("qkvz"), n * stride, "dn_delta_norm_gate qkvz")?;
            need(norm_w.expect("norm_w"), hd, "dn_delta_norm_gate norm_w")?;
            need(
                normed.expect("normed"),
                n * n_v * hd,
                "dn_delta_norm_gate normed",
            )?;
            if let Some(lb) = log_ba {
                need(lb, n * 2 * n_v, "dn_delta_norm_gate log_ba")?;
            }
        }
        need(dt_bias, n_v, "dn_delta_norm_gate dt_bias")?;
        need(a, n_v, "dn_delta_norm_gate a")?;
        need(ssm, n_v * hd * hd, "dn_delta_norm_gate ssm")?;
        let (pc, pba, pn) = match prev {
            Some((c, b, k)) if k > 0 => {
                need(c, k * ch, "dn_delta_norm_gate prev_conv")?;
                need(b, k * 2 * n_v, "dn_delta_norm_gate prev_ba")?;
                (f(c), f(b), k)
            }
            _ => (std::ptr::null(), std::ptr::null(), 0),
        };
        // SAFETY: sizes checked above.
        chk("dn_delta_norm_gate", unsafe {
            rsycl_dn_delta_norm_gate(
                self.c(),
                conv.map_or(std::ptr::null(), f),
                ba.map_or(std::ptr::null(), f),
                qkvz.map_or(std::ptr::null(), f),
                f(dt_bias),
                f(a),
                norm_w.map_or(std::ptr::null(), f),
                fm(ssm),
                normed.map_or(std::ptr::null_mut(), fm),
                log_ba.map_or(std::ptr::null_mut(), fm),
                ci(n),
                ci(n_v),
                ci(n_k),
                ci(hd),
                ci(ch),
                ci(qk),
                ci(stride),
                eps,
                pc,
                pba,
                ci(pn),
                c_int::from(write_ssm),
            )
        })
    }

    /// High-M SLM-tiled ESIMD XMX/DPAS prefill GEMM on `RepackI8` weights (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn dpas_i8_prefill(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || tokens == 0 || cols % 16 != 0 {
            return Err(SyclError::Shape(format!(
                "dpas_i8_prefill {rows}×{cols}×{tokens}"
            )));
        }
        let n_pad = rows.div_ceil(16) * 16;
        if w_vnni.bytes < n_pad * cols || scale.bytes < 4 * n_pad {
            return Err(SyclError::Shape(
                "dpas_i8_prefill weight buffer too small".into(),
            ));
        }
        need(x, tokens * cols, "dpas_i8_prefill x")?;
        need(y, tokens * rows, "dpas_i8_prefill y")?;
        let name = crate::prof::shaped("dpas_i8_pf", rows, cols);
        crate::prof::weights(name, n_pad * cols + 4 * n_pad);
        // SAFETY: sizes checked above.
        chk(name, unsafe {
            rsycl_dpas_i8_prefill(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(x),
                fm(y),
                ci(rows),
                ci(cols),
                ci(tokens),
            )
        })
    }

    /// High-M SLM-tiled fused HC down + SiLU + inject prefill kernel (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_dpas_prefill(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        xn: &DeviceBuf,
        lo2: &DeviceBuf,
        inj_out: Option<&DeviceBuf>,
        rows: usize,
        cols: usize,
        low_rank: usize,
        count: usize,
        tokens: usize,
    ) -> Result<()> {
        let n_pad = rows.div_ceil(16) * 16;
        if w_vnni.bytes < n_pad * cols || scale.bytes < 4 * n_pad || cols % 16 != 0 {
            return Err(SyclError::Shape("hc_down_dpas_prefill weight/shape".into()));
        }
        need(xn, tokens * cols, "hc_down_dpas_prefill xn")?;
        need(lo2, tokens * low_rank, "hc_down_dpas_prefill lo2")?;
        if let Some(inj) = inj_out {
            need(inj, tokens * count, "hc_down_dpas_prefill inj")?;
        }
        // SAFETY: sizes checked above.
        chk("hc_down_dpas_pf", unsafe {
            rsycl_hc_down_dpas_prefill(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(xn),
                fm(lo2),
                inj_out.map_or(std::ptr::null_mut(), fm),
                ci(rows),
                ci(cols),
                ci(low_rank),
                ci(count),
                ci(tokens),
            )
        })
    }

    /// High-M SLM-tiled fused HC up + sigmoid + stream mix prefill kernel (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix_dpas_prefill(
        &self,
        w_vnni: &DeviceBuf,
        scale: &DeviceBuf,
        lo2: &DeviceBuf,
        xn: &DeviceBuf,
        y: &DeviceBuf,
        ne: usize,
        count: usize,
        low_rank: usize,
        tokens: usize,
    ) -> Result<()> {
        let total_rows = count * ne;
        if ne % 16 != 0
            || low_rank % 128 != 0
            || w_vnni.bytes < total_rows * low_rank
            || scale.bytes < 4 * total_rows
        {
            return Err(SyclError::Shape(
                "hc_up_mix_dpas_prefill weight/shape".into(),
            ));
        }
        need(lo2, tokens * low_rank, "hc_up_mix_dpas_prefill lo2")?;
        need(xn, tokens * total_rows, "hc_up_mix_dpas_prefill xn")?;
        need(y, tokens * ne, "hc_up_mix_dpas_prefill y")?;
        // SAFETY: sizes checked above.
        chk("hc_up_mix_dpas_pf", unsafe {
            rsycl_hc_up_mix_dpas_prefill(
                self.c(),
                w_vnni.ptr as *const i8,
                f(scale),
                f(lo2),
                f(xn),
                fm(y),
                ci(ne),
                ci(count),
                ci(low_rank),
                ci(tokens),
            )
        })
    }

    /// Split `[gate; up]` (`tokens × 2*inter`) -> `SiLU(gate) * up` (`tokens × inter`).
    pub fn swiglu_split(
        &self,
        gu: &DeviceBuf,
        h_out: &DeviceBuf,
        tokens: usize,
        inter: usize,
    ) -> Result<()> {
        need(gu, tokens * 2 * inter, "swiglu_split gu")?;
        need(h_out, tokens * inter, "swiglu_split h_out")?;
        // SAFETY: sizes checked above.
        chk("swiglu_split", unsafe {
            rsycl_swiglu_split(self.c(), f(gu), fm(h_out), ci(tokens), ci(inter))
        })
    }

    /// Full-batch MoE routing + expert-grouped 32-row work-list construction for prefill (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_prefill(
        &self,
        logits: &DeviceBuf,
        x: &DeviceBuf,
        shared_gate_w: Option<&DeviceBuf>,
        wts: &DeviceBuf,
        gl: &DeviceBuf,
        exp_counts: &DeviceBuf,
        exp_offsets: &DeviceBuf,
        slot_exp: &DeviceBuf,
        slot_local: &DeviceBuf,
        sorted_tok: &DeviceBuf,
        sorted_slot: &DeviceBuf,
        work_buf: &DeviceBuf,
        n_expert: usize,
        n_used: usize,
        hidden: usize,
        tokens: usize,
    ) -> Result<()> {
        let slots = tokens * n_used;
        let max_works = n_expert + slots.div_ceil(16);
        need(logits, tokens * n_expert, "moe_route_pf logits")?;
        need(x, tokens * hidden, "moe_route_pf x")?;
        if let Some(gw) = shared_gate_w {
            need(gw, hidden, "moe_route_pf shared_gate_w")?;
            need(gl, tokens, "moe_route_pf gl")?;
        }
        need(wts, slots, "moe_route_pf wts")?;
        need(exp_counts, n_expert, "moe_route_pf exp_counts")?;
        need(exp_offsets, n_expert + 1, "moe_route_pf exp_offsets")?;
        need(slot_exp, slots, "moe_route_pf slot_exp")?;
        need(slot_local, slots, "moe_route_pf slot_local")?;
        need(sorted_tok, slots, "moe_route_pf sorted_tok")?;
        need(sorted_slot, slots, "moe_route_pf sorted_slot")?;
        need(work_buf, 1 + 3 * max_works, "moe_route_pf work_buf")?;
        // SAFETY: sizes checked above.
        chk("moe_route_pf", unsafe {
            rsycl_moe_route_prefill(
                self.c(),
                f(logits),
                f(x),
                shared_gate_w.map_or(std::ptr::null(), f),
                fm(wts),
                fm(gl),
                um(exp_counts),
                um(exp_offsets),
                um(slot_exp),
                um(slot_local),
                um(sorted_tok),
                um(sorted_slot),
                um(work_buf),
                ci(n_expert),
                ci(n_used),
                ci(hidden),
                ci(tokens),
            )
        })
    }

    /// Expert-grouped SLM-cooperative ESIMD W4G128/W4G32 fused gate+up+SwiGLU prefill (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dpas_gu_prefill(
        &self,
        x: &DeviceBuf,
        blobs: &DeviceBuf,
        work_buf: &DeviceBuf,
        sorted_tok: &DeviceBuf,
        sorted_slot: &DeviceBuf,
        h_out: &DeviceBuf,
        n_expert: usize,
        tokens: usize,
        n_used: usize,
        hidden: usize,
        inter: usize,
        g32: bool,
        expert_stride: usize,
        gu_codes_off: usize,
        gu_scales_off: usize,
    ) -> Result<()> {
        let slots = tokens * n_used;
        let max_works = n_expert + slots.div_ceil(16);
        need(x, tokens * hidden, "moe_dpas_gu_pf x")?;
        need(work_buf, 1 + 3 * max_works, "moe_dpas_gu_pf work_buf")?;
        need(sorted_tok, slots, "moe_dpas_gu_pf sorted_tok")?;
        need(sorted_slot, slots, "moe_dpas_gu_pf sorted_slot")?;
        if h_out.bytes < 2 * slots * inter {
            return Err(SyclError::Shape("moe_dpas_gu_pf h_out too small".into()));
        }
        if blobs.bytes < n_expert * expert_stride {
            return Err(SyclError::Shape("moe_dpas_gu_pf blobs too small".into()));
        }
        // SAFETY: sizes checked above.
        chk("moe_dpas_gu_pf", unsafe {
            rsycl_moe_dpas_gu_prefill(
                self.c(),
                f(x),
                blobs.ptr,
                work_buf.ptr as *const u32,
                sorted_tok.ptr as *const u32,
                sorted_slot.ptr as *const u32,
                h_out.ptr,
                ci(max_works),
                ci(tokens),
                ci(hidden),
                ci(inter),
                c_int::from(g32),
                expert_stride,
                gu_codes_off,
                gu_scales_off,
            )
        })
    }

    /// Expert-grouped SLM-cooperative ESIMD W4G128/W4G32 down projection prefill (`tokens > 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dpas_dn_prefill(
        &self,
        h_in: &DeviceBuf,
        blobs: &DeviceBuf,
        work_buf: &DeviceBuf,
        sorted_slot: &DeviceBuf,
        out_buf: &DeviceBuf,
        n_expert: usize,
        tokens: usize,
        n_used: usize,
        hidden: usize,
        inter: usize,
        g32: bool,
        expert_stride: usize,
        dn_codes_off: usize,
        dn_scales_off: usize,
    ) -> Result<()> {
        let slots = tokens * n_used;
        let max_works = n_expert + slots.div_ceil(16);
        if h_in.bytes < 2 * slots * inter {
            return Err(SyclError::Shape("moe_dpas_dn_pf h_in too small".into()));
        }
        need(work_buf, 1 + 3 * max_works, "moe_dpas_dn_pf work_buf")?;
        need(sorted_slot, slots, "moe_dpas_dn_pf sorted_slot")?;
        need(out_buf, slots * hidden, "moe_dpas_dn_pf out_buf")?;
        if blobs.bytes < n_expert * expert_stride {
            return Err(SyclError::Shape("moe_dpas_dn_pf blobs too small".into()));
        }
        // SAFETY: sizes checked above.
        chk("moe_dpas_dn_pf", unsafe {
            rsycl_moe_dpas_dn_prefill(
                self.c(),
                h_in.ptr,
                blobs.ptr,
                work_buf.ptr as *const u32,
                sorted_slot.ptr as *const u32,
                fm(out_buf),
                ci(max_works),
                ci(hidden),
                ci(inter),
                c_int::from(g32),
                expert_stride,
                dn_codes_off,
                dn_scales_off,
            )
        })
    }

    /// XMX/DPAS bf16 dense causal Flash-Attention for QSA prefill (`n > 8`, `hd == 256`, `g <= 8`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attend_dense_prefill(
        &self,
        q: &DeviceBuf,
        kc: &DeviceBuf,
        vc: &DeviceBuf,
        gate: &DeviceBuf,
        o: &DeviceBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        n: usize,
        dense_pos0: usize,
    ) -> Result<()> {
        let total_kv = dense_pos0 + n;
        need(q, n * n_head * hd, "qsa_attend_pf q")?;
        need(kc, total_kv * n_kv * hd, "qsa_attend_pf kc")?;
        need(vc, total_kv * n_kv * hd, "qsa_attend_pf vc")?;
        need(gate, n * n_head * hd, "qsa_attend_pf gate")?;
        need(o, n * n_head * hd, "qsa_attend_pf o")?;
        // SAFETY: sizes checked above.
        chk("qsa_attend_pf", unsafe {
            rsycl_qsa_attend_dense_prefill(
                self.c(),
                f(q),
                f(kc),
                f(vc),
                f(gate),
                fm(o),
                ci(n_head),
                ci(n_kv),
                ci(hd),
                ci(n),
                ci(dense_pos0),
            )
        })
    }

    /// Words per group of 8 tokens of [`Self::qsa_attend_sparse_prefill`]'s `un`: a count and at
    /// most every block the 8 selected (their `top_k / kpool` and the incomplete one).
    pub fn union_stride(stride: usize, kpool: usize) -> usize {
        1 + 8 * (stride / kpool + 1)
    }

    /// [`Self::qsa_attend`] for prefill (`hd == 256`, at most 8 heads per KV head, `kpool` a divisor
    /// of 16) on XMX: each 8 consecutive tokens walk the union of their selected blocks, so a K/V
    /// row they share is read once. `cells` and `count` as [`Self::qsa_select`] writes them, `un`:
    /// `n.div_ceil(8) × union_stride` words of scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attend_sparse_prefill(
        &self,
        q: &DeviceBuf,
        kc: &DeviceBuf,
        vc: &DeviceBuf,
        cells: &DeviceBuf,
        count: &DeviceBuf,
        un: &DeviceBuf,
        gate: &DeviceBuf,
        o: &DeviceBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        stride: usize,
        kpool: usize,
        n: usize,
        pos0: usize,
    ) -> Result<()> {
        if kpool == 0 || 16 % kpool != 0 || n_kv == 0 || (pos0 + n) / kpool >= 1 << 24 {
            return Err(SyclError::Shape(format!(
                "sparse prefill attention: pool {kpool}, {n_kv} KV heads, position {pos0}"
            )));
        }
        let us = Self::union_stride(stride, kpool);
        need(cells, n * stride, "qsa_union cells")?;
        need(count, n, "qsa_union count")?;
        need(un, n.div_ceil(8) * us, "qsa_union un")?;
        need(q, n * n_head * hd, "qsa_attend_sp q")?;
        need(kc, (pos0 + n) * n_kv * hd, "qsa_attend_sp kc")?;
        need(vc, (pos0 + n) * n_kv * hd, "qsa_attend_sp vc")?;
        need(gate, n * n_head * hd, "qsa_attend_sp gate")?;
        need(o, n * n_head * hd, "qsa_attend_sp o")?;
        // SAFETY: sizes checked above; the kernel stops at `us` words per group.
        chk("qsa_union", unsafe {
            rsycl_qsa_union(
                self.c(),
                um(cells),
                um(count),
                um(un),
                ci(pos0),
                ci(kpool),
                ci(stride),
                ci(us),
                ci(n),
            )
        })?;
        // SAFETY: sizes checked above; `un` names blocks of selected cells, all below `pos0 + n`.
        chk("qsa_attend_sp", unsafe {
            rsycl_qsa_attend_sparse_prefill(
                self.c(),
                f(q),
                f(kc),
                f(vc),
                um(un),
                f(gate),
                fm(o),
                ci(n_head),
                ci(n_kv),
                ci(hd),
                ci(us),
                ci(kpool),
                ci(n),
                ci(pos0),
            )
        })
    }

    /// Chunked WY ESIMD XMX/DPAS DeltaNet prefill (`C = 32`, `hd == 128`, `n >= 32`, S3.1).
    #[allow(clippy::too_many_arguments)]
    pub fn dn_delta_norm_gate_prefill(
        &self,
        conv: &DeviceBuf,
        ba: &DeviceBuf,
        qkvz: &DeviceBuf,
        dt_bias: &DeviceBuf,
        a: &DeviceBuf,
        norm_w: &DeviceBuf,
        ssm: &DeviceBuf,
        normed: &DeviceBuf,
        n: usize,
        n_v: usize,
        n_k: usize,
        hd: usize,
        ch: usize,
        qk: usize,
        stride: usize,
        eps: f32,
    ) -> Result<()> {
        need(conv, n * ch, "dn_delta_pf conv")?;
        need(ba, n * 2 * n_v, "dn_delta_pf ba")?;
        need(qkvz, n * stride, "dn_delta_pf qkvz")?;
        need(dt_bias, n_v, "dn_delta_pf dt_bias")?;
        need(a, n_v, "dn_delta_pf a")?;
        need(norm_w, hd, "dn_delta_pf norm_w")?;
        need(ssm, n_v * hd * hd, "dn_delta_pf ssm")?;
        need(normed, n * n_v * hd, "dn_delta_pf normed")?;
        // SAFETY: sizes checked above.
        chk("dn_delta_pf", unsafe {
            rsycl_dn_delta_norm_gate_prefill(
                self.c(),
                f(conv),
                f(ba),
                f(qkvz),
                f(dt_bias),
                f(a),
                f(norm_w),
                fm(ssm),
                fm(normed),
                ci(n),
                ci(n_v),
                ci(n_k),
                ci(hd),
                ci(ch),
                ci(qk),
                ci(stride),
                eps,
            )
        })
    }
}

/// Whether the tiled product can handle a matrix of `cols` columns of this type.
pub fn gemm_ok(ty: crate::QuantType, cols: usize) -> bool {
    cols % 32 == 0 && cols % ty.block().1 == 0
}
