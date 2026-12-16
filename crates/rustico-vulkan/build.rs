//! Compiles `shaders/*.comp` (GLSL, Vulkan 1.3) to SPIR-V with shaderc and embeds them
//! (`OUT_DIR/shaders.rs`: `SHADERS: &[(&str, &[u8])]`). `#include "x.glsl"` resolves in `shaders/`.

use std::{env, fs, path::PathBuf};

fn main() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("shaders");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", dir.display());
    let compiler = shaderc::Compiler::new().expect("shaderc");
    let mut names: Vec<_> = fs::read_dir(&dir)
        .expect("shaders/")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "comp"))
        .collect();
    names.sort();
    let mut code = String::from("pub static SHADERS: &[(&str, &[u8])] = &[\n");
    // (file, shader name, with the expert-indexed variant)
    let mut jobs = Vec::new();
    for p in names {
        println!("cargo:rerun-if-changed={}", p.display());
        let name = p.file_stem().unwrap().to_str().unwrap().to_owned();
        if name.starts_with("matvec_") {
            jobs.push((p.clone(), format!("{name}_ids"), true));
        }
        jobs.push((p, name, false));
    }
    let mut gemms = Vec::new();
    for (p, name, _) in &jobs {
        if let Some(ty) = name.strip_prefix("dequant_") {
            gemms.push((p.clone(), format!("gemm_{ty}"), false));
            gemms.push((p.clone(), format!("gemm_{ty}_ids"), false));
        }
    }
    jobs.extend(gemms);
    for (p, name, ids) in jobs {
        let mut src = fs::read_to_string(&p).unwrap();
        if name.starts_with("gemm_") {
            src = gemm_source(
                &src,
                name.ends_with("_ids"),
                name.trim_start_matches("gemm_").trim_end_matches("_ids"),
            );
        }
        let mut o = shaderc::CompileOptions::new().unwrap();
        if ids {
            o.add_macro_definition("IDS", Some("1"));
        }
        o.set_target_env(
            shaderc::TargetEnv::Vulkan,
            shaderc::EnvVersion::Vulkan1_3 as u32,
        );
        o.set_target_spirv(shaderc::SpirvVersion::V1_6);
        o.set_optimization_level(shaderc::OptimizationLevel::Performance);
        let d = dir.clone();
        o.set_include_callback(move |inc, _, _, _| {
            let path = d.join(inc);
            fs::read_to_string(&path)
                .map(|content| shaderc::ResolvedInclude {
                    resolved_name: path.display().to_string(),
                    content,
                })
                .map_err(|e| format!("{inc}: {e}"))
        });
        let spv = compiler
            .compile_into_spirv(
                &src,
                shaderc::ShaderKind::Compute,
                &format!("{name}.comp"),
                "main",
                Some(&o),
            )
            .unwrap_or_else(|e| panic!("shader {name}: {e}"));
        let f = out.join(format!("{name}.spv"));
        fs::write(&f, spv.as_binary_u8()).unwrap();
        code.push_str(&format!(
            "    ({name:?}, include_bytes!({:?})),\n",
            f.display().to_string()
        ));
    }
    code.push_str("];\n");
    fs::write(out.join("shaders.rs"), code).unwrap();
}

/// Builds the tiled GEMM of a type from its dequantization shader: same header and `val`, other
/// buffers (x at 1, y at 2, tables at 3), push constants (rows, cols, n) and main.
fn gemm_source(deq: &str, ids: bool, ty: &str) -> String {
    let body = &deq[..deq.find("void main()").expect("main")];
    let body = body
        .replace(
            "layout(std430, binding = 1) writeonly buffer O { float outv[]; };",
            "layout(std430, binding = 1) readonly buffer X { float xs[]; };",
        )
        .replace(
            "layout(std430, binding = 2) readonly buffer T { uint tab[]; };",
            "layout(std430, binding = 2) writeonly buffer Y { float ys[]; };\nlayout(std430, binding = 3) readonly buffer T { uint tab[]; };",
        )
        .replace(
            "layout(push_constant) uniform P { uint n_pairs; uint first_pair; } p;",
            if ids {
                "layout(std430, binding = 4) readonly buffer PM { uint perm[]; };\nlayout(std430, binding = 5) readonly buffer OF { uint offs[]; };\nlayout(push_constant) uniform P { uint rows; uint cols; uint n; uint xdiv; } p;"
            } else {
                "layout(push_constant) uniform P { uint rows; uint cols; uint n; } p;"
            },
        );
    let val8 = val8_source(ty);
    body + &val8 + if ids { GEMM_IDS_MAIN } else { GEMM_MAIN }
}

const GEMM_MAIN: &str = r#"
// y[t][r] = sum_c W[r][c] * x[t][c]; tile 64 rows x 64 tokens, K step 32, 4x4 per thread.
shared float sw[64][33];
shared float sx[64][33];
void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint r0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u;
    const uint tx = tid & 15u, ty = tid >> 4;
    float acc[4][4];
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = 0.0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        {
            // weights: 8 consecutive values of one row per thread (decoded together)
            const uint wr = tid >> 2, wk = (tid & 3u) * 8u, row = r0 + wr;
            float v[8];
            for (uint i = 0u; i < 8u; i++) v[i] = 0.0;
            if (row < p.rows) decode8(row * p.cols + k0 + wk, v);
            for (uint i = 0u; i < 8u; i++) sw[wr][wk + i] = v[i];
        }
        for (uint i = 0u; i < 8u; i++) {
            const uint e = tid + i * 256u, r = e >> 5, k = e & 31u;
            const uint t = t0 + r;
            sx[r][k] = t < p.n ? xs[t * p.cols + k0 + k] : 0.0;
        }
        barrier();
        for (uint k = 0u; k < 32u; k++) {
            float a[4], b[4];
            for (uint i = 0u; i < 4u; i++) { a[i] = sw[ty * 4u + i][k]; b[i] = sx[tx * 4u + i][k]; }
            for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] += a[i] * b[j];
        }
        barrier();
    }
    for (uint j = 0u; j < 4u; j++) {
        const uint t = t0 + tx * 4u + j;
        if (t >= p.n) continue;
        for (uint i = 0u; i < 4u; i++) {
            const uint row = r0 + ty * 4u + i;
            if (row < p.rows) ys[t * p.rows + row] = acc[i][j];
        }
    }
}
"#;

/// The same tile per expert on slots grouped by `moe_sort`: workgroup (row tile, token tile, expert);
/// slot `s` reads x row `s / xdiv` and writes y row `s`. `p.n` bounds the slots of one expert.
const GEMM_IDS_MAIN: &str = r#"
shared float sw[64][33];
shared float sx[64][33];
void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint r0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u, ex = gl_WorkGroupID.z;
    const uint base = offs[ex], cnt = offs[ex + 1u] - base;
    if (t0 >= cnt) return;
    // lanes of a subgroup differ in the row (`ty`), subgroups in the 4 tokens (`tx`): a subgroup whose
    // tokens are all past the end of the expert's list skips the multiply-adds
    const uint ty = tid & 15u, tx = tid >> 4;
    const bool live = t0 + tx * 4u < cnt;
    float acc[4][4];
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = 0.0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        {
            const uint wr = tid >> 2, wk = (tid & 3u) * 8u, row = r0 + wr;
            float v[8];
            for (uint i = 0u; i < 8u; i++) v[i] = 0.0;
            if (row < p.rows) decode8((ex * p.rows + row) * p.cols + k0 + wk, v);
            for (uint i = 0u; i < 8u; i++) sw[wr][wk + i] = v[i];
        }
        for (uint i = 0u; i < 8u; i++) {
            const uint e = tid + i * 256u, r = e >> 5, k = e & 31u;
            const uint t = t0 + r;
            sx[r][k] = t < cnt ? xs[(perm[base + t] / p.xdiv) * p.cols + k0 + k] : 0.0;
        }
        barrier();
        if (live) {
            for (uint k = 0u; k < 32u; k++) {
                float a[4], b[4];
                for (uint i = 0u; i < 4u; i++) { a[i] = sw[i * 16u + ty][k]; b[i] = sx[tx * 4u + i][k]; }
                for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] += a[i] * b[j];
            }
        }
        barrier();
    }
    if (!live) return;
    for (uint j = 0u; j < 4u; j++) {
        const uint t = t0 + tx * 4u + j;
        if (t >= cnt) continue;
        const uint slot = perm[base + t];
        for (uint i = 0u; i < 4u; i++) {
            const uint row = r0 + i * 16u + ty;
            if (row < p.rows) ys[slot * p.rows + row] = acc[i][j];
        }
    }
}
"#;

/// `void decode8(uint idx, out float v[8])`: values idx .. idx+7 (idx a multiple of 8, element index
/// into the matrix) of the dequantization shader's type. The IQ types decode the group at once
/// (their scales, indices and signs are read once instead of once per value); the others call `val`.
fn val8_source(ty: &str) -> String {
    let fast = match ty {
        "iq2_xxs" => Some((
            "const uint aux1 = u32(o + 2u + 8u * ib + 4u);\n    const float db = f16(o) * (0.5 + float(aux1 >> 28)) * 0.25;\n    const uint sg = ksigns((aux1 >> (7u * l)) & 127u);\n    const uint idx = u8(o + 2u + 8u * ib + l);\n    const uint g0 = tab[T_IQ2XXS + 2u * idx], g1 = tab[T_IQ2XXS + 2u * idx + 1u];",
            "db * float(byteof(g0, j)) * sgn(sg, j)",
            "db * float(byteof(g1, j)) * sgn(sg, j + 4u)",
        )),
        "iq2_xs" => Some((
            "const uint q = u16(o + 2u + 2u * (4u * ib + l));\n    const uint sc = u8(o + 66u + ib);\n    const float db = f16(o) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4)) * 0.25;\n    const uint sg = ksigns(q >> 9);\n    const uint g0 = tab[T_IQ2XS + 2u * (q & 511u)], g1 = tab[T_IQ2XS + 2u * (q & 511u) + 1u];",
            "db * float(byteof(g0, j)) * sgn(sg, j)",
            "db * float(byteof(g1, j)) * sgn(sg, j + 4u)",
        )),
        "iq2_s" => Some((
            "const uint idx = u8(o + 2u + 4u * ib + l) | ((u8(o + 66u + ib) << (8u - 2u * l)) & 0x300u);\n    const uint sc = u8(o + 74u + ib);\n    const float db = f16(o) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4)) * 0.25;\n    const uint sg = u8(o + 34u + 4u * ib + l);\n    const uint g0 = tab[T_IQ2S + 2u * idx], g1 = tab[T_IQ2S + 2u * idx + 1u];",
            "db * float(byteof(g0, j)) * sgn(sg, j)",
            "db * float(byteof(g1, j)) * sgn(sg, j + 4u)",
        )),
        "iq3_xxs" => Some((
            "const uint aux = u32(o + 66u + 4u * ib);\n    const float db = f16(o) * (0.5 + float(aux >> 28)) * 0.5;\n    const uint sg = ksigns((aux >> (7u * l)) & 127u);\n    const uint g0 = tab[T_IQ3XXS + u8(o + 2u + 8u * ib + 2u * l)], g1 = tab[T_IQ3XXS + u8(o + 2u + 8u * ib + 2u * l + 1u)];",
            "db * float(byteof(g0, j)) * sgn(sg, j)",
            "db * float(byteof(g1, j)) * sgn(sg, j + 4u)",
        )),
        "iq3_s" => Some((
            "const uint sc = u8(o + 106u + (ib >> 1));\n    const float db = f16(o) * float(1u + 2u * ((ib & 1u) == 0u ? sc & 15u : sc >> 4));\n    const uint h = u8(o + 66u + ib);\n    const uint i0 = u8(o + 2u + 8u * ib + 2u * l) | ((h << (8u - 2u * l)) & 256u);\n    const uint i1 = u8(o + 2u + 8u * ib + 2u * l + 1u) | ((h << (7u - 2u * l)) & 256u);\n    const uint sg = u8(o + 74u + 4u * ib + l);\n    const uint g0 = tab[T_IQ3S + i0], g1 = tab[T_IQ3S + i1];",
            "db * float(byteof(g0, j)) * sgn(sg, j)",
            "db * float(byteof(g1, j)) * sgn(sg, j + 4u)",
        )),
        "iq1_s" => Some((
            "const uint qh = u16(o + 34u + 2u * ib);\n    const float dl = f16(o) * float(2u * ((qh >> 12) & 7u) + 1u);\n    const float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;\n    const uint idx = u8(o + 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8);\n    const uint g0 = tab[T_IQ1S + 2u * idx], g1 = tab[T_IQ1S + 2u * idx + 1u];",
            "dl * (float(bitfieldExtract(int(g0), int(8u * j), 8)) + delta)",
            "dl * (float(bitfieldExtract(int(g1), int(8u * j), 8)) + delta)",
        )),
        "iq1_m" => Some((
            "const uint s0 = u16(o + 48u), s1 = u16(o + 50u), s2 = u16(o + 52u), s3 = u16(o + 54u);\n    const float d = unpackHalf2x16((s0 >> 12) | ((s1 >> 8) & 0xF0u) | ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u)).x;\n    const uint s = u16(o + 48u + 2u * (ib >> 1));\n    const float dl = d * float(2u * ((s >> (6u * (ib & 1u) + (l < 2u ? 0u : 3u))) & 7u) + 1u);\n    const uint h = u8(o + 32u + 2u * ib + (l >> 1));\n    const uint idx = u8(o + 4u * ib + l) | ((h << ((l & 1u) == 0u ? 8u : 4u)) & 0x700u);\n    const float delta = (h & ((l & 1u) == 0u ? 0x08u : 0x80u)) != 0u ? -0.125 : 0.125;\n    const uint g0 = tab[T_IQ1S + 2u * idx], g1 = tab[T_IQ1S + 2u * idx + 1u];",
            "dl * (float(bitfieldExtract(int(g0), int(8u * j), 8)) + delta)",
            "dl * (float(bitfieldExtract(int(g1), int(8u * j), 8)) + delta)",
        )),
        _ => None,
    };
    let mut out = String::from("\nvoid decode8(uint idx0, out float v[8]) {\n");
    match fast {
        Some((pre, lo, hi)) => {
            out += &format!(
                "    const uint o = (idx0 / BLOCK_VALS) * BLOCK_BYTES, k0 = idx0 % BLOCK_VALS;\n    const uint ib = k0 >> 5, l = (k0 & 31u) >> 3;\n    {pre}\n    for (uint j = 0u; j < 4u; j++) {{\n        v[j] = {lo};\n        v[j + 4u] = {hi};\n    }}\n"
            );
        }
        None => {
            out += "    for (uint i = 0u; i < 8u; i++) {\n        const uint idx = idx0 + i;\n        v[i] = val((idx / BLOCK_VALS) * BLOCK_BYTES, idx % BLOCK_VALS);\n    }\n";
        }
    }
    out += "}\n";
    out
}
