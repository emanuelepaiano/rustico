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
            src = gemm_source(&src, name.ends_with("_ids"));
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
fn gemm_source(deq: &str, ids: bool) -> String {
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
    body + if ids { GEMM_IDS_MAIN } else { GEMM_MAIN }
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
        for (uint i = 0u; i < 8u; i++) {
            const uint e = tid + i * 256u, r = e >> 5, k = e & 31u;
            const uint row = r0 + r;
            float v = 0.0;
            if (row < p.rows) {
                const uint idx = row * p.cols + k0 + k;
                v = val((idx / BLOCK_VALS) * BLOCK_BYTES, idx % BLOCK_VALS);
            }
            sw[r][k] = v;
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
    const uint tx = tid & 15u, ty = tid >> 4;
    float acc[4][4];
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = 0.0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        for (uint i = 0u; i < 8u; i++) {
            const uint e = tid + i * 256u, r = e >> 5, k = e & 31u;
            const uint row = r0 + r;
            float v = 0.0;
            if (row < p.rows) {
                const uint idx = (ex * p.rows + row) * p.cols + k0 + k;
                v = val((idx / BLOCK_VALS) * BLOCK_BYTES, idx % BLOCK_VALS);
            }
            sw[r][k] = v;
            const uint t = t0 + r;
            sx[r][k] = t < cnt ? xs[(perm[base + t] / p.xdiv) * p.cols + k0 + k] : 0.0;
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
        if (t >= cnt) continue;
        const uint slot = perm[base + t];
        for (uint i = 0u; i < 4u; i++) {
            const uint row = r0 + ty * 4u + i;
            if (row < p.rows) ys[slot * p.rows + row] = acc[i][j];
        }
    }
}
"#;
