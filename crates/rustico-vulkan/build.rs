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
    for (p, name, ids) in jobs {
        let src = fs::read_to_string(&p).unwrap();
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
