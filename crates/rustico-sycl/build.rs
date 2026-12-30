//! Builds `cpp/rsycl.cpp` into a static library. With oneAPI (`icpx`, found through `ICPX`, `PATH`
//! or `/opt/intel/oneapi`) it is the SYCL implementation; without it, a host stub of the same C
//! interface, so the crate and its tests build and run on any machine. `RUSTICO_SYCL_STUB=1`
//! forces the stub. `RUSTICO_SYCL_TARGETS` (e.g. `intel_gpu_bmg_g21,spir64`: Battlemage ahead of time
//! plus SPIR-V for the other devices) selects ahead-of-time compilation, which needs Intel's `ocloc`
//! (docs/sycl-setup.md, section 5). By default the kernels are SPIR-V, compiled by the driver on
//! first use and kept in its cache (`~/.cache/neo_compiler_cache`).

use std::{env, path::PathBuf, process::Command};

fn find_icpx() -> Option<PathBuf> {
    if env::var_os("RUSTICO_SYCL_STUB").is_some() {
        return None;
    }
    if let Some(p) = env::var_os("ICPX") {
        return Some(p.into());
    }
    let ok = |p: &PathBuf| {
        Command::new(p)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let mut cands = vec![PathBuf::from("icpx")];
    cands.push("/opt/intel/oneapi/compiler/latest/bin/icpx".into());
    // `latest` may point to a runtime-only version (installing oneMKL pulls in a newer compiler
    // runtime without icpx): then the newest version directory that has the compiler.
    let mut versions: Vec<PathBuf> = std::fs::read_dir("/opt/intel/oneapi/compiler")
        .map(|d| d.flatten().map(|e| e.path().join("bin/icpx")).collect())
        .unwrap_or_default();
    versions.sort();
    cands.extend(versions.into_iter().rev());
    let found = cands.into_iter().find(ok);
    if found.is_none() && env::var_os("ONEAPI_ROOT").is_some() {
        println!(
            "cargo:warning=oneAPI's environment is set but no icpx was found: building the host \
             stub (nothing will run on a GPU)"
        );
    }
    found
}

/// The newest GCC installation that has the libstdc++ headers: clang (so `icpx`) picks the newest
/// GCC directory, and on Ubuntu 24.04 that is GCC 14 even when only `libstdc++-13-dev` is
/// installed ("C++ header location not resolved"). `RUSTICO_SYCL_GCC` overrides.
fn gcc_install_dir() -> Option<PathBuf> {
    if let Some(p) = env::var_os("RUSTICO_SYCL_GCC") {
        return Some(p.into());
    }
    let mut best: Option<(u32, PathBuf)> = None;
    for entry in std::fs::read_dir("/usr/lib/gcc/x86_64-linux-gnu")
        .ok()?
        .flatten()
    {
        let name = entry.file_name();
        let Some(v) = name.to_str().and_then(|n| n.parse::<u32>().ok()) else {
            continue;
        };
        if PathBuf::from(format!("/usr/include/c++/{v}")).is_dir()
            && best.as_ref().is_none_or(|(b, _)| v > *b)
        {
            best = Some((v, entry.path()));
        }
    }
    best.map(|(_, p)| p)
}

/// `<oneapi>/compiler/<ver>/bin/icpx` -> `<oneapi>/compiler/<ver>/lib` (libsycl).
fn oneapi_lib(icpx: &std::path::Path) -> Option<PathBuf> {
    // Found through `PATH` it is a bare name: look it up there.
    let full = if icpx.components().count() > 1 {
        icpx.to_path_buf()
    } else {
        env::split_paths(&env::var_os("PATH")?)
            .map(|d| d.join(icpx))
            .find(|p| p.is_file())?
    };
    let root = full.canonicalize().ok()?.parent()?.parent()?.to_path_buf();
    Some(root.join("lib"))
}

fn main() {
    println!("cargo:rerun-if-changed=cpp/rsycl.cpp");
    println!("cargo:rerun-if-changed=cpp/blocks.cpp");
    println!("cargo:rerun-if-changed=cpp/gemm.cpp");
    println!("cargo:rerun-if-changed=cpp/vision.cpp");
    println!("cargo:rerun-if-changed=cpp/dpas.cpp");
    println!("cargo:rerun-if-changed=cpp/moe_dpas.cpp");
    println!("cargo:rerun-if-changed=cpp/lm_head.cpp");
    println!("cargo:rerun-if-changed=cpp/prefill.cpp");
    println!("cargo:rerun-if-changed=cpp/mxfp4.cpp");
    println!("cargo:rerun-if-changed=cpp/mxfp4_esimd.cpp");
    println!("cargo:rerun-if-changed=cpp/gdp.cpp");
    println!("cargo:rerun-if-changed=cpp/mqa.cpp");
    println!("cargo:rerun-if-changed=cpp/nemo.cpp");
    println!("cargo:rerun-if-changed=cpp/inkling2.cpp");
    println!("cargo:rerun-if-changed=cpp/ctx.h");
    println!("cargo:rerun-if-changed=cpp/rsycl.h");
    println!("cargo:rerun-if-changed=cpp/dequant.h");
    println!("cargo:rerun-if-env-changed=ICPX");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_STUB");
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_GCC");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_TARGETS");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_AOT");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let Some(icpx) = find_icpx() else {
        // Host stub: a plain static library of the same C interface.
        println!("cargo:warning=rustico-sycl: no oneAPI (icpx) found, building the host stub");
        let mut objs = Vec::new();
        for src in [
            "rsycl",
            "blocks",
            "gemm",
            "vision",
            "dpas",
            "moe_dpas",
            "lm_head",
            "prefill",
            "mxfp4",
            "mxfp4_esimd",
            "gdp",
            "mqa",
            "nemo",
            "inkling2",
        ] {
            let obj = out.join(format!("{src}.o"));
            let st = Command::new(env::var("CXX").unwrap_or_else(|_| "c++".into()))
                .args(["-O3", "-fPIC", "-std=c++20", "-DRSYCL_STUB", "-c"])
                .arg(format!("cpp/{src}.cpp"))
                .arg("-o")
                .arg(&obj)
                .status()
                .expect("C++ compiler");
            assert!(st.success(), "compiling cpp/{src}.cpp failed");
            objs.push(obj);
        }
        let st = Command::new("ar")
            .arg("crs")
            .arg(out.join("librsycl.a"))
            .args(&objs)
            .status()
            .expect("ar");
        assert!(st.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=rsycl");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        return;
    };

    // SYCL: the device code is embedded and finalized only by `icpx -fsycl` at link time, so the
    // library is linked by icpx into a shared object (an object linked by rustc's linker would
    // have no kernels and crash at the first launch).
    // Two-library split (S0.5): regular kernels stay at 128 GRF (`librsycl.so`); ESIMD/DPAS
    // kernels that spill at 128 GRF live in `XL_SRCS` (`librsycl_xl.so`) compiled with
    // `-doubleGRF` because the `grf_size<256>` property does not reach ESIMD kernels under AOT.
    let lib_dir = oneapi_lib(&icpx);
    let gcc_dir = gcc_install_dir();
    let targets = env::var("RUSTICO_SYCL_TARGETS").ok();
    let aot_dev = env::var("RUSTICO_SYCL_AOT").ok();
    let check_ocloc = |label: &str| {
        if Command::new("ocloc").arg("--help").output().is_err() {
            println!(
                "cargo:warning={label} needs Intel's offline compiler `ocloc` \
                 (sudo apt install intel-ocloc), not found in PATH"
            );
        }
    };
    if let Some(t) = &targets
        && t.split(',').any(|x| x.trim() != "spir64")
    {
        check_ocloc(&format!("RUSTICO_SYCL_TARGETS={t}"));
    }
    if let Some(d) = &aot_dev {
        check_ocloc(&format!("RUSTICO_SYCL_AOT={d}"));
    }

    let build_sycl_so = |name: &str, srcs: &[&str], double_grf: bool, extra_libs: &[&str]| {
        let mut cmd = Command::new(&icpx);
        cmd.args([
            "-fsycl",
            "-O3",
            "-fp-model=precise",
            "-fPIC",
            "-shared",
            "-std=c++20",
            "-fsycl-max-parallel-link-jobs=8",
        ]);
        if let Some(g) = &gcc_dir {
            cmd.arg(format!("--gcc-install-dir={}", g.display()));
        }
        if let Some(dev) = &aot_dev {
            // AOT for a specific Intel GPU generation (e.g. `RUSTICO_SYCL_AOT=bmg`).
            cmd.arg("-fsycl-targets=spir64_gen");
            cmd.arg("-Xsycl-target-backend=spir64_gen");
            if double_grf {
                cmd.arg(format!("-device {dev} -options -doubleGRF"));
            } else {
                cmd.arg(format!("-device {dev}"));
            }
        } else if let Some(t) = &targets {
            cmd.arg(format!("-fsycl-targets={t}"));
            if double_grf {
                if t.split(',').any(|x| x.trim() != "spir64") {
                    cmd.arg("-Xsycl-target-backend");
                    #[allow(clippy::suspicious_command_arg_space)]
                    cmd.arg("-options -doubleGRF");
                } else {
                    cmd.arg("-Xsycl-target-backend");
                    cmd.arg("-doubleGRF");
                }
            }
        } else if double_grf {
            // JIT (`spir64`): IGC runtime accepts `-doubleGRF` directly (no `ocloc` `-options` wrapper).
            cmd.arg("-Xsycl-target-backend");
            cmd.arg("-doubleGRF");
        }
        // Each shared library finds libsycl (and sibling libs in OUT_DIR) through its own RUNPATH.
        cmd.arg(format!("-Wl,-rpath,{}", out.display()));
        if let Some(lib) = &lib_dir {
            cmd.arg(format!("-Wl,-rpath,{}", lib.display()));
        }
        for s in srcs {
            cmd.arg(s);
        }
        if !extra_libs.is_empty() {
            cmd.arg(format!("-L{}", out.display()));
            for l in extra_libs {
                cmd.arg(format!("-l{l}"));
            }
        }
        let st = cmd
            .arg("-o")
            .arg(out.join(format!("lib{name}.so")))
            .status()
            .expect("icpx");
        assert!(st.success(), "compiling lib{name}.so with icpx failed");
    };

    const XL_SRCS: &[&str] = &["cpp/prefill.cpp", "cpp/mxfp4_esimd.cpp"];
    build_sycl_so(
        "rsycl",
        &[
            "cpp/rsycl.cpp",
            "cpp/blocks.cpp",
            "cpp/gemm.cpp",
            "cpp/vision.cpp",
            "cpp/dpas.cpp",
            "cpp/moe_dpas.cpp",
            "cpp/lm_head.cpp",
            "cpp/mxfp4.cpp",
            "cpp/gdp.cpp",
            "cpp/mqa.cpp",
            "cpp/nemo.cpp",
            "cpp/inkling2.cpp",
        ],
        false,
        &[],
    );
    if !XL_SRCS.is_empty() {
        build_sycl_so("rsycl_xl", XL_SRCS, true, &["rsycl"]);
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
    // For the crates that depend on this one: `DEP_RSYCL_RPATH` (colon-separated).
    let mut rpath = out.display().to_string();
    if !XL_SRCS.is_empty() {
        println!("cargo:rustc-link-lib=dylib=rsycl_xl");
    }
    println!("cargo:rustc-link-lib=dylib=rsycl");
    if let Some(lib) = &lib_dir {
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        rpath = format!("{rpath}:{}", lib.display());
    }
    println!("cargo:rpath={rpath}");
    println!("cargo:rustc-link-lib=dylib=sycl");
}
