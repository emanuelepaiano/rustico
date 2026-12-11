//! Builds `cpp/rsycl.cpp` into a static library. With oneAPI (`icpx`, found through `ICPX`, `PATH`
//! or `/opt/intel/oneapi`) it is the SYCL implementation; without it, a host stub of the same C
//! interface, so the crate and its tests build and run on any machine. `RUSTICO_SYCL_STUB=1`
//! forces the stub. `RUSTICO_SYCL_TARGETS` (e.g. `intel_gpu_bmg_g21`) selects ahead-of-time
//! compilation for Battlemage instead of JIT from SPIR-V.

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
    cands.into_iter().find(ok)
}

fn main() {
    println!("cargo:rerun-if-changed=cpp/rsycl.cpp");
    println!("cargo:rerun-if-changed=cpp/rsycl.h");
    println!("cargo:rerun-if-changed=cpp/dequant.h");
    println!("cargo:rerun-if-env-changed=ICPX");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_STUB");
    println!("cargo:rerun-if-env-changed=RUSTICO_SYCL_TARGETS");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("rsycl.o");
    let icpx = find_icpx();
    let mut cmd;
    if let Some(icpx) = &icpx {
        cmd = Command::new(icpx);
        cmd.args(["-fsycl", "-O2", "-fPIC", "-std=c++17"]);
        if let Ok(t) = env::var("RUSTICO_SYCL_TARGETS") {
            cmd.arg(format!("-fsycl-targets={t}"));
        }
    } else {
        cmd = Command::new(env::var("CXX").unwrap_or_else(|_| "c++".into()));
        cmd.args(["-O2", "-fPIC", "-std=c++17", "-DRSYCL_STUB"]);
        println!("cargo:warning=rustico-sycl: no oneAPI (icpx) found, building the host stub");
    }
    let st = cmd
        .args(["-c", "cpp/rsycl.cpp", "-o"])
        .arg(&obj)
        .status()
        .expect("C++ compiler");
    assert!(st.success(), "compiling cpp/rsycl.cpp failed");
    let lib = out.join("librsycl.a");
    let st = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("ar");
    assert!(st.success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=rsycl");
    if let Some(icpx) = icpx {
        // <oneapi>/compiler/<ver>/bin/icpx -> <oneapi>/compiler/<ver>/lib
        if let Some(root) = icpx
            .canonicalize()
            .ok()
            .and_then(|p| p.parent()?.parent().map(|p| p.to_path_buf()))
        {
            println!(
                "cargo:rustc-link-search=native={}",
                root.join("lib").display()
            );
        }
        println!("cargo:rustc-link-lib=dylib=sycl");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
