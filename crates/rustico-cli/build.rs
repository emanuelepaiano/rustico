//! With the `sycl` feature the SYCL library is a shared object (`rustico-sycl/build.rs`): record
//! where it and `libsycl` live so the binaries start without `LD_LIBRARY_PATH`.

fn main() {
    if let Ok(paths) = std::env::var("DEP_RSYCL_RPATH") {
        for p in paths.split(':').filter(|p| !p.is_empty()) {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{p}");
        }
    }
}
