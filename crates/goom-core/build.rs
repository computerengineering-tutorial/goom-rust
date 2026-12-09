//! Build script for `goom-core`.
//!
//! Configures native linker search paths and libraries for the reference C `goom2k4`
//! static library (`libgoom2k4.a`) on non-WebAssembly targets, enabling FFI
//! parity tests, frame inspection, and benchmarks.

/// Emits Cargo link directives for `libgoom2k4.a` when building for non-`wasm32` targets.
fn main() {
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_arch == "x86_64" && target_os == "linux" {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        // Resolve `<workspace_root>/target/c_goom` from `crates/goom-core`.
        let c_goom_dir = std::path::Path::new(&manifest_dir)
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target/c_goom");
        println!("cargo:rustc-link-search=native={}", c_goom_dir.display());
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
        if target_env != "msvc" {
            println!("cargo:rustc-link-lib=m");
        }
        println!("cargo:rerun-if-changed={}", c_goom_dir.join("libgoom2k4.a").display());

    }
}

