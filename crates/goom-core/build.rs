fn main() {
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch != "wasm32" {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let c_goom_dir = std::path::Path::new(&manifest_dir)
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target/c_goom");
        println!("cargo:rustc-link-search=native={}", c_goom_dir.display());
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rerun-if-changed={}", c_goom_dir.join("libgoom2k4.a").display());

    }
}

