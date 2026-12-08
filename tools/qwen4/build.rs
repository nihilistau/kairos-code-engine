// With the `cuda` feature, compile kernels/qwen4.cu to PTX (nvcc on PATH or under CUDA_PATH) and
// link the driver library. Without it there is nothing to do: the reference and the tokenizer are
// plain Rust.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/qwen4.cu");
    println!("cargo:rerun-if-env-changed=QWEN4_CUDA_ARCH");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("qwen4.ptx");
    let arch = std::env::var("QWEN4_CUDA_ARCH").unwrap_or_else(|_| "sm_75".into());
    let cuda = std::env::var("CUDA_PATH").ok().map(PathBuf::from);
    let nvcc = cuda
        .as_ref()
        .map(|c| c.join("bin").join("nvcc"))
        .filter(|p| p.with_extension("exe").exists() || p.exists());
    let st = Command::new(nvcc.unwrap_or_else(|| "nvcc".into()))
        .args([
            "-ptx",
            "-O3",
            &format!("-arch={arch}"),
            "kernels/qwen4.cu",
            "-o",
        ])
        .arg(&out)
        .status()
        .expect("nvcc not found: install the CUDA toolkit or build without --features cuda");
    assert!(st.success(), "nvcc failed");
    if let Some(c) = cuda {
        let lib = if cfg!(windows) {
            c.join("lib").join("x64")
        } else {
            c.join("lib64").join("stubs")
        };
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
}
