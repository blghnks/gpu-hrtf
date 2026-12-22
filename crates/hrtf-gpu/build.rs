use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders_dir = manifest_dir.join("../../shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", shaders_dir.display());

    let entries = fs::read_dir(&shaders_dir).expect("missing shaders directory");
    for entry in entries {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        compile_shader(&path, &out_dir);
    }
}

fn compile_shader(src: &Path, out_dir: &Path) {
    let stem = src.file_stem().unwrap().to_str().unwrap();
    let dst = out_dir.join(format!("{stem}.spv"));
    let output = Command::new("glslc")
        .arg("--target-env=vulkan1.3")
        .arg("-O")
        .arg(src)
        .arg("-o")
        .arg(&dst)
        .output()
        .expect("failed to invoke glslc");

    if !output.status.success() {
        panic!(
            "glslc failed for {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
