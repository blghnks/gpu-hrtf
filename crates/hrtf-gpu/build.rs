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
        let stem = path.file_stem().unwrap().to_str().unwrap();
        if matches!(
            stem,
            "far_m2l_l2p_f32" | "bem_matvec_far_f32" | "block_gs_sweep_f32" | "far_p2m_dir"
        ) {
            compile_shader_with_defs(&path, &out_dir, &format!("{stem}_rhs1"), &["-DNUM_RHS=1"]);
            compile_shader_with_defs(&path, &out_dir, &format!("{stem}_rhs2"), &["-DNUM_RHS=2"]);
        } else {
            compile_shader_with_defs(&path, &out_dir, stem, &[]);
        }
    }
}

fn compile_shader_with_defs(src: &Path, out_dir: &Path, out_stem: &str, extra_args: &[&str]) {
    let dst = out_dir.join(format!("{out_stem}.spv"));
    let mut cmd = Command::new("glslc");
    cmd.arg("--target-env=vulkan1.3").arg("-O");
    for arg in extra_args {
        cmd.arg(arg);
    }
    let output = cmd
        .arg(src)
        .arg("-o")
        .arg(&dst)
        .output()
        .expect("failed to invoke glslc");

    if !output.status.success() {
        panic!(
            "glslc failed for {} ({out_stem}):\n{}",
            src.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
