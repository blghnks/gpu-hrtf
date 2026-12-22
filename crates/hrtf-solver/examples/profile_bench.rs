use hrtf_core::grid::{generate_fibonacci_sphere, load_csv_eval_grid};
use hrtf_core::mesh::{load_ply_mesh, load_stl_mesh};
use hrtf_core::types::{AcousticMedium, IncidentField, SourceSpec, Vec3};
use hrtf_gpu::{ComputeBackend, VulkanBackend};
use hrtf_solver::{run_simulation, SimulationProblem, SolverOptions};
use num_complex::Complex64;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn save_pressures(path: &Path, data: &[Complex64]) {
    let mut bytes = Vec::with_capacity(data.len() * 16);
    for c in data {
        bytes.extend_from_slice(&c.re.to_le_bytes());
        bytes.extend_from_slice(&c.im.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn compare_pressures(path: &Path, data: &[Complex64]) -> Option<(f64, f64)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() != data.len() * 16 {
        return None;
    }
    let mut ref_data = Vec::with_capacity(data.len());
    for chunk in bytes.as_chunks::<16>().0 {
        let re = f64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let im = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
        ref_data.push(Complex64::new(re, im));
    }
    let max_ref = ref_data
        .iter()
        .map(|c| c.norm())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let floor = max_ref * 1e-2;
    let mut sum_sq = 0.0_f64;
    let mut max_db = 0.0_f64;
    let mut count = 0usize;
    for (a, b) in data.iter().zip(ref_data.iter()) {
        let ra = a.norm();
        let rb = b.norm();
        if rb >= floor {
            let db = (20.0 * (ra.max(1e-30) / rb).log10()).abs();
            sum_sq += db * db;
            max_db = max_db.max(db);
            count += 1;
        }
    }
    let rms_db = if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        0.0
    };
    Some((rms_db, max_db))
}

fn run_case(
    name: &str,
    backend: &mut VulkanBackend,
    problem: SimulationProblem,
    ref_path: &Path,
    save_ref: bool,
) {
    backend.reset_timings();
    let t_total = Instant::now();
    let out = run_simulation(backend, &problem, SolverOptions::default(), |_, _, _| {}).unwrap();
    let wall_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let bt = backend.timings();

    let sum_asm: f64 = out.telemetry.iter().map(|t| t.assemble_ms).sum();
    let sum_solve: f64 = out.telemetry.iter().map(|t| t.solve_ms).sum();
    let sum_eval: f64 = out.telemetry.iter().map(|t| t.eval_ms).sum();
    let total_iters: usize = out
        .telemetry
        .iter()
        .map(|t| t.iterations.iter().copied().max().unwrap_or(0))
        .sum();
    let n_freq = problem.frequencies.len();

    let asm_other =
        (sum_asm - bt.near_assemble_gpu_ms - bt.near_download_ms - bt.block_invert_cpu_ms).max(0.0);
    let gpu_solve_total = bt.far_matvec_gpu_ms + bt.spmv_gpu_ms + bt.block_jacobi_gpu_ms;
    let arnoldi_cpu = (sum_solve - gpu_solve_total - bt.matvec_xfer_sync_ms).max(0.0);
    let eval_other = (sum_eval - bt.eval_gpu_ms).max(0.0);

    println!(
        "\n=== {name} ({n_freq} freqs, {} tris, {} RHS) ===",
        problem.mesh.elements.len(),
        problem.sources.len()
    );
    println!(
        "Total: {wall_ms:.1} ms ({:.1} ms/freq) | iters={total_iters} ({:.1}/freq) | matvecs={} ({:.2} ms/mv)",
        wall_ms / n_freq as f64,
        total_iters as f64 / n_freq as f64,
        bt.matvec_calls,
        if bt.matvec_calls > 0 { gpu_solve_total / bt.matvec_calls as f64 } else { 0.0 }
    );
    println!(
        "  ASM  : {:7.1} ms ({:5.1}%) | near_gpu={:6.1} | near_dl={:5.1} | blk_inv_cpu={:6.1} | prep+rhs={:6.1}",
        sum_asm,
        100.0 * sum_asm / wall_ms,
        bt.near_assemble_gpu_ms,
        bt.near_download_ms,
        bt.block_invert_cpu_ms,
        asm_other
    );
    println!(
        "  SOLVE: {:7.1} ms ({:5.1}%) | far_gpu={:7.1} ({:4.1}%) | spmv_gpu={:5.1} | blk_gpu={:5.1} | xfer+sync={:5.1} | arnoldi_cpu={:6.1} ({:4.1}%)",
        sum_solve,
        100.0 * sum_solve / wall_ms,
        bt.far_matvec_gpu_ms,
        100.0 * bt.far_matvec_gpu_ms / wall_ms,
        bt.spmv_gpu_ms,
        bt.block_jacobi_gpu_ms,
        bt.matvec_xfer_sync_ms,
        arnoldi_cpu,
        100.0 * arnoldi_cpu / wall_ms
    );
    println!(
        "  EVAL : {:7.1} ms ({:5.1}%) | eval_gpu={:5.1} | other={:5.1}",
        sum_eval,
        100.0 * sum_eval / wall_ms,
        bt.eval_gpu_ms,
        eval_other
    );
    println!(
        "  MEM  : alloc_vram={:.1} MiB | peak_vram={:.1} MiB | peak_rss={:.1} MiB",
        backend.vram_allocated_bytes() as f64 / (1024.0 * 1024.0),
        backend.vram_peak_bytes() as f64 / (1024.0 * 1024.0),
        peak_rss_mb()
    );
    for t in &out.telemetry {
        println!(
            "    f={:7.1} Hz | asm={:6.1}ms solve={:7.1}ms eval={:5.1}ms | iters={:?}",
            t.frequency, t.assemble_ms, t.solve_ms, t.eval_ms, t.iterations
        );
    }

    if save_ref {
        save_pressures(ref_path, &out.pressures);
        println!("  Saved baseline ref -> {}", ref_path.display());
    } else if let Some((rms_db, max_db)) = compare_pressures(ref_path, &out.pressures) {
        println!("  Parity vs baseline: RMS={rms_db:.5} dB, max={max_db:.5} dB");
    }
}

fn main() {
    let save_ref = env::args().any(|a| a == "--save-ref");
    let mut backend = VulkanBackend::new().expect("Vulkan GPU required");
    println!("Device: {}", backend.info().name);

    let ref_dir = Path::new("/home/blghn/Documents/gpu-hrtf/temp/prof_baseline");
    fs::create_dir_all(ref_dir).unwrap();

    // Case 1: SONICOM P0001 Left Ear (38,978 tris, 1 RHS)
    let p0001_mesh = load_stl_mesh(
        Path::new("/home/blghn/Documents/gpu-hrtf/temp/P0001/P0001_graded_left.stl"),
        1e-3,
    )
    .unwrap();
    let ear_el = &p0001_mesh.elements[38838];
    let p0001_src = SourceSpec {
        name: "Left ear".into(),
        element_indices: vec![38838],
        center: ear_el.centroid,
        area: ear_el.area,
        velocity: Complex64::new(1.0, 0.0),
    };
    let p0001_grid = load_csv_eval_grid(
        Path::new("/home/blghn/Documents/gpu-hrtf/temp/P0001/eval_grid_793_sph.csv"),
        true,
    )
    .unwrap();
    let p0001_problem = SimulationProblem {
        mesh: p0001_mesh,
        eval_points: p0001_grid.points,
        medium: AcousticMedium {
            speed_of_sound: 343.0,
            density: 1.1839,
        },
        frequencies: vec![1500.0, 1650.0, 8100.0, 8250.0, 18000.0, 18150.0],
        sources: vec![p0001_src],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };
    run_case(
        "SONICOM P0001 Left (38.9k tris, 1 RHS)",
        &mut backend,
        p0001_problem,
        &ref_dir.join("p0001.bin"),
        save_ref,
    );

    // Case 2: Example Head 16 kHz (17,400 tris, 2 RHS simultaneous)
    let mut head_mesh = load_ply_mesh(
        Path::new("/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/mesh2hrtf/Mesh2Input/Meshes/Data/example_head_max_f_16_kHz.ply"),
        1e-3,
    )
    .unwrap();
    head_mesh.ensure_outward_normals();
    let left_idx = head_mesh.select_elements_near_point(Vec3::new(0.0, 0.085, 0.0), 0.004);
    let right_idx = head_mesh.select_elements_near_point(Vec3::new(0.0, -0.085, 0.0), 0.004);
    let left_src = head_mesh
        .source_spec_from_elements("Left", left_idx, Complex64::new(0.1, 0.0))
        .unwrap();
    let right_src = head_mesh
        .source_spec_from_elements("Right", right_idx, Complex64::new(0.1, 0.0))
        .unwrap();
    let head_grid = generate_fibonacci_sphere(1550, 1.5);
    let head_problem = SimulationProblem {
        mesh: head_mesh,
        eval_points: head_grid.points,
        medium: AcousticMedium {
            speed_of_sound: 346.18,
            density: 1.1839,
        },
        frequencies: vec![4000.0, 4200.0, 15800.0, 16000.0],
        sources: vec![left_src, right_src],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };
    run_case(
        "Head16k Dual-Ear (17.4k tris, 2 RHS)",
        &mut backend,
        head_problem,
        &ref_dir.join("head16k.bin"),
        save_ref,
    );
}
