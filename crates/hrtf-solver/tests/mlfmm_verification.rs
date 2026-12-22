use hrtf_core::fmm::MlfmmPlan;
use hrtf_core::grid::generate_fibonacci_sphere;
use hrtf_core::mesh::{generate_sphere_mesh, load_ply_mesh};
use hrtf_core::octree::Octree;
use hrtf_core::types::{AcousticMedium, BoundaryCondition, IncidentField, Vec3};
use hrtf_gpu::{
    ComputeBackend, CpuBackend, NearFieldPattern, PrecisionMode, VulkanBackend, BLOCK_SIZE,
    NEAR_FIELD_FACTOR,
};
use hrtf_solver::{run_simulation, SimulationProblem, SolverMethod, SolverOptions};
use num_complex::Complex64;
use std::path::Path;
use std::time::Instant;

fn max_rel_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut max_d = 0.0_f64;
    let mut max_n = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        max_d = max_d.max((x - y).norm());
        max_n = max_n.max(x.norm());
    }
    max_d / max_n.max(1e-30)
}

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

#[test]
fn cpu_mlfmm_matches_tier1_on_sphere() {
    let mesh = generate_sphere_mesh(0.1, 3).unwrap();
    let medium = AcousticMedium::default();
    let freq = 5000.0;
    let eval_pts = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
    ];

    let left_src = mesh
        .source_spec_from_elements(
            "Left",
            mesh.select_elements_near_point(Vec3::new(0.0, 0.1, 0.0), 0.02),
            Complex64::new(0.1, 0.0),
        )
        .unwrap();
    let right_src = mesh
        .source_spec_from_elements(
            "Right",
            mesh.select_elements_near_point(Vec3::new(0.0, -0.1, 0.0), 0.02),
            Complex64::new(0.1, 0.0),
        )
        .unwrap();

    let problem = SimulationProblem {
        mesh,
        eval_points: eval_pts,
        medium,
        frequencies: vec![freq],
        sources: vec![left_src, right_src],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };

    let mut cpu = CpuBackend::new();
    let out_t1 = run_simulation(
        &mut cpu,
        &problem,
        SolverOptions {
            method: SolverMethod::MatrixFree,
            precision: PrecisionMode::Fp64,
            tolerance: 1e-7,
            ..Default::default()
        },
        |_, _, _| {},
    )
    .unwrap();

    let out_fmm = run_simulation(
        &mut cpu,
        &problem,
        SolverOptions {
            method: SolverMethod::Mlfmm,
            precision: PrecisionMode::Fp64,
            tolerance: 1e-7,
            mlfmm_depth: Some(3),
            ..Default::default()
        },
        |_, _, _| {},
    )
    .unwrap();

    assert!(out_fmm.telemetry[0].used_mlfmm);
    for (a, b) in out_t1.pressures.iter().zip(out_fmm.pressures.iter()) {
        let db = (20.0 * (a.norm() / b.norm()).log10()).abs();
        let rel = (a - b).norm() / a.norm();
        assert!(
            db < 0.01 && rel < 1e-3,
            "t1={a} fmm={b} db={db:.5} rel={rel:.5}"
        );
    }
}

#[test]
#[ignore]
fn vulkan_mlfmm_matches_cpu_mlfmm_exact() {
    let mesh = generate_sphere_mesh(0.1, 3).unwrap();
    let octree = Octree::build(&mesh, 3);
    let reordered = octree.reordered_mesh(&mesh);
    let n = reordered.elements.len();
    let near = NearFieldPattern::build_from_octree_level(
        &reordered,
        &octree,
        3,
        NEAR_FIELD_FACTOR,
        BLOCK_SIZE,
    );

    let k = AcousticMedium::default().wavenumber(6000.0);
    let plan = MlfmmPlan::build(&octree, k, 3, 4.5);
    let bcs = vec![BoundaryCondition::RIGID; n];

    let mut cpu = CpuBackend::new();
    let mut vk = VulkanBackend::new().expect("Vulkan GPU required");
    cpu.prepare_mesh(&reordered, &near, &[]).unwrap();
    vk.prepare_mesh(&reordered, &near, &[]).unwrap();
    cpu.assemble_frequency(&bcs, k).unwrap();
    vk.assemble_frequency(&bcs, k).unwrap();
    cpu.prepare_mlfmm_frequency(&octree, &plan).unwrap();
    vk.prepare_mlfmm_frequency(&octree, &plan).unwrap();

    let x: Vec<Complex64> = (0..2 * n)
        .map(|i| Complex64::new((i as f64 * 0.137).sin(), (i as f64 * 0.293).cos()))
        .collect();
    let mut y_cpu = vec![Complex64::new(0.0, 0.0); 2 * n];
    let mut y_vk = vec![Complex64::new(0.0, 0.0); 2 * n];

    cpu.apply_raw_matvec(&x, 2, PrecisionMode::Fp64, &mut y_cpu)
        .unwrap();
    vk.apply_raw_matvec(&x, 2, PrecisionMode::Fp64, &mut y_vk)
        .unwrap();
    let raw_diff = max_rel_diff(&y_cpu, &y_vk);

    cpu.apply_preconditioned_matvec(&x, 2, PrecisionMode::Fp64, &mut y_cpu)
        .unwrap();
    vk.apply_preconditioned_matvec(&x, 2, PrecisionMode::Fp64, &mut y_vk)
        .unwrap();
    let prec_diff = max_rel_diff(&y_cpu, &y_vk);

    eprintln!("ML-FMM GPU vs CPU (N={n}, depth=3, 6 kHz): raw_rel={raw_diff:.3e}, prec_rel={prec_diff:.3e}");
    assert!(raw_diff < 1e-12 && prec_diff < 1e-12);
}

#[test]
#[ignore]
fn vulkan_mlfmm_matches_tier1_on_16khz_head_mesh() {
    let ply_path = Path::new(
        "/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/mesh2hrtf/Mesh2Input/Meshes/Data/example_head_max_f_16_kHz.ply",
    );
    let mut mesh = load_ply_mesh(ply_path, 0.001).unwrap();
    mesh.ensure_outward_normals();

    let left_els = mesh.select_elements_near_point(Vec3::new(0.0, 0.085, 0.0), 0.004);
    let right_els = mesh.select_elements_near_point(Vec3::new(0.0, -0.085, 0.0), 0.004);
    let left_src = mesh
        .source_spec_from_elements("Left ear", left_els, Complex64::new(0.1, 0.0))
        .unwrap();
    let right_src = mesh
        .source_spec_from_elements("Right ear", right_els, Complex64::new(0.1, 0.0))
        .unwrap();

    let grid = generate_fibonacci_sphere(1550, 1.5);
    let freqs = vec![1000.0, 4000.0, 8000.0, 12000.0, 16000.0];

    let problem = SimulationProblem {
        mesh,
        eval_points: grid.points,
        medium: AcousticMedium::default(),
        frequencies: freqs.clone(),
        sources: vec![left_src, right_src],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };

    let mut vk = VulkanBackend::new().expect("Vulkan GPU required");

    let t1 = Instant::now();
    let out_t1 = run_simulation(
        &mut vk,
        &problem,
        SolverOptions {
            method: SolverMethod::MatrixFree,
            precision: PrecisionMode::Mixed,
            tolerance: 1e-6,
            ..Default::default()
        },
        |_, _, _| {},
    )
    .unwrap();
    let t1_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let out_fmm = run_simulation(
        &mut vk,
        &problem,
        SolverOptions {
            method: SolverMethod::Mlfmm,
            precision: PrecisionMode::Mixed,
            tolerance: 1e-6,
            ..Default::default()
        },
        |step, total, tele| {
            eprintln!(
                "  [ML-FMM {step}/{total}] f={:6.0} Hz | mlfmm={} | asm={:6.1}ms solve={:6.1}ms eval={:5.1}ms | iters={:?}",
                tele.frequency, tele.used_mlfmm, tele.assemble_ms, tele.solve_ms, tele.eval_ms, tele.iterations
            );
        },
    )
    .unwrap();
    let t2_s = t2.elapsed().as_secs_f64();

    let n_eval = out_t1.pressures.len() / (2 * freqs.len());
    let mut max_db_all = 0.0_f64;
    let mut max_db_audible = 0.0_f64;
    let mut max_rel_peak = 0.0_f64;
    let mut sum_db_sq = 0.0_f64;
    for (fi, &freq) in freqs.iter().enumerate() {
        let mut f_max = 0.0_f64;
        let mut f_max_aud = 0.0_f64;
        let mut f_sum = 0.0_f64;
        let mut max_p_norm = 0.0_f64;
        for m in 0..n_eval {
            for r in 0..2 {
                let idx = (m * 2 + r) * freqs.len() + fi;
                max_p_norm = max_p_norm.max(out_t1.pressures[idx].norm());
            }
        }
        for m in 0..n_eval {
            for r in 0..2 {
                let idx = (m * 2 + r) * freqs.len() + fi;
                let a = out_t1.pressures[idx];
                let b = out_fmm.pressures[idx];
                let db = (20.0 * (a.norm() / b.norm()).log10()).abs();
                let rel_peak = (a - b).norm() / max_p_norm;
                f_max = f_max.max(db);
                if a.norm() >= max_p_norm * 0.01 {
                    f_max_aud = f_max_aud.max(db);
                    max_db_audible = max_db_audible.max(db);
                }
                max_rel_peak = max_rel_peak.max(rel_peak);
                f_sum += db * db;
                max_db_all = max_db_all.max(db);
                sum_db_sq += db * db;
            }
        }
        let f_rms = (f_sum / (2 * n_eval) as f64).sqrt();
        eprintln!(
            "  f={freq:6.0} Hz | rms={f_rms:.5} dB, max(>-40dB)={f_max_aud:.5} dB, max(all)={f_max:.5} dB"
        );
    }
    let rms_db = (sum_db_sq / out_t1.pressures.len() as f64).sqrt();
    eprintln!(
        "17.4k-tri Head (5 freqs x 2 ears x 1550 eval pts): Tier1={t1_s:.2}s vs ML-FMM={t2_s:.2}s | rms={rms_db:.5} dB, max(>-40dB)={max_db_audible:.5} dB, max(all)={max_db_all:.5} dB, max_rel_peak={max_rel_peak:.2e}"
    );
    assert!(out_fmm.telemetry.iter().all(|t| t.used_mlfmm));
    assert!(
        rms_db < 0.01 && max_db_audible < 0.05 && max_rel_peak < 2e-4,
        "rms={rms_db} max_aud={max_db_audible} max_rel_peak={max_rel_peak}"
    );
}

#[test]
#[ignore]
fn vulkan_mlfmm_large_mesh_82k_scaling() {
    let mesh = generate_sphere_mesh(0.1, 6).unwrap();
    let n_elem = mesh.elements.len();
    assert_eq!(n_elem, 81_920);

    let left_els = mesh.select_elements_near_point(Vec3::new(0.0, 0.1, 0.0), 0.008);
    let right_els = mesh.select_elements_near_point(Vec3::new(0.0, -0.1, 0.0), 0.008);
    let left_src = mesh
        .source_spec_from_elements("Left", left_els, Complex64::new(0.1, 0.0))
        .unwrap();
    let right_src = mesh
        .source_spec_from_elements("Right", right_els, Complex64::new(0.1, 0.0))
        .unwrap();

    let grid = generate_fibonacci_sphere(256, 1.5);
    let problem = SimulationProblem {
        mesh,
        eval_points: grid.points,
        medium: AcousticMedium::default(),
        frequencies: vec![16_000.0, 20_000.0],
        sources: vec![left_src, right_src],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };

    let mut vk = VulkanBackend::new().expect("Vulkan GPU required");
    let t0 = Instant::now();
    let out = run_simulation(
        &mut vk,
        &problem,
        SolverOptions {
            method: SolverMethod::Auto,
            precision: PrecisionMode::Mixed,
            tolerance: 1e-6,
            ..Default::default()
        },
        |step, total, tele| {
            eprintln!(
                "  [82k Auto {step}/{total}] f={:6.0} Hz | mlfmm={} | asm={:6.1}ms solve={:6.1}ms eval={:5.1}ms | iters={:?} res={:.2e}",
                tele.frequency, tele.used_mlfmm, tele.assemble_ms, tele.solve_ms, tele.eval_ms, tele.iterations, tele.rel_residuals[0]
            );
        },
    )
    .unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    let rss_mb = peak_rss_mb();

    eprintln!(
        "81,920-tri Sphere (2 freqs x 2 ears x 256 eval pts): total={elapsed:.2}s ({:.2}s/freq), peak RSS={rss_mb:.1} MiB",
        elapsed / 2.0
    );
    assert!(out.telemetry.iter().all(|t| t.used_mlfmm));
    assert!(out.telemetry.iter().all(|t| t.rel_residuals[0] < 2e-6));
    assert!(rss_mb < 4096.0, "peak RSS exceeded 4 GiB: {rss_mb:.1} MiB");
}
