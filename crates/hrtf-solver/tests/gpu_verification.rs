use hrtf_core::bem::{evaluate_field_pressures, solve_frequency_cpu};
use hrtf_core::grid::generate_fibonacci_sphere;
use hrtf_core::mesh::{
    generate_sphere_mesh, load_mesh2hrtf_project, load_numcalc_pevalgrid, load_ply_mesh,
};
use hrtf_core::types::{AcousticMedium, BoundaryCondition, IncidentField, Vec3};
use hrtf_gpu::{ComputeBackend, CpuBackend, PrecisionMode, VulkanBackend};
use hrtf_solver::{run_simulation, SimulationProblem, SolverOptions};
use num_complex::Complex64;
use std::path::Path;
use std::time::Instant;

#[test]
fn cpu_hybrid_dual_rhs_matches_exact_dense_bem() {
    let mesh = generate_sphere_mesh(0.09, 2).unwrap();
    let medium = AcousticMedium::default();
    let freq = 1500.0;
    let eval_pts = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
    ];

    let left_src = mesh
        .source_spec_from_elements(
            "Left",
            mesh.select_elements_near_point(Vec3::new(0.0, 0.09, 0.0), 0.02),
            Complex64::new(0.1, 0.0),
        )
        .unwrap();
    let right_src = mesh
        .source_spec_from_elements(
            "Right",
            mesh.select_elements_near_point(Vec3::new(0.0, -0.09, 0.0), 0.02),
            Complex64::new(0.1, 0.0),
        )
        .unwrap();

    let problem = SimulationProblem {
        mesh: mesh.clone(),
        eval_points: eval_pts.clone(),
        medium,
        frequencies: vec![freq],
        sources: vec![left_src.clone(), right_src.clone()],
        incident: IncidentField::default(),
        material_curves: Vec::new(),
    };

    let mut cpu = CpuBackend::new();
    let opts = SolverOptions {
        precision: PrecisionMode::Fp64,
        tolerance: 1e-8,
        ..Default::default()
    };
    let out = run_simulation(&mut cpu, &problem, opts, |_, _, _| {}).unwrap();

    for (r_idx, src) in [left_src, right_src].iter().enumerate() {
        let mut bcs = vec![BoundaryCondition::RIGID; mesh.elements.len()];
        for &el in &src.element_indices {
            bcs[el] = BoundaryCondition::Velocity(src.velocity);
        }
        let sol = solve_frequency_cpu(&mesh, &bcs, &IncidentField::default(), medium, freq, false)
            .unwrap();
        let ref_p =
            evaluate_field_pressures(&mesh, &sol, &IncidentField::default(), &eval_pts, medium);
        for (m, &rp) in ref_p.iter().enumerate() {
            let hp = out.pressures[m * 2 + r_idx];
            let db = (20.0 * (hp.norm() / rp.norm()).log10()).abs();
            let rel = (hp - rp).norm() / rp.norm();
            assert!(
                db < 0.01 && rel < 1e-3,
                "src={r_idx} pt={m}: hybrid={hp} exact={rp} db={db:.5} rel={rel:.5}"
            );
        }
    }
}

#[test]
#[ignore]
fn vulkan_gpu_matches_numcalc_on_all_60_shtf_frequencies() {
    let ref_root =
        Path::new("/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/tests/resources/SHTF");
    let proj = load_mesh2hrtf_project(ref_root).unwrap();
    let eval_pts = proj.eval_grids[0].points.clone();
    let n_eval = eval_pts.len();
    let n_freq = proj.frequencies.len();

    let mut vk = VulkanBackend::new().expect("Vulkan GPU required");
    eprintln!(
        "Vulkan device: {} (UMA={}, VRAM={:.2} GiB, subgroup={})",
        vk.info().name,
        vk.info().unified_memory,
        vk.info().device_local_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vk.info().subgroup_size
    );

    let problem = SimulationProblem {
        mesh: proj.mesh.clone(),
        eval_points: eval_pts,
        medium: proj.medium,
        frequencies: proj.frequencies.clone(),
        sources: proj.sources.clone(),
        incident: IncidentField::default(),
        material_curves: proj.material_curves.clone(),
    };

    for precision in [PrecisionMode::Mixed, PrecisionMode::Fp64] {
        let t0 = Instant::now();
        let opts = SolverOptions {
            precision,
            tolerance: 1e-6,
            ..Default::default()
        };
        let out = run_simulation(&mut vk, &problem, opts, |_, _, _| {}).unwrap();
        let elapsed = t0.elapsed().as_secs_f64();

        let mut max_db = 0.0_f64;
        let mut sum_db_sq = 0.0_f64;
        let mut count = 0usize;

        for f_idx in 0..n_freq {
            for r_idx in 0..2 {
                let ref_file = ref_root
                    .join("NumCalc")
                    .join(format!("source_{}", r_idx + 1))
                    .join("be.out")
                    .join(format!("be.{}", f_idx + 1))
                    .join("pEvalGrid");
                let p_ref = load_numcalc_pevalgrid(&ref_file).unwrap();
                for (m, &ref_p) in p_ref.iter().enumerate().take(n_eval) {
                    let p_gpu = out.pressures[(m * 2 + r_idx) * n_freq + f_idx];
                    let db = (20.0 * (p_gpu.norm() / ref_p.norm()).log10()).abs();
                    max_db = max_db.max(db);
                    sum_db_sq += db * db;
                    count += 1;
                }
            }
        }
        let rms_db = (sum_db_sq / count as f64).sqrt();
        let avg_iters: f64 = out
            .telemetry
            .iter()
            .flat_map(|t| t.iterations.iter())
            .map(|&i| i as f64)
            .sum::<f64>()
            / (2 * n_freq) as f64;
        eprintln!(
            "SHTF 60 freqs x 2 ears ({precision:?}): total={elapsed:.2}s ({:.1} ms/freq), avg_iters={avg_iters:.1}, rms_db={rms_db:.5} dB, max_db={max_db:.5} dB",
            elapsed * 1e3 / n_freq as f64
        );
        assert!(
            max_db < 0.05 && rms_db < 0.01,
            "{precision:?}: max_db={max_db}, rms_db={rms_db}"
        );
    }
}

#[test]
#[ignore]
fn vulkan_gpu_benchmark_16khz_head_mesh() {
    let ply_path = Path::new(
        "/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/mesh2hrtf/Mesh2Input/Meshes/Data/example_head_max_f_16_kHz.ply",
    );
    let mut mesh = load_ply_mesh(ply_path, 0.001).unwrap();
    mesh.ensure_outward_normals();

    // Select ear canal elements at standard head ear coordinates (+/- 85mm Y)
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
    let t_mix = Instant::now();
    let out_mix = run_simulation(
        &mut vk,
        &problem,
        SolverOptions {
            precision: PrecisionMode::Mixed,
            tolerance: 1e-6,
            ..Default::default()
        },
        |step, total, tele| {
            eprintln!(
                "  [Mixed {step}/{total}] f={:6.0} Hz | asm={:6.1}ms solve={:6.1}ms eval={:5.1}ms | iters={:?} res={:.2e}",
                tele.frequency, tele.assemble_ms, tele.solve_ms, tele.eval_ms, tele.iterations, tele.rel_residuals[0]
            );
        },
    )
    .unwrap();
    let mix_s = t_mix.elapsed().as_secs_f64();

    let problem_f64 = SimulationProblem {
        frequencies: vec![4000.0, 16000.0],
        ..problem
    };
    let t_f64 = Instant::now();
    let out_f64 = run_simulation(
        &mut vk,
        &problem_f64,
        SolverOptions {
            precision: PrecisionMode::Fp64,
            tolerance: 1e-6,
            ..Default::default()
        },
        |_, _, _| {},
    )
    .unwrap();
    let f64_s = t_f64.elapsed().as_secs_f64();

    let mut max_db = 0.0_f64;
    let mut sum_db_sq = 0.0_f64;
    let mut count = 0usize;
    let n_eval = out_f64.pressures.len() / (2 * 2);
    for (f64_i, mix_i) in [(0usize, 1usize), (1usize, 4usize)] {
        for m in 0..n_eval {
            for r in 0..2 {
                let a = out_mix.pressures[(m * 2 + r) * freqs.len() + mix_i];
                let b = out_f64.pressures[(m * 2 + r) * 2 + f64_i];
                let db = (20.0 * (a.norm() / b.norm()).log10()).abs();
                max_db = max_db.max(db);
                sum_db_sq += db * db;
                count += 1;
            }
        }
    }
    let rms_db = (sum_db_sq / count as f64).sqrt();
    eprintln!(
        "17.4k-tri Head (2 ears x 1550 eval pts): Mixed 5 freqs={mix_s:.2}s ({:.2}s/freq), FP64 2 freqs={f64_s:.2}s ({:.2}s/freq) | Mixed-vs-FP64 rms={rms_db:.6} dB, max={max_db:.6} dB",
        mix_s / freqs.len() as f64,
        f64_s / 2.0
    );
    assert!(rms_db < 0.01 && max_db < 0.05, "rms={rms_db} max={max_db}");
}
