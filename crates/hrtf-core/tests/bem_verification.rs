use hrtf_core::bem::{evaluate_field_pressures, solve_frequency_cpu};
use hrtf_core::mesh::{
    generate_sphere_mesh, load_mesh2hrtf_project, load_numcalc_pevalgrid, load_ply_mesh,
};
use hrtf_core::types::{
    AcousticMedium, BoundaryCondition, IncidentField, PlaneWave, PointSource, Vec3, FOUR_PI,
};
use num_complex::Complex64;
use std::path::Path;

fn spherical_bessel_j(n_max: usize, x: f64) -> Vec<f64> {
    let mut j = vec![0.0; n_max + 2];
    let start = n_max + 25;
    let mut curr = 0.0;
    let mut next = 1e-30;
    let mut vals = vec![0.0; start + 1];
    for n in (0..start).rev() {
        let prev = ((2 * n + 3) as f64 / x) * next - curr;
        vals[n] = prev;
        curr = next;
        next = prev;
        if vals[n].abs() > 1e200 {
            let scale = 1e-200;
            for v in &mut vals[n..=start] {
                *v *= scale;
            }
            curr *= scale;
            next *= scale;
        }
    }
    let j0_exact = x.sin() / x;
    let scale = j0_exact / vals[0];
    for n in 0..=n_max + 1 {
        j[n] = vals[n] * scale;
    }
    j
}

fn spherical_neumann_y(n_max: usize, x: f64) -> Vec<f64> {
    let mut y = vec![0.0; n_max + 2];
    y[0] = -x.cos() / x;
    y[1] = -x.cos() / (x * x) - x.sin() / x;
    for n in 1..=n_max {
        y[n + 1] = ((2 * n + 1) as f64 / x) * y[n] - y[n - 1];
    }
    y
}

fn legendre_p(n_max: usize, mu: f64) -> Vec<f64> {
    let mut p = vec![0.0; n_max + 1];
    p[0] = 1.0;
    if n_max >= 1 {
        p[1] = mu;
    }
    for n in 1..n_max {
        let nf = n as f64;
        p[n + 1] = ((2.0 * nf + 1.0) * mu * p[n] - nf * p[n - 1]) / (nf + 1.0);
    }
    p
}

fn analytical_sphere_plane_wave(a: f64, k: f64, r: f64, cos_theta: f64, rigid: bool) -> Complex64 {
    let ka = k * a;
    let kr = k * r;
    let n_max = ((ka.max(kr) + 20.0) as usize).max(25);
    let j_ka = spherical_bessel_j(n_max, ka);
    let y_ka = spherical_neumann_y(n_max, ka);
    let j_kr = spherical_bessel_j(n_max, kr);
    let y_kr = spherical_neumann_y(n_max, kr);
    let p_l = legendre_p(n_max, cos_theta);

    let mut total = Complex64::new(0.0, 0.0);
    let mut i_pow = Complex64::new(1.0, 0.0);
    let i_unit = Complex64::new(0.0, 1.0);

    for n in 0..=n_max {
        let h_ka = Complex64::new(j_ka[n], y_ka[n]);
        let h_kr = Complex64::new(j_kr[n], y_kr[n]);
        let coeff = if rigid {
            let nf = n as f64;
            let dj_ka = if n == 0 {
                -j_ka[1]
            } else {
                j_ka[n - 1] - ((nf + 1.0) / ka) * j_ka[n]
            };
            let dy_ka = if n == 0 {
                -y_ka[1]
            } else {
                y_ka[n - 1] - ((nf + 1.0) / ka) * y_ka[n]
            };
            let dh_ka = Complex64::new(dj_ka, dy_ka);
            -Complex64::new(dj_ka, 0.0) / dh_ka
        } else {
            -Complex64::new(j_ka[n], 0.0) / h_ka
        };
        let term =
            i_pow * ((2 * n + 1) as f64) * (Complex64::new(j_kr[n], 0.0) + coeff * h_kr) * p_l[n];
        total += term;
        i_pow *= i_unit;
    }
    total
}

#[test]
fn pulsating_sphere_matches_analytical_exact() {
    let radius = 0.1;
    let mesh = generate_sphere_mesh(radius, 3).unwrap();
    let eff_r = (mesh.elements.iter().map(|e| e.area).sum::<f64>() / FOUR_PI).sqrt();
    let medium = AcousticMedium {
        speed_of_sound: 343.0,
        density: 1.2,
    };
    let v0 = Complex64::new(0.1, 0.0);
    let bcs = vec![BoundaryCondition::Velocity(v0); mesh.elements.len()];
    let eval_pts = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(0.0, 0.0, -2.0),
    ];

    for freq in [500.0, 1500.0, 3000.0] {
        let k = medium.wavenumber(freq);
        let sol = solve_frequency_cpu(&mesh, &bcs, &IncidentField::default(), medium, freq, false)
            .unwrap();
        let pressures =
            evaluate_field_pressures(&mesh, &sol, &IncidentField::default(), &eval_pts, medium);

        for (&pt, &p_num) in eval_pts.iter().zip(pressures.iter()) {
            let r = pt.norm();
            let phase = Complex64::from_polar(1.0, k * (r - eff_r));
            let p_ana = Complex64::new(
                0.0,
                -medium.density * medium.speed_of_sound * k * eff_r * eff_r,
            ) * v0
                * phase
                / (r * Complex64::new(1.0, -k * eff_r));
            let rel_err = (p_num - p_ana).norm() / p_ana.norm();
            let db_err = (20.0 * (p_num.norm() / p_ana.norm()).log10()).abs();
            assert!(
                rel_err < 0.03 && db_err < 0.25,
                "f={freq} r={r}: num={p_num} ana={p_ana} rel_err={rel_err} db_err={db_err}"
            );
        }
    }
}

#[test]
fn rigid_and_soft_sphere_scattering_match_mie() {
    let radius = 0.1;
    let mesh = generate_sphere_mesh(radius, 3).unwrap();
    let eff_r = (mesh.elements.iter().map(|e| e.area).sum::<f64>() / FOUR_PI).sqrt();
    let medium = AcousticMedium::default();
    let freq = 1000.0;
    let k = medium.wavenumber(freq);

    let incident = IncidentField {
        plane_waves: vec![PlaneWave {
            direction: Vec3::new(1.0, 0.0, 0.0),
            amplitude: Complex64::new(1.0, 0.0),
        }],
        point_sources: Vec::new(),
    };
    let eval_pts = vec![
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(-0.5, 0.0, 0.0),
    ];

    for rigid in [true, false] {
        let bcs = if rigid {
            vec![BoundaryCondition::RIGID; mesh.elements.len()]
        } else {
            vec![BoundaryCondition::Pressure(Complex64::new(0.0, 0.0)); mesh.elements.len()]
        };
        let sol = solve_frequency_cpu(&mesh, &bcs, &incident, medium, freq, false).unwrap();
        let pressures = evaluate_field_pressures(&mesh, &sol, &incident, &eval_pts, medium);
        for (&pt, &p_num) in eval_pts.iter().zip(pressures.iter()) {
            let r = pt.norm();
            let cos_theta = pt.x / r;
            let p_ana = analytical_sphere_plane_wave(eff_r, k, r, cos_theta, rigid);
            let rel_err = (p_num - p_ana).norm() / p_ana.norm();
            assert!(
                rel_err < 0.02,
                "rigid={rigid} pt={pt:?}: num={p_num} ana={p_ana} rel_err={rel_err}"
            );
        }
    }
}

#[test]
fn admittance_sphere_matches_analytical() {
    let radius = 0.1;
    let mesh = generate_sphere_mesh(radius, 3).unwrap();
    let eff_r = (mesh.elements.iter().map(|e| e.area).sum::<f64>() / FOUR_PI).sqrt();
    let medium = AcousticMedium::default();
    let freq = 1000.0;
    let k = medium.wavenumber(freq);
    let y_norm = Complex64::new(0.3, -0.2);
    let v0 = Complex64::new(0.1, 0.0);

    // Robin BC: v_n = v0 - i*k*y_norm*phi  =>  dphi/dr + i*k*y_norm*phi = v0
    let bcs = vec![
        BoundaryCondition::Admittance {
            velocity: v0,
            normalized_admittance: y_norm,
        };
        mesh.elements.len()
    ];
    let sol =
        solve_frequency_cpu(&mesh, &bcs, &IncidentField::default(), medium, freq, false).unwrap();
    let eval_pts = vec![Vec3::new(1.0, 0.0, 0.0)];
    let p_num =
        evaluate_field_pressures(&mesh, &sol, &IncidentField::default(), &eval_pts, medium)[0];

    let r = 1.0;
    let c_coeff = v0 * eff_r * eff_r * Complex64::from_polar(1.0, -k * eff_r)
        / (Complex64::new(-1.0, k * eff_r) + Complex64::new(0.0, k * eff_r) * y_norm);
    let p_ana = Complex64::new(0.0, medium.pressure_factor(freq))
        * c_coeff
        * Complex64::from_polar(1.0, k * r)
        / r;
    let rel_err = (p_num - p_ana).norm() / p_ana.norm();
    assert!(rel_err < 0.02, "num={p_num} ana={p_ana} rel_err={rel_err}");
}

#[test]
fn point_source_reciprocity_holds() {
    let mesh = generate_sphere_mesh(0.09, 2).unwrap();
    let medium = AcousticMedium::default();
    let freq = 1200.0;
    let bcs_rigid = vec![BoundaryCondition::RIGID; mesh.elements.len()];
    let p_ext = Vec3::new(0.6, 0.2, -0.1);
    let src_idx = 0usize;
    let v0 = Complex64::new(0.1, 0.0);

    let inc = IncidentField {
        plane_waves: Vec::new(),
        point_sources: vec![PointSource {
            position: p_ext,
            amplitude: Complex64::new(1.0, 0.0),
        }],
    };
    let sol_inc = solve_frequency_cpu(&mesh, &bcs_rigid, &inc, medium, freq, false).unwrap();
    let p_at_el_from_point =
        sol_inc.potential[src_idx] * Complex64::new(0.0, medium.pressure_factor(freq));

    let mut bcs_vib = vec![BoundaryCondition::RIGID; mesh.elements.len()];
    bcs_vib[src_idx] = BoundaryCondition::Velocity(v0);
    let sol_vib = solve_frequency_cpu(
        &mesh,
        &bcs_vib,
        &IncidentField::default(),
        medium,
        freq,
        false,
    )
    .unwrap();
    let p_at_ext_from_el =
        evaluate_field_pressures(&mesh, &sol_vib, &IncidentField::default(), &[p_ext], medium)[0];

    // Reciprocity: p_ext(from vibrating elem) / (-i*rho*omega * v0 * A_elem) == p_elem(from unit point source)
    let lhs = p_at_ext_from_el
        / (Complex64::new(0.0, -medium.pressure_factor(freq)) * v0 * mesh.elements[src_idx].area);
    let rel_err = (lhs - p_at_el_from_point).norm() / p_at_el_from_point.norm();
    assert!(
        rel_err < 0.02,
        "lhs={lhs} rhs={p_at_el_from_point} rel_err={rel_err}"
    );
}

#[test]
#[ignore]
fn reference_shtf_matches_numcalc() {
    let ref_root =
        Path::new("/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/tests/resources/SHTF");
    let proj = load_mesh2hrtf_project(ref_root).unwrap();
    assert_eq!(proj.mesh.elements.len(), 2412);
    assert_eq!(proj.sources.len(), 2);

    let eval_pts = &proj.eval_grids[0].points;
    let mut max_db_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;

    for step_idx in [0usize, 9, 29, 59] {
        let freq = proj.frequencies[step_idx];
        for (src_slot, src) in proj.sources.iter().enumerate() {
            let mut bcs = vec![BoundaryCondition::RIGID; proj.mesh.elements.len()];
            for &el_id in &src.element_indices {
                bcs[el_id] = BoundaryCondition::Velocity(src.velocity);
            }
            let sol = solve_frequency_cpu(
                &proj.mesh,
                &bcs,
                &IncidentField::default(),
                proj.medium,
                freq,
                false,
            )
            .unwrap();
            let p_ours = evaluate_field_pressures(
                &proj.mesh,
                &sol,
                &IncidentField::default(),
                eval_pts,
                proj.medium,
            );

            let ref_file = ref_root
                .join("NumCalc")
                .join(format!("source_{}", src_slot + 1))
                .join("be.out")
                .join(format!("be.{}", step_idx + 1))
                .join("pEvalGrid");
            let p_ref = load_numcalc_pevalgrid(&ref_file).unwrap();
            assert_eq!(p_ours.len(), p_ref.len());

            for (m, (&o, &r)) in p_ours.iter().zip(p_ref.iter()).enumerate() {
                let rel = (o - r).norm() / r.norm();
                let db = (20.0 * (o.norm() / r.norm()).log10()).abs();
                max_rel_err = max_rel_err.max(rel);
                max_db_err = max_db_err.max(db);
                assert!(
                    db < 0.01 && rel < 2e-3,
                    "step={} f={} src={} pt={}: ours={o} ref={r} db={db:.6} rel={rel:.6}",
                    step_idx + 1,
                    freq,
                    src_slot + 1,
                    m
                );
            }
        }
    }
    eprintln!(
        "SHTF verification passed: max_db_err={max_db_err:.6} dB, max_rel_err={max_rel_err:.6}"
    );
}

#[test]
#[ignore]
fn reference_example_ply_loads_cleanly() {
    let ply_path = Path::new(
        "/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/mesh2hrtf/Mesh2Input/Meshes/Data/example_head_max_f_16_kHz.ply",
    );
    let mut mesh = load_ply_mesh(ply_path, 0.001).unwrap();
    assert_eq!(mesh.vertices.len(), 8718);
    assert_eq!(mesh.elements.len(), 17432);
    let flipped = mesh.ensure_outward_normals();
    let stats = mesh.stats(343.18);
    assert!(stats.signed_volume > 0.0);
    assert!(stats.diameter > 0.15 && stats.diameter < 0.6);
    eprintln!(
        "Loaded example_head_max_f_16_kHz.ply: flipped={flipped}, diam={:.3}m, f_max_rec={:.0}Hz",
        stats.diameter, stats.max_recommended_freq
    );
}
