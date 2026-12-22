use hrtf_core::mesh::{load_mesh2hrtf_project, load_numcalc_pevalgrid};
use hrtf_core::types::{AcousticMedium, Vec3};
use hrtf_sofa::{
    compute_dtfs, compute_hrirs, default_causal_shift, reference_hrtfs, write_hrir_sofa,
    write_hrtf_sofa, DtfPhase, HrtfData, ReferenceMode, ReferenceSource,
};
use num_complex::Complex64;
use std::path::Path;

#[test]
fn roundtrip_sofa_hrtf_and_hrir_and_dtf() {
    let freqs: Vec<f64> = (1..=32).map(|k| k as f64 * 500.0).collect();
    let m_len = 4;
    let r_len = 2;
    let n_len = freqs.len();
    let medium = AcousticMedium::default();
    let src_pos = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
    ];
    let recv_pos = vec![Vec3::new(0.0, 0.085, 0.0), Vec3::new(0.0, -0.085, 0.0)];

    // Flat unit transfer function (impulse at sample n_shift)
    let raw = HrtfData {
        title: "Unit Impulse Test".into(),
        frequencies: freqs,
        source_positions_xyz: src_pos,
        receiver_positions_xyz: recv_pos,
        data: vec![Complex64::new(1.0, 0.0); m_len * r_len * n_len],
    };

    let fs = 2.0 * raw.frequencies[n_len - 1];
    let shift = default_causal_shift(fs, medium.speed_of_sound);
    let hrir = compute_hrirs(&raw, shift, None).unwrap();
    assert_eq!(hrir.num_samples, 64);

    for m in 0..m_len {
        for r in 0..r_len {
            for s in 0..hrir.num_samples {
                let expected = if s == shift { 1.0 } else { 0.0 };
                let got = hrir.ir[hrir.idx(m, r, s)];
                assert!((got - expected).abs() < 1e-12, "m={m} r={r} s={s}: {got}");
            }
        }
    }

    let dtf = compute_dtfs(&hrir, DtfPhase::Minimum).unwrap();
    assert_eq!(dtf.num_samples, hrir.num_samples);

    let tmp_dir = std::env::temp_dir().join(format!("gpu_hrtf_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let hrtf_path = tmp_dir.join("test_hrtf.sofa");
    let hrir_path = tmp_dir.join("test_hrir.sofa");

    write_hrtf_sofa(&hrtf_path, &raw).unwrap();
    write_hrir_sofa(&hrir_path, &hrir).unwrap();

    let nc_hrtf = netcdf::open(&hrtf_path).unwrap();
    assert_eq!(nc_hrtf.dimension("M").unwrap().len(), m_len);
    assert_eq!(nc_hrtf.dimension("R").unwrap().len(), r_len);
    assert_eq!(nc_hrtf.dimension("N").unwrap().len(), n_len);
    let real_vals: Vec<f64> = nc_hrtf
        .variable("Data.Real")
        .unwrap()
        .get_values(..)
        .unwrap();
    assert!((real_vals[0] - 1.0).abs() < 1e-12);

    let nc_hrir = netcdf::open(&hrir_path).unwrap();
    assert_eq!(nc_hrir.dimension("N").unwrap().len(), 64);
    let ir_vals: Vec<f64> = nc_hrir.variable("Data.IR").unwrap().get_values(..).unwrap();
    assert!((ir_vals[shift] - 1.0).abs() < 1e-12);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[ignore]
fn shtf_sofa_matches_mesh2hrtf_output_exact() {
    let ref_root =
        Path::new("/home/blghn/Documents/gpu-hrtf/reference/Mesh2HRTF/tests/resources/SHTF");
    let proj = load_mesh2hrtf_project(ref_root).unwrap();
    let m_len = proj.eval_grids[0].points.len();
    let r_len = proj.sources.len();
    let n_len = proj.frequencies.len();

    let mut data = vec![Complex64::new(0.0, 0.0); m_len * r_len * n_len];
    for r in 0..r_len {
        for n in 0..n_len {
            let p_file = ref_root
                .join("NumCalc")
                .join(format!("source_{}", r + 1))
                .join("be.out")
                .join(format!("be.{}", n + 1))
                .join("pEvalGrid");
            let vals = load_numcalc_pevalgrid(&p_file).unwrap();
            for m in 0..m_len {
                data[(m * r_len + r) * n_len + n] = vals[m];
            }
        }
    }

    let raw = HrtfData {
        title: proj.title.clone(),
        frequencies: proj.frequencies.clone(),
        source_positions_xyz: proj.eval_grids[0].points.clone(),
        receiver_positions_xyz: proj.sources.iter().map(|s| s.center).collect(),
        data,
    };

    let areas: Vec<f64> = proj.sources.iter().map(|s| s.area).collect();
    let hrtf = reference_hrtfs(
        &raw,
        &areas,
        proj.medium,
        ReferenceSource::VibratingEar { velocity: 0.1 },
        ReferenceMode::Min,
    )
    .unwrap();

    let fs = (2.0 * proj.frequencies[n_len - 1]).round();
    let n_shift = default_causal_shift(fs, proj.medium.speed_of_sound);
    let hrir = compute_hrirs(&hrtf, n_shift, None).unwrap();

    let ref_hrtf_file =
        netcdf::open(ref_root.join("Output2HRTF/HRTF_FourPointHorPlane_r100cm.sofa")).unwrap();
    let ref_re: Vec<f64> = ref_hrtf_file
        .variable("Data.Real")
        .unwrap()
        .get_values(..)
        .unwrap();
    let ref_im: Vec<f64> = ref_hrtf_file
        .variable("Data.Imag")
        .unwrap()
        .get_values(..)
        .unwrap();

    let mut max_hrtf_diff = 0.0_f64;
    for (i, c) in hrtf.data.iter().enumerate() {
        let diff = (c - Complex64::new(ref_re[i], ref_im[i])).norm();
        max_hrtf_diff = max_hrtf_diff.max(diff);
    }
    assert!(max_hrtf_diff < 1e-5, "max_hrtf_diff={max_hrtf_diff}");

    let ref_hrir_file =
        netcdf::open(ref_root.join("Output2HRTF/HRIR_FourPointHorPlane_r100cm.sofa")).unwrap();
    let ref_ir: Vec<f64> = ref_hrir_file
        .variable("Data.IR")
        .unwrap()
        .get_values(..)
        .unwrap();
    let mut max_hrir_diff = 0.0_f64;
    for (a, b) in hrir.ir.iter().zip(ref_ir.iter()) {
        max_hrir_diff = max_hrir_diff.max((a - b).abs());
    }
    assert!(max_hrir_diff < 1e-5, "max_hrir_diff={max_hrir_diff}");

    let tmp_dir = std::env::temp_dir().join(format!("gpu_hrtf_shtf_sofa_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_hrtf = tmp_dir.join("HRTF.sofa");
    let out_hrir = tmp_dir.join("HRIR.sofa");
    write_hrtf_sofa(&out_hrtf, &hrtf).unwrap();
    write_hrir_sofa(&out_hrir, &hrir).unwrap();

    let py_check = std::process::Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import ctypes, sys; \
             lib = ctypes.CDLL('libmysofa.so'); \
             lib.mysofa_open.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]; \
             lib.mysofa_open.restype = ctypes.c_void_p; \
             lib.mysofa_close.argtypes = [ctypes.c_void_p]; \
             fl = ctypes.c_int(0); err = ctypes.c_int(0); \
             h = lib.mysofa_open({:?}.encode(), ctypes.c_float({}), ctypes.byref(fl), ctypes.byref(err)); \
             assert h and err.value == 0 and fl.value == {}, f'mysofa err={{err.value}} fl={{fl.value}}'; \
             lib.mysofa_close(h)",
            out_hrir.to_str().unwrap(),
            fs,
            hrir.num_samples
        ))
        .status()
        .unwrap();
    assert!(py_check.success(), "libmysofa rejected generated HRIR.sofa");

    eprintln!(
        "SHTF SOFA + libmysofa parity verified: max_hrtf_diff={max_hrtf_diff:.3e}, max_hrir_diff={max_hrir_diff:.3e}"
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
