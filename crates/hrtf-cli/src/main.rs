mod config;

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use config::{load_manifest, parse_usize_list, parse_vec3, EarConfig, ManifestConfig};
use hrtf_core::grid::{
    generate_fibonacci_sphere, generate_frontal_plane, generate_horizontal_plane,
    generate_icosphere, generate_median_plane, load_csv_eval_grid, load_mesh2hrtf_eval_grid,
};
use hrtf_core::mesh::{
    load_material_csv, load_mesh2hrtf_project, load_obj_mesh, load_ply_mesh, load_stl_mesh,
};
use hrtf_core::types::{
    AcousticMedium, EvalGrid, IncidentField, MaterialCurve, Mesh, SourceSpec, Vec3,
};
use hrtf_gpu::{ComputeBackend, CpuBackend, PrecisionMode, VulkanBackend};
use hrtf_sofa::{
    compute_dtfs, compute_hrirs, default_causal_shift, reference_hrtfs, write_hrir_sofa,
    write_hrtf_sofa, DtfPhase, HrtfData, ReferenceMode, ReferenceSource,
};
use hrtf_solver::{
    evaluate_from_surface, run_simulation, SimulationOutput, SimulationProblem, SolverMethod,
    SolverOptions, SurfaceCache,
};
use num_complex::Complex64;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Auto,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PrecisionArg {
    Mixed,
    Fp64,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MethodArg {
    Auto,
    MatrixFree,
    Mlfmm,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ReferenceArg {
    Min,
    Mean,
    Max,
    All,
    None,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DtfArg {
    Min,
    Linear,
    Zero,
}

#[derive(Debug, Parser)]
#[command(
    name = "gpu-hrtf",
    version,
    about = "GPU-accelerated acoustic BEM HRTF/HRIR SOFA simulator"
)]
struct Cli {
    #[arg(long, help = "Print detected GPU/CPU compute device info and exit")]
    info: bool,

    #[arg(long, value_name = "FILE", help = "TOML or JSON simulation manifest")]
    config: Option<PathBuf>,

    #[arg(long, value_name = "DIR", help = "Mesh2HRTF project directory")]
    m2h_project: Option<PathBuf>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Shared head/ear mesh (.ply or .obj)"
    )]
    mesh: Option<PathBuf>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Left-ear graded mesh (.ply or .obj)"
    )]
    left_mesh: Option<PathBuf>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Right-ear graded mesh (.ply or .obj)"
    )]
    right_mesh: Option<PathBuf>,

    #[arg(long, help = "Mesh coordinate units: auto, m, cm, mm")]
    units: Option<String>,

    #[arg(long, help = "Left ear material name")]
    left_ear_material: Option<String>,

    #[arg(long, help = "Right ear material name")]
    right_ear_material: Option<String>,

    #[arg(
        long,
        value_name = "X,Y,Z",
        allow_hyphen_values = true,
        help = "Left ear 3D position in meters"
    )]
    left_ear_pos: Option<String>,

    #[arg(
        long,
        value_name = "X,Y,Z",
        allow_hyphen_values = true,
        help = "Right ear 3D position in meters"
    )]
    right_ear_pos: Option<String>,

    #[arg(
        long,
        value_name = "LIST",
        help = "Left ear triangle indices (e.g. 10,11 or 10-15)"
    )]
    left_ear_faces: Option<String>,

    #[arg(long, value_name = "LIST", help = "Right ear triangle indices")]
    right_ear_faces: Option<String>,

    #[arg(
        long,
        help = "Ear coordinate selection radius in meters [default: 0.004]"
    )]
    ear_radius: Option<f64>,

    #[arg(long, help = "Minimum frequency in Hz [default: 100]")]
    f_min: Option<f64>,

    #[arg(long, help = "Maximum frequency in Hz [default: 20000]")]
    f_max: Option<f64>,

    #[arg(long, help = "Frequency step in Hz [default: 100]")]
    f_step: Option<f64>,

    #[arg(
        long,
        help = "Target HRIR sample rate in Hz (sets FFT-aligned bins with --fft-size)"
    )]
    sample_rate: Option<f64>,

    #[arg(long, help = "FFT length for FFT-aligned frequency vector")]
    fft_size: Option<usize>,

    #[arg(
        long,
        help = "Evaluation grid: fibonacci:N, icosphere:S, horizontal:N, median:N, frontal:N, or path to Nodes.txt/.csv [default: fibonacci:1550]"
    )]
    grid: Option<String>,

    #[arg(
        long,
        help = "Evaluation sphere/circle radius in meters [default: 1.5]"
    )]
    radius: Option<f64>,

    #[arg(long, help = "Speed of sound in m/s [default: 343.18]")]
    speed_of_sound: Option<f64>,

    #[arg(long, help = "Air density in kg/m^3 [default: 1.1839]")]
    density: Option<f64>,

    #[arg(
        long,
        value_enum,
        help = "HRTF free-field referencing mode [default: min]"
    )]
    reference: Option<ReferenceArg>,

    #[arg(long, help = "Skip HRIR.sofa output")]
    no_hrir: bool,

    #[arg(long, help = "Override HRIR causal shift in samples")]
    causal_shift: Option<usize>,

    #[arg(long, value_enum, help = "Also compute DTF SOFA with given phase mode")]
    dtf: Option<DtfArg>,

    #[arg(long, help = "SOFA title and output filename stem")]
    title: Option<String>,

    #[arg(
        long,
        short = 'o',
        value_name = "DIR",
        help = "Output directory [default: .]"
    )]
    out_dir: Option<PathBuf>,

    #[arg(long, value_enum, help = "Compute backend [default: auto]")]
    backend: Option<BackendArg>,

    #[arg(
        long,
        value_enum,
        help = "Far-field compute precision [default: mixed]"
    )]
    precision: Option<PrecisionArg>,

    #[arg(long, value_enum, help = "Solver tier [default: auto]")]
    method: Option<MethodArg>,

    #[arg(long, help = "GMRES relative residual tolerance [default: 1e-6]")]
    tolerance: Option<f64>,

    #[arg(long, help = "Maximum GMRES iterations per frequency [default: 250]")]
    max_iters: Option<usize>,

    #[arg(long, help = "Disable warm-starting from previous frequency")]
    no_warm_start: bool,

    #[arg(
        long,
        value_name = "PATH",
        help = "Directory (or .ghs file) for automatic surface-pressure caching: loads cached BEM solution if valid, otherwise solves and saves"
    )]
    surface_cache: Option<PathBuf>,

    #[arg(
        long,
        value_name = "PATH",
        help = "Save solved BEM surface pressures to directory (or .ghs file) for fast re-evaluation on other distances/grids"
    )]
    save_surface: Option<PathBuf>,

    #[arg(
        long,
        value_name = "PATH",
        help = "Load previously saved BEM surface pressures from directory (or .ghs file) and evaluate only (skipping BEM solve)"
    )]
    load_surface: Option<PathBuf>,

    #[arg(long, short = 'q', help = "Suppress per-frequency progress lines")]
    quiet: bool,
}

#[derive(Debug, Clone)]
enum SurfaceCacheMode {
    None,
    Auto(PathBuf),
    Save(PathBuf),
    Load(PathBuf),
}

fn resolve_surface_path(base: &Path, ear_tag: &str, multi_ear: bool) -> PathBuf {
    if !multi_ear
        && (base.extension().and_then(|e| e.to_str()) == Some("ghs") || base.is_file())
    {
        return base.to_path_buf();
    }
    base.join(format!("{ear_tag}_surface.ghs"))
}

fn execute_with_surface_cache(
    backend: &mut dyn ComputeBackend,
    problem: &SimulationProblem,
    mut opts: SolverOptions,
    cache_mode: &SurfaceCacheMode,
    ear_tag: &str,
    progress_prefix: Option<&str>,
    multi_ear: bool,
    quiet: bool,
) -> Result<SimulationOutput> {
    let max_iters = opts.max_iters;
    let tol = opts.tolerance;
    let mut unconverged_count = 0usize;
    let mut max_unconverged_res = 0.0_f64;
    let mut log_progress = |step: usize, total: usize, t: &hrtf_solver::FrequencyTelemetry, cached: bool| {
        if !cached {
            for (r_idx, (&iters, &res)) in t.iterations.iter().zip(&t.rel_residuals).enumerate() {
                if iters >= max_iters || res > tol * 1.05 || !res.is_finite() {
                    unconverged_count += 1;
                    if res > max_unconverged_res {
                        max_unconverged_res = res;
                    }
                    let lbl = progress_prefix.unwrap_or(ear_tag);
                    eprintln!(
                        "  WARNING [{lbl} {step:3}/{total}] f={:7.1} Hz rhs={r_idx} did NOT converge: iters={iters}/{max_iters}, rel_res={res:.3e} (tol={tol:.1e})",
                        t.frequency
                    );
                }
            }
        }
        if quiet {
            return;
        }
        let tier = if cached {
            "Cache"
        } else if t.used_mlfmm {
            "ML-FMM"
        } else {
            "Tier1"
        };
        if let Some(lbl) = progress_prefix {
            println!(
                "  [{lbl} {step:3}/{total}] f={:7.1} Hz | {tier:6} | asm={:6.1}ms solve={:7.1}ms eval={:5.1}ms | iters={:?}",
                t.frequency, t.assemble_ms, t.solve_ms, t.eval_ms, t.iterations
            );
        } else {
            println!(
                "  [{step:3}/{total}] f={:7.1} Hz | {tier:6} | asm={:6.1}ms solve={:7.1}ms eval={:5.1}ms | iters={:?}",
                t.frequency, t.assemble_ms, t.solve_ms, t.eval_ms, t.iterations
            );
        }
    };

    let tag_display = progress_prefix.unwrap_or(ear_tag);

    match cache_mode {
        SurfaceCacheMode::Load(base) => {
            let path = resolve_surface_path(base, ear_tag, multi_ear);
            let cache = SurfaceCache::load_from_path(&path).with_context(|| {
                format!("Failed to load surface cache for {tag_display} from {}", path.display())
            })?;
            println!(
                "  [{tag_display}] Loaded surface cache {} (eval-only, skipping BEM solve)",
                path.display()
            );
            let out = evaluate_from_surface(backend, problem, &cache, opts, |step, total, t| {
                log_progress(step, total, t, true);
            })?;
            return Ok(out);
        }
        SurfaceCacheMode::Auto(base) => {
            let path = resolve_surface_path(base, ear_tag, multi_ear);
            if path.is_file() {
                match SurfaceCache::load_from_path(&path) {
                    Ok(cache) => match cache.match_problem(problem) {
                        Ok(_) => {
                            println!(
                                "  [{tag_display}] Surface cache hit: {} (eval-only, skipping BEM solve)",
                                path.display()
                            );
                            let out = evaluate_from_surface(
                                backend,
                                problem,
                                &cache,
                                opts,
                                |step, total, t| log_progress(step, total, t, true),
                            )?;
                            return Ok(out);
                        }
                        Err(reason) => {
                            eprintln!(
                                "  [{tag_display}] Surface cache {} incompatible ({reason}); re-solving",
                                path.display()
                            );
                        }
                    },
                    Err(e) => {
                        eprintln!(
                            "  [{tag_display}] Surface cache {} unreadable ({e}); re-solving",
                            path.display()
                        );
                    }
                }
            }
            opts.capture_surface = true;
            let out = run_simulation(backend, problem, opts, |step, total, t| {
                log_progress(step, total, t, false);
            })?;
            if let Some(ref cache) = out.surface_cache {
                let bytes = cache.save_to_path(&path)?;
                println!(
                    "  [{tag_display}] Saved surface cache {} ({:.1} MiB)",
                    path.display(),
                    bytes as f64 / (1024.0 * 1024.0)
                );
            }
            return Ok(out);
        }
        SurfaceCacheMode::Save(base) => {
            let path = resolve_surface_path(base, ear_tag, multi_ear);
            opts.capture_surface = true;
            let out = run_simulation(backend, problem, opts, |step, total, t| {
                log_progress(step, total, t, false);
            })?;
            if let Some(ref cache) = out.surface_cache {
                let bytes = cache.save_to_path(&path)?;
                println!(
                    "  [{tag_display}] Saved surface cache {} ({:.1} MiB)",
                    path.display(),
                    bytes as f64 / (1024.0 * 1024.0)
                );
            }
            return Ok(out);
        }
        SurfaceCacheMode::None => {}
    }

    let out = run_simulation(backend, problem, opts, |step, total, t| {
        log_progress(step, total, t, false);
    })?;
    Ok(out)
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

fn create_backend(arg: BackendArg) -> Result<Box<dyn ComputeBackend>> {
    match arg {
        BackendArg::Auto => Ok(hrtf_gpu::create_best_backend()),
        BackendArg::Vulkan => {
            let vk = VulkanBackend::new().context("Failed to initialize Vulkan compute backend")?;
            Ok(Box::new(vk))
        }
        BackendArg::Cpu => Ok(Box::new(CpuBackend::new())),
    }
}

fn load_mesh_with_units(path: &Path, units: &str) -> Result<Mesh> {
    let explicit_scale = match units.to_ascii_lowercase().as_str() {
        "m" | "meters" => Some(1.0),
        "cm" | "centimeters" => Some(0.01),
        "mm" | "millimeters" => Some(0.001),
        "auto" => None,
        other => bail!("Unknown units '{other}' (expected auto, m, cm, mm)"),
    };

    let scale = explicit_scale.unwrap_or(1.0);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut mesh = match ext.as_str() {
        "ply" => load_ply_mesh(path, scale),
        "obj" => load_obj_mesh(path, scale),
        "stl" => load_stl_mesh(path, scale),
        _ => bail!(
            "Unsupported mesh format '{}' (expected .ply, .obj, or .stl)",
            path.display()
        ),
    }
    .with_context(|| format!("Failed to load mesh {}", path.display()))?;

    if explicit_scale.is_none() {
        let stats = mesh.stats(AcousticMedium::default().speed_of_sound);
        if stats.diameter > 2.0 {
            let inferred = if stats.diameter > 20.0 { 0.001 } else { 0.01 };
            eprintln!(
                "Warning: mesh bounding diameter is {:.2} raw units; auto-scaling by {} to meters (pass --units to override)",
                stats.diameter, inferred
            );
            mesh = match ext.as_str() {
                "ply" => load_ply_mesh(path, inferred)?,
                "obj" => load_obj_mesh(path, inferred)?,
                "stl" => load_stl_mesh(path, inferred)?,
                _ => unreachable!(),
            };
        }
    }

    if mesh.ensure_outward_normals() {
        eprintln!(
            "Note: flipped inward-facing triangle winding on {}",
            path.display()
        );
    }

    Ok(mesh)
}

fn select_ear_source(
    mesh: &Mesh,
    label: &str,
    cfg: &EarConfig,
    default_radius: f64,
    default_mat_hints: &[&str],
) -> Result<Option<SourceSpec>> {
    let vel = Complex64::new(cfg.velocity.unwrap_or(0.1), 0.0);

    if let Some(ref faces) = cfg.faces {
        return Ok(Some(
            mesh.source_spec_from_elements(label, faces.clone(), vel)
                .with_context(|| format!("Invalid face selection for {label}"))?,
        ));
    }

    if let Some(ref mat) = cfg.material {
        let els = mesh.select_elements_by_material(mat);
        if els.is_empty() {
            bail!(
                "Material '{mat}' not found for {label} (available: {:?})",
                mesh.material_names
            );
        }
        return Ok(Some(mesh.source_spec_from_elements(label, els, vel)?));
    }

    if let Some([x, y, z]) = cfg.pos {
        let radius = cfg.radius.unwrap_or(default_radius);
        let mut els = mesh.select_elements_near_point(Vec3::new(x, y, z), radius);
        if els.is_empty() {
            let nearest = mesh
                .elements
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.centroid - Vec3::new(x, y, z)).norm_sq();
                    let db = (b.centroid - Vec3::new(x, y, z)).norm_sq();
                    da.total_cmp(&db)
                })
                .map(|(i, _)| i)
                .context("Mesh has no elements")?;
            eprintln!(
                "Warning: no elements within {:.4} m of ({x},{y},{z}) for {label}; using nearest triangle {nearest}",
                radius
            );
            els.push(nearest);
        }
        return Ok(Some(mesh.source_spec_from_elements(label, els, vel)?));
    }

    for &hint in default_mat_hints {
        let els = mesh.select_elements_by_material(hint);
        if !els.is_empty() {
            return Ok(Some(mesh.source_spec_from_elements(label, els, vel)?));
        }
    }

    Ok(None)
}

fn build_eval_grid(spec: &str, radius: f64) -> Result<EvalGrid> {
    if let Some((kind, param)) = spec.split_once(':') {
        match kind.to_ascii_lowercase().as_str() {
            "fibonacci" | "fib" => {
                let n: usize = param.parse().context("Invalid fibonacci point count")?;
                return Ok(generate_fibonacci_sphere(n, radius));
            }
            "icosphere" | "ico" => {
                let sub: u32 = param.parse().context("Invalid icosphere subdivisions")?;
                return Ok(generate_icosphere(sub, radius));
            }
            "horizontal" | "hor" => {
                let n: usize = param.parse().context("Invalid horizontal point count")?;
                return Ok(generate_horizontal_plane(n, radius));
            }
            "median" | "med" => {
                let n: usize = param.parse().context("Invalid median point count")?;
                return Ok(generate_median_plane(n, radius));
            }
            "frontal" | "front" => {
                let n: usize = param.parse().context("Invalid frontal point count")?;
                return Ok(generate_frontal_plane(n, radius));
            }
            "csv-sph" => {
                return Ok(load_csv_eval_grid(Path::new(param), true)?);
            }
            "csv-xyz" => {
                return Ok(load_csv_eval_grid(Path::new(param), false)?);
            }
            _ => {}
        }
    }

    let path = Path::new(spec);
    if path.is_dir() {
        return Ok(load_mesh2hrtf_eval_grid(path, None)?);
    }
    if path.is_file() {
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("Nodes.txt"))
        {
            return Ok(load_mesh2hrtf_eval_grid(path, None)?);
        }
        return Ok(load_csv_eval_grid(path, false)?);
    }

    bail!("Unknown evaluation grid spec '{spec}'");
}

fn build_frequencies(
    f_min: f64,
    f_max: f64,
    f_step: f64,
    sample_rate: Option<f64>,
    fft_size: Option<usize>,
) -> Result<Vec<f64>> {
    if let (Some(fs), Some(n_fft)) = (sample_rate, fft_size) {
        if fs <= 0.0 || n_fft < 4 {
            bail!("Invalid sample_rate={fs} or fft_size={n_fft}");
        }
        let df = fs / (n_fft as f64);
        let max_bin = ((f_max.min(0.5 * fs)) / df).floor() as usize;
        let min_bin = (f_min / df).ceil().max(1.0) as usize;
        if min_bin > max_bin {
            bail!("Empty FFT frequency range [{f_min}, {f_max}] for fs={fs}, n_fft={n_fft}");
        }
        return Ok((min_bin..=max_bin).map(|b| (b as f64) * df).collect());
    }

    if f_min <= 0.0 || f_max < f_min || f_step <= 0.0 {
        bail!("Invalid frequency range f_min={f_min}, f_max={f_max}, f_step={f_step}");
    }
    let mut freqs = Vec::new();
    let mut k = 0usize;
    loop {
        let f = f_min + (k as f64) * f_step;
        if f > f_max + 1e-6 * f_step {
            break;
        }
        freqs.push(f);
        k += 1;
    }
    if freqs.is_empty() {
        bail!("Empty frequency vector");
    }
    Ok(freqs)
}

fn resolve_material_curves(
    mesh: &Mesh,
    assignments: &[config::MaterialAssignment],
) -> Result<Vec<(usize, usize, MaterialCurve)>> {
    let mut curves = Vec::new();
    for asgn in assignments {
        let curve = load_material_csv(&asgn.curve_csv)
            .with_context(|| format!("Failed to load material CSV {}", asgn.curve_csv.display()))?;
        let els = mesh.select_elements_by_material(&asgn.material);
        if els.is_empty() {
            bail!("Material '{}' not found in mesh", asgn.material);
        }
        let mut start = els[0];
        let mut prev = els[0];
        for &idx in &els[1..] {
            if idx == prev + 1 {
                prev = idx;
            } else {
                curves.push((start, prev, curve.clone()));
                start = idx;
                prev = idx;
            }
        }
        curves.push((start, prev, curve));
    }
    Ok(curves)
}

fn print_mesh_diagnostics(label: &str, mesh: &Mesh, medium: AcousticMedium, f_max: f64) {
    let stats = mesh.stats(medium.speed_of_sound);
    println!(
        "{label}: {} vertices, {} triangles, diam={:.3} m, edge=[{:.2}, {:.2}, {:.2}] mm, lambda/6 f_max={:.0} Hz",
        stats.num_vertices,
        stats.num_elements,
        stats.diameter,
        stats.min_edge * 1e3,
        stats.avg_edge * 1e3,
        stats.max_edge * 1e3,
        stats.max_recommended_freq
    );
    if f_max > stats.max_recommended_freq * 1.05 {
        eprintln!(
            "Warning: requested f_max ({f_max:.0} Hz) exceeds lambda/6 resolution limit ({:.0} Hz) for {label}",
            stats.max_recommended_freq
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn write_outputs(
    out_dir: &Path,
    stem: &str,
    eval_grid: &EvalGrid,
    frequencies: &[f64],
    raw_pressures: &[Complex64],
    sources: &[SourceSpec],
    medium: AcousticMedium,
    ref_mode: Option<ReferenceMode>,
    write_hrir: bool,
    causal_shift: Option<usize>,
    dtf_phase: Option<DtfPhase>,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("Failed to create output directory {}", out_dir.display()))?;

    let raw_hrtf = HrtfData {
        title: stem.to_string(),
        frequencies: frequencies.to_vec(),
        source_positions_xyz: eval_grid.points.clone(),
        receiver_positions_xyz: sources.iter().map(|s| s.center).collect(),
        data: raw_pressures.to_vec(),
    };

    let hrtf = if let Some(mode) = ref_mode {
        let areas: Vec<f64> = sources.iter().map(|s| s.area).collect();
        let vel = sources.first().map(|s| s.velocity.re).unwrap_or(0.1);
        reference_hrtfs(
            &raw_hrtf,
            &areas,
            medium,
            ReferenceSource::VibratingEar { velocity: vel },
            mode,
        )?
    } else {
        raw_hrtf
    };

    let hrtf_path = out_dir.join(format!("{stem}_HRTF.sofa"));
    write_hrtf_sofa(&hrtf_path, &hrtf)?;
    println!("Wrote {}", hrtf_path.display());

    if write_hrir || dtf_phase.is_some() {
        let fs_est = (2.0 * frequencies[frequencies.len() - 1]).round();
        let shift =
            causal_shift.unwrap_or_else(|| default_causal_shift(fs_est, medium.speed_of_sound));
        let hrir = compute_hrirs(&hrtf, shift, None)?;
        if write_hrir {
            let hrir_path = out_dir.join(format!("{stem}_HRIR.sofa"));
            write_hrir_sofa(&hrir_path, &hrir)?;
            println!(
                "Wrote {} (fs={:.0} Hz, N={}, shift={})",
                hrir_path.display(),
                hrir.sampling_rate,
                hrir.num_samples,
                shift
            );
        }

        if let Some(phase) = dtf_phase {
            let mut dtf = compute_dtfs(&hrir, phase)?;
            dtf.title = format!("{stem} DTF");
            let dtf_path = out_dir.join(format!("{stem}_DTF.sofa"));
            write_hrir_sofa(&dtf_path, &dtf)?;
            println!("Wrote {}", dtf_path.display());
        }
    }

    Ok(())
}

fn parse_backend_str(s: &str) -> Result<BackendArg> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendArg::Auto),
        "vulkan" | "gpu" => Ok(BackendArg::Vulkan),
        "cpu" => Ok(BackendArg::Cpu),
        other => bail!("Unknown backend '{other}'"),
    }
}

fn parse_precision_str(s: &str) -> Result<PrecisionArg> {
    match s.to_ascii_lowercase().as_str() {
        "mixed" | "f32" => Ok(PrecisionArg::Mixed),
        "fp64" | "f64" | "double" => Ok(PrecisionArg::Fp64),
        other => bail!("Unknown precision '{other}'"),
    }
}

fn parse_method_str(s: &str) -> Result<MethodArg> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(MethodArg::Auto),
        "matrix-free" | "tier1" => Ok(MethodArg::MatrixFree),
        "mlfmm" | "fmm" | "tier2" => Ok(MethodArg::Mlfmm),
        other => bail!("Unknown method '{other}'"),
    }
}

fn parse_reference_str(s: &str) -> Result<ReferenceArg> {
    match s.to_ascii_lowercase().as_str() {
        "min" => Ok(ReferenceArg::Min),
        "mean" => Ok(ReferenceArg::Mean),
        "max" => Ok(ReferenceArg::Max),
        "all" => Ok(ReferenceArg::All),
        "none" => Ok(ReferenceArg::None),
        other => bail!("Unknown reference mode '{other}'"),
    }
}

fn parse_dtf_str(s: &str) -> Result<DtfArg> {
    match s.to_ascii_lowercase().as_str() {
        "min" | "minimum" => Ok(DtfArg::Min),
        "linear" => Ok(DtfArg::Linear),
        "zero" => Ok(DtfArg::Zero),
        other => bail!("Unknown DTF phase '{other}'"),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let manifest = if let Some(ref cfg_path) = cli.config {
        load_manifest(cfg_path)?
    } else {
        ManifestConfig::default()
    };

    let backend_arg = match (cli.backend, manifest.backend.as_deref()) {
        (Some(b), _) => b,
        (None, Some(s)) => parse_backend_str(s)?,
        (None, None) => BackendArg::Auto,
    };

    let mut backend = create_backend(backend_arg)?;
    let dev = backend.info().clone();

    if cli.info {
        println!(
            "gpu-hrtf {} | device: {} | GPU: {} | UMA: {} | VRAM: {:.2} GiB | FP64: {} | subgroup: {} | SOFA {}",
            env!("CARGO_PKG_VERSION"),
            dev.name,
            dev.is_gpu,
            dev.unified_memory,
            dev.device_local_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            dev.fp64_supported,
            dev.subgroup_size,
            hrtf_sofa::sofa_conventions_version()
        );
        return Ok(());
    }

    let precision = match (cli.precision, manifest.precision.as_deref()) {
        (Some(p), _) => p,
        (None, Some(s)) => parse_precision_str(s)?,
        (None, None) => PrecisionArg::Mixed,
    };
    let method = match (cli.method, manifest.method.as_deref()) {
        (Some(m), _) => m,
        (None, Some(s)) => parse_method_str(s)?,
        (None, None) => MethodArg::Auto,
    };
    let ref_arg = match (cli.reference, manifest.reference.as_deref()) {
        (Some(r), _) => r,
        (None, Some(s)) => parse_reference_str(s)?,
        (None, None) => ReferenceArg::Min,
    };
    let ref_mode = match ref_arg {
        ReferenceArg::Min => Some(ReferenceMode::Min),
        ReferenceArg::Mean => Some(ReferenceMode::Mean),
        ReferenceArg::Max => Some(ReferenceMode::Max),
        ReferenceArg::All => Some(ReferenceMode::All),
        ReferenceArg::None => None,
    };
    let dtf_phase = match (cli.dtf, manifest.dtf.as_deref()) {
        (Some(d), _) => Some(d),
        (None, Some(s)) => Some(parse_dtf_str(s)?),
        (None, None) => None,
    }
    .map(|d| match d {
        DtfArg::Min => DtfPhase::Minimum,
        DtfArg::Linear => DtfPhase::Linear,
        DtfArg::Zero => DtfPhase::Zero,
    });

    let solver_opts = SolverOptions {
        precision: match precision {
            PrecisionArg::Mixed => PrecisionMode::Mixed,
            PrecisionArg::Fp64 => PrecisionMode::Fp64,
        },
        method: match method {
            MethodArg::Auto => SolverMethod::Auto,
            MethodArg::MatrixFree => SolverMethod::MatrixFree,
            MethodArg::Mlfmm => SolverMethod::Mlfmm,
        },
        tolerance: cli.tolerance.or(manifest.tolerance).unwrap_or(1e-6),
        max_iters: cli.max_iters.or(manifest.max_iters).unwrap_or(250),
        warm_start: if cli.no_warm_start {
            false
        } else {
            manifest.warm_start.unwrap_or(true)
        },
        ..Default::default()
    };

    let out_dir = cli
        .out_dir
        .or(manifest.out_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let write_hrir = !cli.no_hrir && manifest.compute_hrir.unwrap_or(true);
    let causal_shift = cli.causal_shift.or(manifest.causal_shift);
    let quiet = cli.quiet;

    let cache_flag_count = usize::from(cli.surface_cache.is_some())
        + usize::from(cli.save_surface.is_some())
        + usize::from(cli.load_surface.is_some());
    if cache_flag_count > 1 {
        bail!("Specify at most one of --surface-cache, --save-surface, or --load-surface");
    }
    let surface_cache_mode = if let Some(p) = cli.surface_cache {
        SurfaceCacheMode::Auto(p)
    } else if let Some(p) = cli.save_surface {
        SurfaceCacheMode::Save(p)
    } else if let Some(p) = cli.load_surface {
        SurfaceCacheMode::Load(p)
    } else {
        SurfaceCacheMode::None
    };

    println!(
        "Device: {} (UMA={}, VRAM={:.2} GiB) | precision={:?} | method={:?}",
        dev.name,
        dev.unified_memory,
        dev.device_local_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        solver_opts.precision,
        solver_opts.method
    );

    let t_total = Instant::now();

    if let Some(m2h_dir) = cli.m2h_project.or(manifest.m2h_project) {
        let proj = load_mesh2hrtf_project(&m2h_dir)
            .with_context(|| format!("Failed to load Mesh2HRTF project {}", m2h_dir.display()))?;
        let f_max = proj.frequencies.iter().copied().fold(0.0_f64, f64::max);
        print_mesh_diagnostics("Mesh2HRTF mesh", &proj.mesh, proj.medium, f_max);
        println!(
            "Project '{}': {} frequencies ({:.1}..{:.1} Hz), {} sources, {} eval grid(s)",
            proj.title,
            proj.frequencies.len(),
            proj.frequencies.first().copied().unwrap_or(0.0),
            proj.frequencies.last().copied().unwrap_or(0.0),
            proj.sources.len(),
            proj.eval_grids.len()
        );

        let all_pts: Vec<Vec3> = proj
            .eval_grids
            .iter()
            .flat_map(|g| g.points.iter().copied())
            .collect();

        let problem = SimulationProblem {
            mesh: proj.mesh,
            eval_points: all_pts,
            medium: proj.medium,
            frequencies: proj.frequencies.clone(),
            sources: proj.sources.clone(),
            incident: IncidentField::default(),
            material_curves: proj.material_curves,
        };

        let out = execute_with_surface_cache(
            backend.as_mut(),
            &problem,
            solver_opts,
            &surface_cache_mode,
            "m2h",
            None,
            false,
            quiet,
        )?;

        let num_rhs = proj.sources.len().max(1);
        let n_freq = proj.frequencies.len();
        let mut pt_offset = 0usize;
        for grid in &proj.eval_grids {
            let m_len = grid.points.len();
            let slice_start = pt_offset * num_rhs * n_freq;
            let slice_end = (pt_offset + m_len) * num_rhs * n_freq;
            let stem = cli
                .title
                .as_deref()
                .map(|t| format!("{t}_{}", grid.name))
                .unwrap_or_else(|| grid.name.clone());
            write_outputs(
                &out_dir,
                &stem,
                grid,
                &proj.frequencies,
                &out.pressures[slice_start..slice_end],
                &proj.sources,
                proj.medium,
                if proj.reference { ref_mode } else { None },
                write_hrir,
                causal_shift,
                dtf_phase,
            )?;
            pt_offset += m_len;
        }

        let elapsed = t_total.elapsed().as_secs_f64();
        println!(
            "Done in {elapsed:.2}s ({:.1} ms/freq) | peak VRAM: {:.1} MiB | peak RSS: {:.1} MiB",
            elapsed * 1e3 / (n_freq as f64),
            backend.vram_peak_bytes() as f64 / (1024.0 * 1024.0),
            peak_rss_mb()
        );
        return Ok(());
    }

    let units = cli
        .units
        .or(manifest.units)
        .unwrap_or_else(|| "auto".into());
    let medium = AcousticMedium {
        speed_of_sound: cli
            .speed_of_sound
            .or(manifest.speed_of_sound)
            .unwrap_or(AcousticMedium::default().speed_of_sound),
        density: cli
            .density
            .or(manifest.density)
            .unwrap_or(AcousticMedium::default().density),
    };
    let f_min = cli.f_min.or(manifest.f_min).unwrap_or(100.0);
    let f_max = cli.f_max.or(manifest.f_max).unwrap_or(20_000.0);
    let f_step = cli.f_step.or(manifest.f_step).unwrap_or(100.0);
    let frequencies = build_frequencies(
        f_min,
        f_max,
        f_step,
        cli.sample_rate.or(manifest.sample_rate),
        cli.fft_size.or(manifest.fft_size),
    )?;
    let grid_spec = cli
        .grid
        .or(manifest.grid)
        .unwrap_or_else(|| "fibonacci:1550".into());
    let radius = cli.radius.or(manifest.radius).unwrap_or(1.5);
    let eval_grid = build_eval_grid(&grid_spec, radius)?;
    let default_ear_radius = cli.ear_radius.unwrap_or(0.004);

    let mut left_cfg = manifest.left_ear.unwrap_or_default();
    if let Some(m) = cli.left_ear_material {
        left_cfg.material = Some(m);
    }
    if let Some(p) = cli.left_ear_pos {
        left_cfg.pos = Some(parse_vec3(&p)?);
    }
    if let Some(f) = cli.left_ear_faces {
        left_cfg.faces = Some(parse_usize_list(&f)?);
    }
    if cli.ear_radius.is_some() {
        left_cfg.radius = cli.ear_radius;
    }

    let mut right_cfg = manifest.right_ear.unwrap_or_default();
    if let Some(m) = cli.right_ear_material {
        right_cfg.material = Some(m);
    }
    if let Some(p) = cli.right_ear_pos {
        right_cfg.pos = Some(parse_vec3(&p)?);
    }
    if let Some(f) = cli.right_ear_faces {
        right_cfg.faces = Some(parse_usize_list(&f)?);
    }
    if cli.ear_radius.is_some() {
        right_cfg.radius = cli.ear_radius;
    }

    let mat_assignments = manifest.materials.unwrap_or_default();
    let title = cli
        .title
        .or(manifest.title)
        .unwrap_or_else(|| "HRTF".into());

    let shared_mesh = cli.mesh.or(manifest.mesh);
    let left_mesh_path = cli.left_mesh.or(manifest.left_mesh);
    let right_mesh_path = cli.right_mesh.or(manifest.right_mesh);

    if let Some(mesh_path) = shared_mesh {
        let mesh = load_mesh_with_units(&mesh_path, &units)?;
        print_mesh_diagnostics("Shared mesh", &mesh, medium, *frequencies.last().unwrap());

        let left_src = select_ear_source(
            &mesh,
            "Left ear",
            &left_cfg,
            default_ear_radius,
            &["Left ear", "left_ear", "left"],
        )?;
        let right_src = select_ear_source(
            &mesh,
            "Right ear",
            &right_cfg,
            default_ear_radius,
            &["Right ear", "right_ear", "right"],
        )?;

        let mut sources = Vec::new();
        if let Some(s) = left_src {
            println!(
                "  Left ear:  {} tris, area={:.2} mm^2, center=({:.4}, {:.4}, {:.4})",
                s.element_indices.len(),
                s.area * 1e6,
                s.center.x,
                s.center.y,
                s.center.z
            );
            sources.push(s);
        }
        if let Some(s) = right_src {
            println!(
                "  Right ear: {} tris, area={:.2} mm^2, center=({:.4}, {:.4}, {:.4})",
                s.element_indices.len(),
                s.area * 1e6,
                s.center.x,
                s.center.y,
                s.center.z
            );
            sources.push(s);
        }
        if sources.is_empty() {
            bail!("No ear source selected; pass --left-ear-pos/--right-ear-pos, --left-ear-material/--right-ear-material, or --left-ear-faces/--right-ear-faces");
        }

        let curves = resolve_material_curves(&mesh, &mat_assignments)?;
        println!(
            "Simulating {} frequencies ({:.1}..{:.1} Hz), {} eval points ({})",
            frequencies.len(),
            frequencies[0],
            *frequencies.last().unwrap(),
            eval_grid.points.len(),
            eval_grid.name
        );

        let problem = SimulationProblem {
            mesh,
            eval_points: eval_grid.points.clone(),
            medium,
            frequencies: frequencies.clone(),
            sources: sources.clone(),
            incident: IncidentField::default(),
            material_curves: curves,
        };

        let out = execute_with_surface_cache(
            backend.as_mut(),
            &problem,
            solver_opts,
            &surface_cache_mode,
            "shared",
            None,
            false,
            quiet,
        )?;

        write_outputs(
            &out_dir,
            &title,
            &eval_grid,
            &frequencies,
            &out.pressures,
            &sources,
            medium,
            ref_mode,
            write_hrir,
            causal_shift,
            dtf_phase,
        )?;
    } else if left_mesh_path.is_some() || right_mesh_path.is_some() {
        let mut ear_runs: Vec<(String, PathBuf, EarConfig, &[&str])> = Vec::new();
        if let Some(lp) = left_mesh_path {
            ear_runs.push((
                "Left ear".into(),
                lp,
                left_cfg,
                &["Left ear", "left_ear", "left"],
            ));
        }
        if let Some(rp) = right_mesh_path {
            ear_runs.push((
                "Right ear".into(),
                rp,
                right_cfg,
                &["Right ear", "right_ear", "right"],
            ));
        }

        let n_eval = eval_grid.points.len();
        let n_freq = frequencies.len();
        let n_ears = ear_runs.len();
        let mut combined = vec![Complex64::new(0.0, 0.0); n_eval * n_ears * n_freq];
        let mut sources = Vec::with_capacity(n_ears);

        for (ear_idx, (label, path, cfg, hints)) in ear_runs.into_iter().enumerate() {
            let mesh = load_mesh_with_units(&path, &units)?;
            print_mesh_diagnostics(&label, &mesh, medium, *frequencies.last().unwrap());
            let src = select_ear_source(&mesh, &label, &cfg, default_ear_radius, hints)?
                .with_context(|| format!("No ear source selected for {label}"))?;
            println!(
                "  {label}: {} tris, area={:.2} mm^2, center=({:.4}, {:.4}, {:.4})",
                src.element_indices.len(),
                src.area * 1e6,
                src.center.x,
                src.center.y,
                src.center.z
            );
            let curves = resolve_material_curves(&mesh, &mat_assignments)?;
            let problem = SimulationProblem {
                mesh,
                eval_points: eval_grid.points.clone(),
                medium,
                frequencies: frequencies.clone(),
                sources: vec![src.clone()],
                incident: IncidentField::default(),
                material_curves: curves,
            };

            let ear_tag = if label.starts_with("Left") {
                "left"
            } else {
                "right"
            };
            let out = execute_with_surface_cache(
                backend.as_mut(),
                &problem,
                solver_opts,
                &surface_cache_mode,
                ear_tag,
                Some(&label),
                n_ears > 1,
                quiet,
            )?;

            for m in 0..n_eval {
                for fi in 0..n_freq {
                    combined[(m * n_ears + ear_idx) * n_freq + fi] = out.pressures[m * n_freq + fi];
                }
            }
            sources.push(src);
        }

        write_outputs(
            &out_dir,
            &title,
            &eval_grid,
            &frequencies,
            &combined,
            &sources,
            medium,
            ref_mode,
            write_hrir,
            causal_shift,
            dtf_phase,
        )?;
    } else {
        bail!("Specify --mesh, --left-mesh/--right-mesh, --m2h-project, --config, or --info");
    }

    let elapsed = t_total.elapsed().as_secs_f64();
    let bt = backend.timings();
    if bt.matvec_calls > 0 {
        println!(
            "GPU timings ({} iters): near_asm={:.2}s blk_inv={:.2}s prec={:.2}s far={:.2}s spmv={:.2}s gmres={:.2}s sync={:.2}s eval={:.2}s",
            bt.matvec_calls,
            bt.near_assemble_gpu_ms / 1e3,
            bt.block_invert_cpu_ms / 1e3,
            bt.block_jacobi_gpu_ms / 1e3,
            bt.far_matvec_gpu_ms / 1e3,
            bt.spmv_gpu_ms / 1e3,
            bt.gmres_gpu_ms / 1e3,
            bt.matvec_xfer_sync_ms / 1e3,
            bt.eval_gpu_ms / 1e3,
        );
    }
    println!(
        "Done in {elapsed:.2}s ({:.1} ms/freq) | peak VRAM: {:.1} MiB | peak RSS: {:.1} MiB",
        elapsed * 1e3 / (frequencies.len() as f64),
        backend.vram_peak_bytes() as f64 / (1024.0 * 1024.0),
        peak_rss_mb()
    );
    Ok(())
}
