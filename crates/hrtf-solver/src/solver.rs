use crate::gmres::{solve_gmres_multi_rhs_with_workspace, GmresWorkspace};
use crate::rhs::build_rhs;
use crate::surface_cache::{SurfaceCache, SurfaceDtype};
use hrtf_core::bem::{incident_wave_at_point, reconstruct_surface_solution};
use hrtf_core::fmm::MlfmmPlan;
use hrtf_core::morton::kdtree_order_elements;
use hrtf_core::octree::Octree;
use hrtf_core::types::{
    AcousticMedium, BoundaryCondition, IncidentField, MaterialCurve, MaterialKind, Mesh,
    SourceSpec, Vec3,
};
use hrtf_gpu::{
    ComputeBackend, GpuError, NearFieldPattern, PrecisionMode, BLOCK_SIZE, NEAR_FIELD_FACTOR,
};
use num_complex::Complex64;
use rayon::prelude::*;
use std::time::Instant;
use thiserror::Error;

pub const MLFMM_AUTO_ELEM_THRESHOLD: usize = 65_000;
pub const MLFMM_AUTO_KD_THRESHOLD: f64 = 15.0;
pub const MLFMM_MIN_KA: f64 = 0.45;
/// Maximum `max_area / median_area` ratio for which uniform-octree ML-FMM is
/// eligible under `SolverMethod::Auto`. Heavily graded meshes (e.g., pinna-refined
/// head scans with 20x+ edge-length variation) pack thousands of tiny triangles into
/// uniform leaf boxes and violate the box-size separation condition on coarse torso
/// triangles, so they stay on cluster-compressed Tier 1.
pub const MLFMM_AUTO_MAX_AREA_RATIO: f64 = 16.0;

fn mesh_supports_uniform_mlfmm(mesh: &Mesh) -> bool {
    let n = mesh.elements.len();
    if n == 0 {
        return false;
    }
    let mut areas: Vec<f64> = mesh.elements.iter().map(|el| el.area).collect();
    let mid = n / 2;
    let (_, median_ref, _) = areas.select_nth_unstable_by(mid, f64::total_cmp);
    let median = (*median_ref).max(1e-18);
    let max_area = areas.iter().copied().fold(0.0_f64, f64::max);
    (max_area / median) <= MLFMM_AUTO_MAX_AREA_RATIO
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverMethod {
    Auto,
    MatrixFree,
    Mlfmm,
}

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("GPU backend error: {0}")]
    Gpu(#[from] GpuError),
    #[error("Invalid solver input: {0}")]
    InvalidInput(String),
    #[error("I/O error: {0}")]
    Io(String),
}

#[derive(Debug, Clone, Copy)]
pub struct SolverOptions {
    pub precision: PrecisionMode,
    pub method: SolverMethod,
    pub tolerance: f64,
    pub restart: usize,
    pub max_iters: usize,
    pub warm_start: bool,
    pub near_factor: f64,
    pub block_size: usize,
    pub mlfmm_digits: f64,
    pub mlfmm_depth: Option<usize>,
    pub capture_surface: bool,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            precision: PrecisionMode::Mixed,
            method: SolverMethod::Auto,
            tolerance: 1e-6,
            restart: 80,
            max_iters: 250,
            warm_start: true,
            near_factor: NEAR_FIELD_FACTOR,
            block_size: BLOCK_SIZE,
            mlfmm_digits: 4.5,
            mlfmm_depth: None,
            capture_surface: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FrequencyTelemetry {
    pub frequency: f64,
    pub assemble_ms: f64,
    pub solve_ms: f64,
    pub eval_ms: f64,
    pub iterations: Vec<usize>,
    pub rel_residuals: Vec<f64>,
    pub used_mlfmm: bool,
}

#[derive(Debug, Clone)]
pub struct SimulationOutput {
    /// Row-major layout [M][R][N_freq]
    pub pressures: Vec<Complex64>,
    pub telemetry: Vec<FrequencyTelemetry>,
    /// Populated when `SolverOptions::capture_surface` is `true`.
    pub surface_cache: Option<SurfaceCache>,
}

pub struct SimulationProblem {
    pub mesh: Mesh,
    pub eval_points: Vec<Vec3>,
    pub medium: AcousticMedium,
    pub frequencies: Vec<f64>,
    pub sources: Vec<SourceSpec>,
    pub incident: IncidentField,
    pub material_curves: Vec<(usize, usize, MaterialCurve)>,
}

pub fn run_simulation<F>(
    backend: &mut dyn ComputeBackend,
    problem: &SimulationProblem,
    options: SolverOptions,
    mut on_progress: F,
) -> Result<SimulationOutput, SolverError>
where
    F: FnMut(usize, usize, &FrequencyTelemetry),
{
    let n_elem = problem.mesh.elements.len();
    let n_eval = problem.eval_points.len();
    let n_freq = problem.frequencies.len();
    let num_rhs = problem.sources.len().max(1);

    if num_rhs > 2 {
        return Err(SolverError::InvalidInput(
            "Shared-mesh simulation supports 1 or 2 simultaneous sources".into(),
        ));
    }

    let auto_mlfmm_eligible = options.method == SolverMethod::Auto
        && n_elem > MLFMM_AUTO_ELEM_THRESHOLD
        && mesh_supports_uniform_mlfmm(&problem.mesh);
    let want_octree = options.method == SolverMethod::Mlfmm || auto_mlfmm_eligible;

    let (octree, perm, inv_perm) = if want_octree {
        let depth = options
            .mlfmm_depth
            .unwrap_or_else(|| Octree::recommended_depth(n_elem));
        let tree = Octree::build(&problem.mesh, depth);
        let perm = tree.perm.clone();
        let inv_perm = tree.inv_perm.clone();
        (Some(tree), perm, inv_perm)
    } else {
        let perm = kdtree_order_elements(&problem.mesh);
        let mut inv_perm = vec![0usize; n_elem];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }
        (None, perm, inv_perm)
    };

    let mut reordered_mesh = problem.mesh.clone();
    reordered_mesh.permute_elements(&perm);

    let mapped_sources: Vec<SourceSpec> = problem
        .sources
        .iter()
        .map(|s| SourceSpec {
            name: s.name.clone(),
            element_indices: s.element_indices.iter().map(|&old| inv_perm[old]).collect(),
            center: s.center,
            area: s.area,
            velocity: s.velocity,
        })
        .collect();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActiveMode {
        None,
        Tier1,
        Mlfmm(usize),
    }

    let mesh_diam = {
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for el in &reordered_mesh.elements {
            let c = el.centroid;
            bmin.x = bmin.x.min(c.x);
            bmin.y = bmin.y.min(c.y);
            bmin.z = bmin.z.min(c.z);
            bmax.x = bmax.x.max(c.x);
            bmax.y = bmax.y.max(c.y);
            bmax.z = bmax.z.max(c.z);
        }
        (bmax - bmin).norm().max(1e-6)
    };
    let source_dists: Vec<Vec<f64>> = mapped_sources
        .iter()
        .map(|src| {
            reordered_mesh
                .elements
                .iter()
                .map(|el| (el.centroid - src.center).norm())
                .collect()
        })
        .collect();

    let mut current_mode = ActiveMode::None;
    let mut pressures = vec![Complex64::new(0.0, 0.0); n_eval * num_rhs * n_freq];
    let mut telemetry = Vec::with_capacity(n_freq);
    let mut prev_history: Vec<(f64, Vec<Vec<Complex64>>)> = Vec::with_capacity(3);
    let mut gmres_ws = GmresWorkspace::new();
    let mut surface_cache = if options.capture_surface {
        Some(SurfaceCache::new_empty(
            problem,
            SurfaceDtype::from_precision(options.precision),
        ))
    } else {
        None
    };

    for (f_idx, &freq) in problem.frequencies.iter().enumerate() {
        let k = problem.medium.wavenumber(freq);
        let rpfact = problem.medium.pressure_factor(freq);

        let target_mode = match (options.method, &octree) {
            (SolverMethod::Mlfmm, Some(tree)) => tree
                .active_leaf_level(k, MLFMM_MIN_KA)
                .map(ActiveMode::Mlfmm)
                .unwrap_or(ActiveMode::Tier1),
            (SolverMethod::Auto, Some(tree))
                if auto_mlfmm_eligible && k * tree.root_size > MLFMM_AUTO_KD_THRESHOLD =>
            {
                tree.active_leaf_level(k, MLFMM_MIN_KA)
                    .map(ActiveMode::Mlfmm)
                    .unwrap_or(ActiveMode::Tier1)
            }
            _ => ActiveMode::Tier1,
        };

        let mut base_bcs = vec![BoundaryCondition::RIGID; n_elem];
        for (start, end, curve) in &problem.material_curves {
            let val = curve.evaluate(freq);
            for &new_idx in &inv_perm[*start..=(*end).min(n_elem - 1)] {
                base_bcs[new_idx] = match curve.kind {
                    MaterialKind::Admittance => BoundaryCondition::Admittance {
                        velocity: Complex64::new(0.0, 0.0),
                        normalized_admittance: val,
                    },
                    MaterialKind::Pressure => BoundaryCondition::Pressure(val),
                    MaterialKind::Velocity => BoundaryCondition::Velocity(val),
                };
            }
        }

        let t0 = Instant::now();
        if target_mode != current_mode {
            let near = match target_mode {
                ActiveMode::Mlfmm(leaf_l) => NearFieldPattern::build_from_octree_level(
                    &reordered_mesh,
                    octree.as_ref().unwrap(),
                    leaf_l,
                    options.near_factor,
                    options.block_size,
                ),
                ActiveMode::Tier1 | ActiveMode::None => NearFieldPattern::build(
                    &reordered_mesh,
                    options.near_factor,
                    options.block_size,
                ),
            };
            backend.prepare_mesh(&reordered_mesh, &near, &problem.eval_points)?;
            current_mode = target_mode;
        }

        backend.set_precision(options.precision);
        backend.set_use_mlfmm(matches!(current_mode, ActiveMode::Mlfmm(_)));
        backend.assemble_frequency(&base_bcs, k)?;
        let used_mlfmm = match current_mode {
            ActiveMode::Mlfmm(leaf_l) => {
                let tree = octree.as_ref().unwrap();
                let plan = MlfmmPlan::build(tree, k, leaf_l, options.mlfmm_digits);
                backend.prepare_mlfmm_frequency(tree, &plan)?;
                true
            }
            ActiveMode::Tier1 | ActiveMode::None => {
                backend.clear_mlfmm_frequency();
                false
            }
        };

        let mut rhs_list = Vec::with_capacity(num_rhs);
        let mut per_source_bcs = Vec::with_capacity(num_rhs);
        if mapped_sources.is_empty() {
            rhs_list.push(build_rhs(
                &reordered_mesh,
                &base_bcs,
                &problem.incident,
                problem.medium,
                freq,
            ));
            per_source_bcs.push(base_bcs.clone());
        } else {
            for src in &mapped_sources {
                let mut src_bcs = base_bcs.clone();
                for &el_id in &src.element_indices {
                    src_bcs[el_id] = match src_bcs[el_id] {
                        BoundaryCondition::Admittance {
                            normalized_admittance,
                            ..
                        } => BoundaryCondition::Admittance {
                            velocity: src.velocity,
                            normalized_admittance,
                        },
                        _ => BoundaryCondition::Velocity(src.velocity),
                    };
                }
                rhs_list.push(build_rhs(
                    &reordered_mesh,
                    &src_bcs,
                    &problem.incident,
                    problem.medium,
                    freq,
                ));
                per_source_bcs.push(src_bcs);
            }
        }
        let assemble_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let warm_guesses: Option<Vec<Vec<Complex64>>> =
            if options.warm_start && !prev_history.is_empty() {
                let (k_last, sol_last) = prev_history.last().unwrap();
                let dk = k - *k_last;
                if dk.abs() * mesh_diam <= 6.0 {
                    let use_quad = prev_history.len() >= 3 && {
                        let k0 = prev_history[prev_history.len() - 3].0;
                        let k1 = prev_history[prev_history.len() - 2].0;
                        let s0 = k1 - k0;
                        let s1 = *k_last - k1;
                        s0.abs() > 1e-9
                            && s1.abs() > 1e-9
                            && (dk / s1).abs() <= 1.25
                            && (s1 / s0).abs() <= 1.25
                            && (s0 / s1).abs() <= 1.25
                            && dk.abs() * mesh_diam <= 2.5
                    };
                    let use_extrap = !use_quad && prev_history.len() >= 2 && {
                        let k1 = prev_history[prev_history.len() - 2].0;
                        let step_prev = *k_last - k1;
                        step_prev.abs() > 1e-9
                            && (dk / step_prev).abs() <= 1.5
                            && step_prev.abs() * mesh_diam <= 3.0
                    };
                    if source_dists.len() == num_rhs {
                        let mut guesses = Vec::with_capacity(num_rhs);
                        if use_quad {
                            let (k0, sol0) = &prev_history[prev_history.len() - 3];
                            let (k1, sol1) = &prev_history[prev_history.len() - 2];
                            let dk0 = k - *k0;
                            let dk1 = k - *k1;
                            let dk2 = dk;
                            // Exact quadratic Lagrange weights at k from nodes (k0, k1, k2=k_last)
                            let l0 = ((k - *k1) * (k - *k_last)) / ((*k0 - *k1) * (*k0 - *k_last));
                            let l1 = ((k - *k0) * (k - *k_last)) / ((*k1 - *k0) * (*k1 - *k_last));
                            let l2 = ((k - *k0) * (k - *k1)) / ((*k_last - *k0) * (*k_last - *k1));
                            for r_idx in 0..num_rhs {
                                let dists = &source_dists[r_idx];
                                let s2 = &sol_last[r_idx];
                                let s1 = &sol1[r_idx];
                                let s0 = &sol0[r_idx];
                                let g: Vec<Complex64> = (0..n_elem)
                                    .into_par_iter()
                                    .map(|i| {
                                        let d = dists[i];
                                        let (sn2, cs2) = (dk2 * d).sin_cos();
                                        let (sn1, cs1) = (dk1 * d).sin_cos();
                                        let (sn0, cs0) = (dk0 * d).sin_cos();
                                        let e2 = s2[i] * Complex64::new(cs2, sn2);
                                        let e1 = s1[i] * Complex64::new(cs1, sn1);
                                        let e0 = s0[i] * Complex64::new(cs0, sn0);
                                        e0 * l0 + e1 * l1 + e2 * l2
                                    })
                                    .collect();
                                guesses.push(g);
                            }
                        } else if use_extrap {
                            let (k1, sol1) = &prev_history[prev_history.len() - 2];
                            let dk1 = k - *k1;
                            let alpha = dk / (*k_last - *k1);
                            for r_idx in 0..num_rhs {
                                let dists = &source_dists[r_idx];
                                let s2 = &sol_last[r_idx];
                                let s1 = &sol1[r_idx];
                                let g: Vec<Complex64> = (0..n_elem)
                                    .into_par_iter()
                                    .map(|i| {
                                        let d = dists[i];
                                        let (sn2, cs2) = (dk * d).sin_cos();
                                        let (sn1, cs1) = (dk1 * d).sin_cos();
                                        let e2 = s2[i] * Complex64::new(cs2, sn2);
                                        let e1 = s1[i] * Complex64::new(cs1, sn1);
                                        e2 + (e2 - e1) * alpha
                                    })
                                    .collect();
                                guesses.push(g);
                            }
                        } else {
                            for r_idx in 0..num_rhs {
                                let dists = &source_dists[r_idx];
                                let s_last = &sol_last[r_idx];
                                let g: Vec<Complex64> = (0..n_elem)
                                    .into_par_iter()
                                    .map(|i| {
                                        let (sn, cs) = (dk * dists[i]).sin_cos();
                                        s_last[i] * Complex64::new(cs, sn)
                                    })
                                    .collect();
                                guesses.push(g);
                            }
                        }
                        Some(guesses)
                    } else {
                        Some(sol_last.clone())
                    }
                } else {
                    None
                }
            } else {
                None
            };
        // Overlap building the next frequency's far-field plan on CPU while GPU solves this frequency.
        if let Some(&next_freq) = problem.frequencies.get(f_idx + 1) {
            let k_next = problem.medium.wavenumber(next_freq);
            let next_is_mlfmm = match (options.method, &octree) {
                (SolverMethod::Mlfmm, Some(tree)) => tree.active_leaf_level(k_next, MLFMM_MIN_KA).is_some(),
                (SolverMethod::Auto, Some(tree))
                    if auto_mlfmm_eligible && k_next * tree.root_size > MLFMM_AUTO_KD_THRESHOLD =>
                {
                    tree.active_leaf_level(k_next, MLFMM_MIN_KA).is_some()
                }
                _ => false,
            };
            if !next_is_mlfmm {
                backend.prefetch_far_plan(k_next);
            }
        }
        let gmres = solve_gmres_multi_rhs_with_workspace(
            backend,
            &rhs_list,
            warm_guesses.as_deref(),
            options.precision,
            options.restart,
            options.max_iters,
            options.tolerance,
            &mut gmres_ws,
        )?;
        let solve_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        let mut packed_phi = vec![Complex64::new(0.0, 0.0); n_elem * num_rhs];
        let mut packed_vel = vec![Complex64::new(0.0, 0.0); n_elem * num_rhs];
        for r_idx in 0..num_rhs {
            let surf = reconstruct_surface_solution(
                &gmres.solutions[r_idx],
                &per_source_bcs[r_idx],
                problem.medium,
                freq,
            );
            packed_phi[r_idx * n_elem..(r_idx + 1) * n_elem].copy_from_slice(&surf.potential);
            packed_vel[r_idx * n_elem..(r_idx + 1) * n_elem].copy_from_slice(&surf.velocity);
        }

        let mut p_eval = backend.evaluate_grid(&packed_phi, &packed_vel, num_rhs, k, rpfact)?;
        if !problem.incident.is_empty() {
            let i_rpfact = Complex64::new(0.0, rpfact);
            for (m, &pt) in problem.eval_points.iter().enumerate() {
                let p_inc = incident_wave_at_point(pt, k, rpfact, &problem.incident) * i_rpfact;
                for r_idx in 0..num_rhs {
                    p_eval[r_idx * n_eval + m] += p_inc;
                }
            }
        }

        for m in 0..n_eval {
            for r_idx in 0..num_rhs {
                pressures[(m * num_rhs + r_idx) * n_freq + f_idx] = p_eval[r_idx * n_eval + m];
            }
        }
        let eval_ms = t2.elapsed().as_secs_f64() * 1e3;

        if let Some(cache) = surface_cache.as_mut() {
            for r_idx in 0..num_rhs {
                let sol = &gmres.solutions[r_idx];
                let dst = cache.solution_slice_mut(f_idx, r_idx);
                for (new_idx, &orig_idx) in perm.iter().enumerate() {
                    dst[orig_idx] = sol[new_idx];
                }
            }
        }

        if prev_history.len() == 3 {
            prev_history.remove(0);
        }
        prev_history.push((k, gmres.solutions));

        let tele = FrequencyTelemetry {
            frequency: freq,
            assemble_ms,
            solve_ms,
            eval_ms,
            iterations: gmres.iterations,
            rel_residuals: gmres.rel_residuals,
            used_mlfmm,
        };
        on_progress(f_idx + 1, n_freq, &tele);
        telemetry.push(tele);
    }

    Ok(SimulationOutput {
        pressures,
        telemetry,
        surface_cache,
    })
}

/// Evaluate field pressures on any new evaluation grid using a previously cached
/// BEM surface solution, bypassing near-field assembly and GMRES entirely.
pub fn evaluate_from_surface<F>(
    backend: &mut dyn ComputeBackend,
    problem: &SimulationProblem,
    cache: &SurfaceCache,
    options: SolverOptions,
    mut on_progress: F,
) -> Result<SimulationOutput, SolverError>
where
    F: FnMut(usize, usize, &FrequencyTelemetry),
{
    let freq_map = cache
        .match_problem(problem)
        .map_err(SolverError::InvalidInput)?;

    let n_elem = problem.mesh.elements.len();
    let n_eval = problem.eval_points.len();
    let n_freq = problem.frequencies.len();
    let num_rhs = problem.sources.len().max(1);

    let near = NearFieldPattern::empty_for_eval(&problem.mesh, options.near_factor);
    backend.prepare_mesh(&problem.mesh, &near, &problem.eval_points)?;
    backend.set_precision(options.precision);

    let mut pressures = vec![Complex64::new(0.0, 0.0); n_eval * num_rhs * n_freq];
    let mut telemetry = Vec::with_capacity(n_freq);
    let mut packed_phi = vec![Complex64::new(0.0, 0.0); n_elem * num_rhs];
    let mut packed_vel = vec![Complex64::new(0.0, 0.0); n_elem * num_rhs];

    for (f_idx, &freq) in problem.frequencies.iter().enumerate() {
        let t0 = Instant::now();
        let k = problem.medium.wavenumber(freq);
        let rpfact = problem.medium.pressure_factor(freq);

        let mut base_bcs = vec![BoundaryCondition::RIGID; n_elem];
        for (start, end, curve) in &problem.material_curves {
            let val = curve.evaluate(freq);
            for orig_idx in *start..=(*end).min(n_elem - 1) {
                base_bcs[orig_idx] = match curve.kind {
                    MaterialKind::Admittance => BoundaryCondition::Admittance {
                        velocity: Complex64::new(0.0, 0.0),
                        normalized_admittance: val,
                    },
                    MaterialKind::Pressure => BoundaryCondition::Pressure(val),
                    MaterialKind::Velocity => BoundaryCondition::Velocity(val),
                };
            }
        }

        let cached_f_idx = freq_map[f_idx];
        if problem.sources.is_empty() {
            let surf = reconstruct_surface_solution(
                cache.solution_slice(cached_f_idx, 0),
                &base_bcs,
                problem.medium,
                freq,
            );
            packed_phi[0..n_elem].copy_from_slice(&surf.potential);
            packed_vel[0..n_elem].copy_from_slice(&surf.velocity);
        } else {
            for (r_idx, src) in problem.sources.iter().enumerate() {
                let mut src_bcs = base_bcs.clone();
                for &el_id in &src.element_indices {
                    src_bcs[el_id] = match src_bcs[el_id] {
                        BoundaryCondition::Admittance {
                            normalized_admittance,
                            ..
                        } => BoundaryCondition::Admittance {
                            velocity: src.velocity,
                            normalized_admittance,
                        },
                        _ => BoundaryCondition::Velocity(src.velocity),
                    };
                }
                let surf = reconstruct_surface_solution(
                    cache.solution_slice(cached_f_idx, r_idx),
                    &src_bcs,
                    problem.medium,
                    freq,
                );
                packed_phi[r_idx * n_elem..(r_idx + 1) * n_elem].copy_from_slice(&surf.potential);
                packed_vel[r_idx * n_elem..(r_idx + 1) * n_elem].copy_from_slice(&surf.velocity);
            }
        }

        let mut p_eval = backend.evaluate_grid(&packed_phi, &packed_vel, num_rhs, k, rpfact)?;
        if !problem.incident.is_empty() {
            let i_rpfact = Complex64::new(0.0, rpfact);
            for (m, &pt) in problem.eval_points.iter().enumerate() {
                let p_inc = incident_wave_at_point(pt, k, rpfact, &problem.incident) * i_rpfact;
                for r_idx in 0..num_rhs {
                    p_eval[r_idx * n_eval + m] += p_inc;
                }
            }
        }

        for m in 0..n_eval {
            for r_idx in 0..num_rhs {
                pressures[(m * num_rhs + r_idx) * n_freq + f_idx] = p_eval[r_idx * n_eval + m];
            }
        }
        let eval_ms = t0.elapsed().as_secs_f64() * 1e3;

        let tele = FrequencyTelemetry {
            frequency: freq,
            assemble_ms: 0.0,
            solve_ms: 0.0,
            eval_ms,
            iterations: vec![0; num_rhs],
            rel_residuals: vec![0.0; num_rhs],
            used_mlfmm: false,
        };
        on_progress(f_idx + 1, n_freq, &tele);
        telemetry.push(tele);
    }

    Ok(SimulationOutput {
        pressures,
        telemetry,
        surface_cache: None,
    })
}
