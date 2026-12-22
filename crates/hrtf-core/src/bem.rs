use crate::quadrature::{
    generate_subelements, triangle_gauss_rule, triangle_point, Subelement, GAUSS_1D_3_W,
    GAUSS_1D_3_X, GAUSS_1D_4_W, GAUSS_1D_4_X, TRI_VERTICES_S, TRI_VERTICES_T,
};
use crate::types::{
    AcousticMedium, BoundaryCondition, CoreError, IncidentField, Mesh, SurfaceSolution, Triangle,
    Vec3, FOUR_PI,
};
use num_complex::Complex64;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, Default)]
pub struct ElementIntegrals {
    pub g: Complex64,
    pub h: Complex64,
    pub h_prime: Complex64,
    pub e: Complex64,
}

#[inline]
pub fn burton_miller_beta(k: f64) -> Complex64 {
    Complex64::new(0.0, 1.0 / k)
}

#[inline]
pub fn singular_integrals(el: &Triangle, k: f64) -> ElementIntegrals {
    let mut g = Complex64::new(0.0, 0.0);
    let mut h = Complex64::new(0.0, 0.0);
    let mut h_prime = Complex64::new(0.0, 0.0);
    let mut e = Complex64::new(0.0, 0.0);

    let x = el.centroid;
    let nx = el.normal;
    let ny = el.normal;
    let k2 = k * k;
    let nsec1 = 4usize;
    let delsec = 2.0 / (nsec1 as f64);

    // Krishnasamy edge-integral regularization for the hypersingular operator E
    for ieg in 0..3 {
        let ig1 = (ieg + 1) % 3;
        let ig2 = ieg + 3;
        let edge_vec = el.vertices[ig1] - el.vertices[ieg];
        let edge_len = edge_vec.norm();
        let edge_dir = edge_vec * (1.0 / edge_len);
        let half_sublen = edge_len / (2.0 * nsec1 as f64);

        let mut zre = Complex64::new(0.0, 0.0);
        for isec in 0..nsec1 {
            let secmid = -1.0 + (isec as f64 + 0.5) * delsec;
            for ig in 0..3 {
                let sga = secmid + GAUSS_1D_3_X[ig] / (nsec1 as f64);
                let wga = GAUSS_1D_3_W[ig] * half_sublen;
                let y = el.vertices[ieg] + edge_vec * (0.5 * (sga + 1.0));
                let diff = y - x;
                let r = diff.norm();
                let u = diff * (1.0 / r);

                let (sin_kr, cos_kr) = (k * r).sin_cos();
                let inv_4pi_r = 1.0 / (FOUR_PI * r);
                let zg = Complex64::new(cos_kr * inv_4pi_r, sin_kr * inv_4pi_r);
                let dg_dr = zg * Complex64::new(-1.0 / r, k);
                let cross_n = u.cross(edge_dir).dot(nx);
                zre += dg_dr * (cross_n * wga);
            }
        }
        e += zre;

        // 6-subtriangle Duffy transform around the centroid removes the 1/r singularity
        let aresub = 1.0 / 48.0;
        for isec in 0..2 {
            let (s1, t1, s2, t2) = if isec == 0 {
                (
                    TRI_VERTICES_S[ieg],
                    TRI_VERTICES_T[ieg],
                    TRI_VERTICES_S[ig2],
                    TRI_VERTICES_T[ig2],
                )
            } else {
                (
                    TRI_VERTICES_S[ig2],
                    TRI_VERTICES_T[ig2],
                    TRI_VERTICES_S[ig1],
                    TRI_VERTICES_T[ig1],
                )
            };
            let s0 = 1.0 / 3.0;
            let t0 = 1.0 / 3.0;

            for ix in 0..4 {
                let sga = GAUSS_1D_4_X[ix];
                let wx = GAUSS_1D_4_W[ix];
                let factor_s = 0.5 * (1.0 - sga);
                let factor_p = 0.25 * (1.0 + sga);
                for iy in 0..4 {
                    let tga = GAUSS_1D_4_X[iy];
                    let w_duffy = wx * GAUSS_1D_4_W[iy] * (1.0 + sga) * aresub * el.jacobian;
                    let sgg = factor_s * s0 + factor_p * ((1.0 - tga) * s1 + (1.0 + tga) * s2);
                    let tgg = factor_s * t0 + factor_p * ((1.0 - tga) * t1 + (1.0 + tga) * t2);
                    let y = triangle_point(&el.vertices, sgg, tgg);
                    let diff = y - x;
                    let r = diff.norm();
                    let u = diff * (1.0 / r);

                    let (sin_kr, cos_kr) = (k * r).sin_cos();
                    let scale = w_duffy / (FOUR_PI * r);
                    let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
                    let dg = zg * Complex64::new(-1.0 / r, k);
                    let dr_dny = u.dot(ny);
                    let dr_dnx = -u.dot(nx);

                    g += zg;
                    h += dg * dr_dny;
                    h_prime += dg * dr_dnx;
                    e += zg * (k2 * nx.dot(ny));
                }
            }
        }
    }

    ElementIntegrals { g, h, h_prime, e }
}

#[inline]
pub fn regular_integrals(
    x: Vec3,
    nx: Vec3,
    field_el: &Triangle,
    k: f64,
    subs: &mut Vec<Subelement>,
) -> ElementIntegrals {
    generate_subelements(x, &field_el.vertices, field_el.area, subs);
    let mut g = Complex64::new(0.0, 0.0);
    let mut h = Complex64::new(0.0, 0.0);
    let mut h_prime = Complex64::new(0.0, 0.0);
    let mut e = Complex64::new(0.0, 0.0);

    let ny = field_el.normal;
    let nx_dot_ny = nx.dot(ny);
    let k2 = k * k;

    for sub in subs.iter() {
        let fase = sub.scale;
        let fase2 = fase * fase;
        let is_orig = (fase - 1.0).abs() < 1e-14;
        let rule = triangle_gauss_rule(sub.order);

        for gp in rule {
            let (s, t, w_ref) = if is_orig {
                (gp.s, gp.t, gp.w)
            } else {
                (sub.s0 + gp.s * fase, sub.t0 + gp.t * fase, gp.w * fase2)
            };
            let wga = w_ref * field_el.jacobian;
            let y = triangle_point(&field_el.vertices, s, t);
            let diff = y - x;
            let r = diff.norm();
            let inv_r = 1.0 / r;
            let u = diff * inv_r;

            let (sin_kr, cos_kr) = (k * r).sin_cos();
            let scale = wga * inv_r / FOUR_PI;
            let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
            let dg = zg * Complex64::new(-inv_r, k);

            let dr_dny = u.dot(ny);
            let dr_dnx = -u.dot(nx);
            let rq = dr_dny * dr_dnx;
            let inv_r2 = inv_r * inv_r;
            let ze_fac = Complex64::new(
                (3.0 * inv_r2 - k2) * rq + nx_dot_ny * inv_r2,
                -k * inv_r * (3.0 * rq + nx_dot_ny),
            );

            g += zg;
            h += dg * dr_dny;
            h_prime += dg * dr_dnx;
            e += zg * ze_fac;
        }
    }

    ElementIntegrals { g, h, h_prime, e }
}

pub fn incident_wave_rhs(
    x: Vec3,
    nx: Vec3,
    k: f64,
    rpfact: f64,
    beta: Complex64,
    incident: &IncidentField,
) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    let inv_i_rpfact = Complex64::new(0.0, -1.0 / rpfact);

    for pw in &incident.plane_waves {
        let dir = pw.direction.normalized();
        let phi_amp = pw.amplitude * inv_i_rpfact;
        let phase = k * dir.dot(x);
        let (sin_p, cos_p) = phase.sin_cos();
        let zg = Complex64::new(cos_p, sin_p) * phi_amp;
        let dphi_dn = zg * Complex64::new(0.0, k * dir.dot(nx));
        sum -= zg + dphi_dn * beta;
    }

    for ps in &incident.point_sources {
        let phi_amp = ps.amplitude * inv_i_rpfact;
        let diff = x - ps.position;
        let r = diff.norm();
        let inv_r = 1.0 / r;
        let u = diff * inv_r;
        let (sin_kr, cos_kr) = (k * r).sin_cos();
        let zg = Complex64::new(cos_kr, sin_kr) * (phi_amp * inv_r / FOUR_PI);
        let u_dot_n = u.dot(nx);
        let dphi_dn = zg * Complex64::new(-u_dot_n * inv_r, k * u_dot_n);
        sum -= zg + dphi_dn * beta;
    }

    sum
}

pub fn incident_wave_at_point(x: Vec3, k: f64, rpfact: f64, incident: &IncidentField) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    let inv_i_rpfact = Complex64::new(0.0, -1.0 / rpfact);

    for pw in &incident.plane_waves {
        let dir = pw.direction.normalized();
        let phi_amp = pw.amplitude * inv_i_rpfact;
        let phase = k * dir.dot(x);
        let (sin_p, cos_p) = phase.sin_cos();
        sum += Complex64::new(cos_p, sin_p) * phi_amp;
    }

    for ps in &incident.point_sources {
        let phi_amp = ps.amplitude * inv_i_rpfact;
        let r = (x - ps.position).norm();
        let (sin_kr, cos_kr) = (k * r).sin_cos();
        sum += Complex64::new(cos_kr, sin_kr) * (phi_amp / (FOUR_PI * r));
    }

    sum
}

pub struct DenseSystem {
    pub n: usize,
    pub matrix: Vec<Complex64>,
    pub rhs: Vec<Complex64>,
}

pub fn assemble_dense_system(
    mesh: &Mesh,
    bcs: &[BoundaryCondition],
    incident: &IncidentField,
    medium: AcousticMedium,
    frequency: f64,
) -> DenseSystem {
    let n = mesh.elements.len();
    assert_eq!(bcs.len(), n);
    let k = medium.wavenumber(frequency);
    let rpfact = medium.pressure_factor(frequency);
    let beta = burton_miller_beta(k);
    let inv_i_rpfact = Complex64::new(0.0, -1.0 / rpfact);

    let mut matrix = vec![Complex64::new(0.0, 0.0); n * n];
    let mut rhs = vec![Complex64::new(0.0, 0.0); n];

    matrix
        .par_chunks_mut(n)
        .zip(rhs.par_iter_mut())
        .enumerate()
        .for_each(|(i, (row, rhs_i))| {
            let src_el = &mesh.elements[i];
            let mut subs = Vec::with_capacity(32);

            let mut free_rhs = Complex64::new(0.0, 0.0);
            match bcs[i] {
                BoundaryCondition::Velocity(v) => {
                    row[i] += Complex64::new(-0.5, 0.0);
                    free_rhs += v * beta * 0.5;
                }
                BoundaryCondition::Admittance {
                    velocity,
                    normalized_admittance,
                } => {
                    let adm = normalized_admittance * Complex64::new(0.0, k);
                    row[i] += (adm * beta - Complex64::new(1.0, 0.0)) * 0.5;
                    free_rhs += velocity * beta * 0.5;
                }
                BoundaryCondition::Pressure(p) => {
                    let phi_bc = p * inv_i_rpfact;
                    row[i] -= beta * 0.5;
                    free_rhs += phi_bc * 0.5;
                }
            }

            if !incident.is_empty() {
                free_rhs +=
                    incident_wave_rhs(src_el.centroid, src_el.normal, k, rpfact, beta, incident);
            }

            let mut rhs_acc = free_rhs;

            for j in 0..n {
                let ints = if i == j {
                    singular_integrals(src_el, k)
                } else {
                    regular_integrals(
                        src_el.centroid,
                        src_el.normal,
                        &mesh.elements[j],
                        k,
                        &mut subs,
                    )
                };

                match bcs[j] {
                    BoundaryCondition::Velocity(v) => {
                        row[j] += ints.h + ints.e * beta;
                        if v.norm_sqr() > 1e-28 {
                            rhs_acc += (ints.g + ints.h_prime * beta) * v;
                        }
                    }
                    BoundaryCondition::Admittance {
                        velocity,
                        normalized_admittance,
                    } => {
                        let adm = normalized_admittance * Complex64::new(0.0, k);
                        row[j] += ints.h + ints.e * beta + (ints.g + ints.h_prime * beta) * adm;
                        if velocity.norm_sqr() > 1e-28 {
                            rhs_acc += (ints.g + ints.h_prime * beta) * velocity;
                        }
                    }
                    BoundaryCondition::Pressure(p) => {
                        row[j] += -(ints.g + ints.h_prime * beta);
                        let phi_bc = p * inv_i_rpfact;
                        if phi_bc.norm_sqr() > 1e-28 {
                            rhs_acc -= (ints.h + ints.e * beta) * phi_bc;
                        }
                    }
                }
            }

            *rhs_i = rhs_acc;
        });

    DenseSystem { n, matrix, rhs }
}

pub fn solve_dense_lu(
    mut a: Vec<Complex64>,
    mut b: Vec<Complex64>,
    n: usize,
) -> Result<Vec<Complex64>, CoreError> {
    let mut piv = vec![0usize; n];
    for k in 0..n {
        let mut max_row = k;
        let mut max_val = a[k * n + k].norm_sqr();
        for i in (k + 1)..n {
            let val = a[i * n + k].norm_sqr();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }
        if max_val <= 1e-30 {
            return Err(CoreError::InvalidConfig(format!(
                "Singular matrix at pivot row {k}"
            )));
        }
        piv[k] = max_row;
        if max_row != k {
            for j in 0..n {
                a.swap(k * n + j, max_row * n + j);
            }
            b.swap(k, max_row);
        }

        let inv_diag = Complex64::new(1.0, 0.0) / a[k * n + k];
        for i in (k + 1)..n {
            a[i * n + k] *= inv_diag;
        }

        let pivot_row: Vec<Complex64> = a[(k * n + k + 1)..(k * n + n)].to_vec();
        let rem = n - 1 - k;
        if rem > 0 {
            a[((k + 1) * n)..].par_chunks_mut(n).for_each(|row_i| {
                let lik = row_i[k];
                for (dst, &pkj) in row_i[(k + 1)..n].iter_mut().zip(pivot_row.iter()) {
                    *dst -= lik * pkj;
                }
            });
        }
    }

    for k in 0..n {
        let bk = b[k];
        for i in (k + 1)..n {
            b[i] -= a[i * n + k] * bk;
        }
    }
    for k in (0..n).rev() {
        let mut sum = b[k];
        for j in (k + 1)..n {
            sum -= a[k * n + j] * b[j];
        }
        b[k] = sum / a[k * n + k];
    }

    Ok(b)
}

pub fn solve_dense_gmres(
    a: &[Complex64],
    b: &[Complex64],
    n: usize,
    restart: usize,
    max_iters: usize,
    tol: f64,
) -> Result<(Vec<Complex64>, usize, f64), CoreError> {
    let diag_inv: Vec<Complex64> = (0..n)
        .map(|i| {
            let d = a[i * n + i];
            if d.norm_sqr() > 1e-30 {
                Complex64::new(1.0, 0.0) / d
            } else {
                Complex64::new(1.0, 0.0)
            }
        })
        .collect();

    let matvec = |x: &[Complex64], y: &mut [Complex64]| {
        y.par_iter_mut().enumerate().for_each(|(i, yi)| {
            let row = &a[i * n..(i + 1) * n];
            let mut sum = Complex64::new(0.0, 0.0);
            for j in 0..n {
                sum += row[j] * (x[j] * diag_inv[j]);
            }
            *yi = sum;
        });
    };

    let mut x = vec![Complex64::new(0.0, 0.0); n];
    let b_norm = b.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        return Ok((x, 0, 0.0));
    }

    let mut r = vec![Complex64::new(0.0, 0.0); n];
    let mut w = vec![Complex64::new(0.0, 0.0); n];
    let mut total_iters = 0usize;
    let mut rel_err = 1.0;

    while total_iters < max_iters {
        matvec(&x, &mut w);
        for i in 0..n {
            r[i] = b[i] - w[i];
        }
        let beta = r.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        rel_err = beta / b_norm;
        if rel_err <= tol {
            break;
        }

        let m = restart.min(max_iters - total_iters);
        let mut v_basis: Vec<Vec<Complex64>> = Vec::with_capacity(m + 1);
        let inv_beta = 1.0 / beta;
        v_basis.push(r.iter().map(|&val| val * inv_beta).collect());

        let mut h = vec![Complex64::new(0.0, 0.0); (m + 1) * m];
        let mut cs = vec![Complex64::new(0.0, 0.0); m];
        let mut sn = vec![Complex64::new(0.0, 0.0); m];
        let mut g = vec![Complex64::new(0.0, 0.0); m + 1];
        g[0] = Complex64::new(beta, 0.0);

        let mut k_done = 0usize;
        for j in 0..m {
            matvec(&v_basis[j], &mut w);
            for pass in 0..2 {
                for i in 0..=j {
                    let dot: Complex64 = w
                        .par_iter()
                        .zip(v_basis[i].par_iter())
                        .map(|(&wi, &vi)| wi * vi.conj())
                        .sum();
                    if pass == 0 {
                        h[i * m + j] = dot;
                    } else {
                        h[i * m + j] += dot;
                    }
                    w.par_iter_mut()
                        .zip(v_basis[i].par_iter())
                        .for_each(|(wi, &vi)| *wi -= dot * vi);
                }
            }
            let h_next = w.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            h[(j + 1) * m + j] = Complex64::new(h_next, 0.0);

            if h_next > 1e-15 {
                let inv_h = 1.0 / h_next;
                v_basis.push(w.iter().map(|&val| val * inv_h).collect());
            } else {
                v_basis.push(vec![Complex64::new(0.0, 0.0); n]);
            }

            for i in 0..j {
                let tmp = cs[i].conj() * h[i * m + j] + sn[i].conj() * h[(i + 1) * m + j];
                h[(i + 1) * m + j] = -sn[i] * h[i * m + j] + cs[i] * h[(i + 1) * m + j];
                h[i * m + j] = tmp;
            }

            let hjj = h[j * m + j];
            let hj1j = h[(j + 1) * m + j];
            let denom = (hjj.norm_sqr() + hj1j.norm_sqr()).sqrt();
            if denom > 0.0 {
                cs[j] = hjj / denom;
                sn[j] = hj1j / denom;
            } else {
                cs[j] = Complex64::new(1.0, 0.0);
                sn[j] = Complex64::new(0.0, 0.0);
            }

            h[j * m + j] = cs[j].conj() * hjj + sn[j].conj() * hj1j;
            h[(j + 1) * m + j] = Complex64::new(0.0, 0.0);

            let gj = g[j];
            g[j] = cs[j].conj() * gj;
            g[j + 1] = -sn[j] * gj;

            total_iters += 1;
            k_done = j + 1;
            rel_err = g[j + 1].norm() / b_norm;
            if rel_err <= tol {
                break;
            }
        }

        let mut y = vec![Complex64::new(0.0, 0.0); k_done];
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for j in (i + 1)..k_done {
                sum -= h[i * m + j] * y[j];
            }
            y[i] = sum / h[i * m + i];
        }
        for j in 0..k_done {
            let yj = y[j];
            for i in 0..n {
                x[i] += yj * v_basis[j][i];
            }
        }
        if rel_err <= tol {
            break;
        }
    }

    for i in 0..n {
        x[i] *= diag_inv[i];
    }

    Ok((x, total_iters, rel_err))
}

pub fn reconstruct_surface_solution(
    sol: &[Complex64],
    bcs: &[BoundaryCondition],
    medium: AcousticMedium,
    frequency: f64,
) -> SurfaceSolution {
    let n = bcs.len();
    let k = medium.wavenumber(frequency);
    let rpfact = medium.pressure_factor(frequency);
    let inv_i_rpfact = Complex64::new(0.0, -1.0 / rpfact);

    let mut potential = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);

    for i in 0..n {
        match bcs[i] {
            BoundaryCondition::Velocity(v) => {
                potential.push(sol[i]);
                velocity.push(v);
            }
            BoundaryCondition::Admittance {
                velocity: v,
                normalized_admittance,
            } => {
                let adm = normalized_admittance * Complex64::new(0.0, k);
                potential.push(sol[i]);
                velocity.push(v - adm * sol[i]);
            }
            BoundaryCondition::Pressure(p) => {
                potential.push(p * inv_i_rpfact);
                velocity.push(sol[i]);
            }
        }
    }

    SurfaceSolution {
        frequency,
        potential,
        velocity,
    }
}

pub fn solve_frequency_cpu(
    mesh: &Mesh,
    bcs: &[BoundaryCondition],
    incident: &IncidentField,
    medium: AcousticMedium,
    frequency: f64,
    use_direct_lu: bool,
) -> Result<SurfaceSolution, CoreError> {
    let sys = assemble_dense_system(mesh, bcs, incident, medium, frequency);
    let sol = if use_direct_lu {
        solve_dense_lu(sys.matrix, sys.rhs, sys.n)?
    } else {
        let (x, _, _) = solve_dense_gmres(&sys.matrix, &sys.rhs, sys.n, 60, 300, 1e-9)?;
        x
    };
    Ok(reconstruct_surface_solution(&sol, bcs, medium, frequency))
}

pub fn evaluate_field_pressures(
    mesh: &Mesh,
    surface: &SurfaceSolution,
    incident: &IncidentField,
    eval_points: &[Vec3],
    medium: AcousticMedium,
) -> Vec<Complex64> {
    let k = medium.wavenumber(surface.frequency);
    let rpfact = medium.pressure_factor(surface.frequency);
    let i_rpfact = Complex64::new(0.0, rpfact);

    eval_points
        .par_iter()
        .map(|&x_eval| {
            let mut phi_sum = Complex64::new(0.0, 0.0);
            let mut subs = Vec::with_capacity(32);

            for (j, el) in mesh.elements.iter().enumerate() {
                let phi_j = surface.potential[j];
                let v_j = surface.velocity[j];
                let has_v = v_j.norm_sqr() > 1e-28;

                generate_subelements(x_eval, &el.vertices, el.area, &mut subs);
                let mut g_int = Complex64::new(0.0, 0.0);
                let mut h_int = Complex64::new(0.0, 0.0);

                for sub in &subs {
                    let fase = sub.scale;
                    let fase2 = fase * fase;
                    let is_orig = (fase - 1.0).abs() < 1e-14;
                    let rule = triangle_gauss_rule(sub.order);

                    for gp in rule {
                        let (s, t, w_ref) = if is_orig {
                            (gp.s, gp.t, gp.w)
                        } else {
                            (sub.s0 + gp.s * fase, sub.t0 + gp.t * fase, gp.w * fase2)
                        };
                        let wga = w_ref * el.jacobian;
                        let y = triangle_point(&el.vertices, s, t);
                        let diff = y - x_eval;
                        let r = diff.norm();
                        let inv_r = 1.0 / r;
                        let u = diff * inv_r;

                        let (sin_kr, cos_kr) = (k * r).sin_cos();
                        let scale = wga * inv_r / FOUR_PI;
                        let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
                        let dg_dny = zg * Complex64::new(-inv_r, k) * u.dot(el.normal);

                        h_int += dg_dny;
                        if has_v {
                            g_int += zg;
                        }
                    }
                }

                phi_sum += h_int * phi_j;
                if has_v {
                    phi_sum -= g_int * v_j;
                }
            }

            if !incident.is_empty() {
                phi_sum += incident_wave_at_point(x_eval, k, rpfact, incident);
            }

            phi_sum * i_rpfact
        })
        .collect()
}
