use crate::octree::Octree;
use crate::quadrature::gauss_legendre_1d;
use crate::types::{Vec3, PI};
use num_complex::Complex64;
use rayon::prelude::*;

pub fn spherical_hankel_1(l_max: usize, x: f64) -> Vec<Complex64> {
    assert!(x > 0.0);
    let mut y = vec![0.0_f64; l_max + 1];
    let (sx, cx) = x.sin_cos();
    let inv_x = 1.0 / x;
    y[0] = -cx * inv_x;
    if l_max >= 1 {
        y[1] = -(cx * inv_x + sx) * inv_x;
        for l in 1..l_max {
            y[l + 1] = ((2 * l + 1) as f64) * inv_x * y[l] - y[l - 1];
        }
    }

    let m_top = l_max + 30 + (x.ceil() as usize);
    let mut j_back = vec![0.0_f64; m_top + 2];
    j_back[m_top] = 1e-30;
    for l in (1..=m_top).rev() {
        let prev = ((2 * l + 1) as f64) * inv_x * j_back[l] - j_back[l + 1];
        j_back[l - 1] = prev;
        if prev.abs() > 1e150 {
            let s = 1e-150;
            for v in &mut j_back[(l - 1)..=m_top] {
                *v *= s;
            }
        }
    }

    let j0_exact = sx * inv_x;
    let j1_exact = (sx * inv_x - cx) * inv_x;
    let scale = if j0_exact.abs() >= j1_exact.abs() {
        j0_exact / j_back[0]
    } else {
        j1_exact / j_back[1]
    };

    (0..=l_max)
        .map(|l| Complex64::new(j_back[l] * scale, y[l]))
        .collect()
}

pub fn legendre_p_all(l_max: usize, u: f64) -> Vec<f64> {
    let mut p = vec![0.0_f64; l_max + 1];
    p[0] = 1.0;
    if l_max >= 1 {
        p[1] = u;
        for l in 1..l_max {
            let lf = l as f64;
            p[l + 1] = ((2.0 * lf + 1.0) * u * p[l] - lf * p[l - 1]) / (lf + 1.0);
        }
    }
    p
}

pub fn truncation_order_with_diam(k: f64, eff_diam: f64, box_size: f64, digits: f64) -> usize {
    let kd = k * eff_diam;
    let raw = (kd + 1.8 * digits.powf(2.0 / 3.0) * kd.powf(1.0 / 3.0)).ceil() as usize;
    let mut l = raw.max(5);

    let d_min = 2.0 * k * box_size;
    let mut y0 = -d_min.cos() / d_min;
    let mut y1 = -(d_min.cos() / d_min + d_min.sin()) / d_min;
    let mut max_stable = 1usize;
    for ord in 2..=l {
        let y_next = ((2 * ord - 1) as f64 / d_min) * y1 - y0;
        if !y_next.is_finite() || y_next.abs() > 1e7 {
            break;
        }
        y0 = y1;
        y1 = y_next;
        max_stable = ord;
    }
    l = l.min(max_stable.max(4));
    l
}

pub fn truncation_order(k: f64, box_size: f64, digits: f64) -> usize {
    truncation_order_with_diam(k, 3.0_f64.sqrt() * box_size, box_size, digits)
}

#[derive(Debug, Clone)]
pub struct SphereGrid {
    pub order: usize,
    pub n_theta: usize,
    pub n_phi: usize,
    pub thetas: Vec<f64>,
    pub phis: Vec<f64>,
    pub dirs: Vec<Vec3>,
    pub weights: Vec<f64>,
}

impl SphereGrid {
    pub fn new(order: usize) -> Self {
        let n_theta = order + 1;
        let n_phi = 2 * (order + 1);
        let (gl_mu, gl_w) = gauss_legendre_1d(n_theta);

        let mut thetas = Vec::with_capacity(n_theta);
        let mut w_theta = Vec::with_capacity(n_theta);
        for p in 0..n_theta {
            let idx = n_theta - 1 - p;
            let mu = gl_mu[idx].clamp(-1.0, 1.0);
            thetas.push(mu.acos());
            w_theta.push(gl_w[idx]);
        }

        let d_phi = 2.0 * PI / (n_phi as f64);
        let phis: Vec<f64> = (0..n_phi).map(|q| (q as f64) * d_phi).collect();

        let mut dirs = Vec::with_capacity(n_theta * n_phi);
        let mut weights = Vec::with_capacity(n_theta * n_phi);
        for (&th, &wt) in thetas.iter().zip(&w_theta) {
            let (st, ct) = th.sin_cos();
            let wp = wt * d_phi;
            for &ph in &phis {
                let (sp, cp) = ph.sin_cos();
                dirs.push(Vec3::new(st * cp, st * sp, ct));
                weights.push(wp);
            }
        }

        Self {
            order,
            n_theta,
            n_phi,
            thetas,
            phis,
            dirs,
            weights,
        }
    }

    #[inline]
    pub fn num_dirs(&self) -> usize {
        self.n_theta * self.n_phi
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InterpTap {
    pub src: u32,
    pub phi_flip: u32,
    pub weight: f64,
}

#[derive(Debug, Clone)]
pub struct Sparse1D {
    pub n_out: usize,
    pub row_ptr: Vec<u32>,
    pub taps: Vec<InterpTap>,
}

#[derive(Debug, Clone)]
pub struct SphereInterp {
    pub n_theta_c: usize,
    pub n_phi_c: usize,
    pub n_theta_f: usize,
    pub n_phi_f: usize,
    pub phi_interp: Sparse1D,
    pub theta_interp: Sparse1D,
    pub theta_anterp: Sparse1D,
    pub phi_anterp: Sparse1D,
}

impl SphereInterp {
    pub fn build(coarse: &SphereGrid, fine: &SphereGrid) -> Self {
        let phi_interp = build_spectral_phi_interp(coarse.n_phi, fine.n_phi);
        let theta_interp = build_spectral_theta_interp(&coarse.thetas, &fine.thetas);

        let phi_anterp = transpose_sparse_1d(&phi_interp, coarse.n_phi);
        let theta_anterp = transpose_sparse_1d(&theta_interp, coarse.n_theta);

        Self {
            n_theta_c: coarse.n_theta,
            n_phi_c: coarse.n_phi,
            n_theta_f: fine.n_theta,
            n_phi_f: fine.n_phi,
            phi_interp,
            theta_interp,
            theta_anterp,
            phi_anterp,
        }
    }

    pub fn interpolate(&self, coarse_vals: &[Complex64], fine_out: &mut [Complex64]) {
        let mut mid = vec![Complex64::new(0.0, 0.0); self.n_theta_c * self.n_phi_f];
        for pt in 0..self.n_theta_c {
            let c_row = &coarse_vals[pt * self.n_phi_c..(pt + 1) * self.n_phi_c];
            let m_row = &mut mid[pt * self.n_phi_f..(pt + 1) * self.n_phi_f];
            for (qf, out) in m_row.iter_mut().enumerate() {
                let s = self.phi_interp.row_ptr[qf] as usize;
                let e = self.phi_interp.row_ptr[qf + 1] as usize;
                let mut acc = Complex64::new(0.0, 0.0);
                for tap in &self.phi_interp.taps[s..e] {
                    acc += c_row[tap.src as usize] * tap.weight;
                }
                *out = acc;
            }
        }

        let half_phi = self.n_phi_f / 2;
        for pf in 0..self.n_theta_f {
            let s = self.theta_interp.row_ptr[pf] as usize;
            let e = self.theta_interp.row_ptr[pf + 1] as usize;
            let f_row = &mut fine_out[pf * self.n_phi_f..(pf + 1) * self.n_phi_f];
            for (qf, out) in f_row.iter_mut().enumerate() {
                let mut acc = Complex64::new(0.0, 0.0);
                for tap in &self.theta_interp.taps[s..e] {
                    let q_idx = if tap.phi_flip != 0 {
                        (qf + half_phi) % self.n_phi_f
                    } else {
                        qf
                    };
                    acc += mid[tap.src as usize * self.n_phi_f + q_idx] * tap.weight;
                }
                *out = acc;
            }
        }
    }

    pub fn anterpolate_add(&self, fine_vals: &[Complex64], coarse_out: &mut [Complex64]) {
        let mut mid = vec![Complex64::new(0.0, 0.0); self.n_theta_c * self.n_phi_f];
        let half_phi = self.n_phi_f / 2;
        for pc in 0..self.n_theta_c {
            let s = self.theta_anterp.row_ptr[pc] as usize;
            let e = self.theta_anterp.row_ptr[pc + 1] as usize;
            let m_row = &mut mid[pc * self.n_phi_f..(pc + 1) * self.n_phi_f];
            for (qf, out) in m_row.iter_mut().enumerate() {
                let mut acc = Complex64::new(0.0, 0.0);
                for tap in &self.theta_anterp.taps[s..e] {
                    let q_idx = if tap.phi_flip != 0 {
                        (qf + half_phi) % self.n_phi_f
                    } else {
                        qf
                    };
                    acc += fine_vals[tap.src as usize * self.n_phi_f + q_idx] * tap.weight;
                }
                *out = acc;
            }
        }

        for pc in 0..self.n_theta_c {
            let m_row = &mid[pc * self.n_phi_f..(pc + 1) * self.n_phi_f];
            let c_row = &mut coarse_out[pc * self.n_phi_c..(pc + 1) * self.n_phi_c];
            for (qc, out) in c_row.iter_mut().enumerate() {
                let s = self.phi_anterp.row_ptr[qc] as usize;
                let e = self.phi_anterp.row_ptr[qc + 1] as usize;
                let mut acc = Complex64::new(0.0, 0.0);
                for tap in &self.phi_anterp.taps[s..e] {
                    acc += m_row[tap.src as usize] * tap.weight;
                }
                *out += acc;
            }
        }
    }
}

fn invert_real_matrix(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
                inv.swap(k * n + j, piv * n + j);
            }
        }
        let scale = 1.0 / a[k * n + k];
        for j in 0..n {
            a[k * n + j] *= scale;
            inv[k * n + j] *= scale;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let f = a[i * n + k];
            if f == 0.0 {
                continue;
            }
            for j in 0..n {
                let akj = a[k * n + j];
                let ikj = inv[k * n + j];
                a[i * n + j] -= f * akj;
                inv[i * n + j] -= f * ikj;
            }
        }
    }
    inv
}

fn build_spectral_phi_interp(n_c: usize, n_f: usize) -> Sparse1D {
    let d_c = 2.0 * PI / (n_c as f64);
    let d_f = 2.0 * PI / (n_f as f64);
    let half = n_c / 2;
    let inv_n = 1.0 / (n_c as f64);

    let mut row_ptr = Vec::with_capacity(n_f + 1);
    let mut taps = Vec::with_capacity(n_f * n_c);
    row_ptr.push(0);

    for qf in 0..n_f {
        let phi_f = (qf as f64) * d_f;
        for qc in 0..n_c {
            let delta = phi_f - (qc as f64) * d_c;
            let mut sum = 1.0 + ((half as f64) * delta).cos();
            for m in 1..half {
                sum += 2.0 * ((m as f64) * delta).cos();
            }
            let w = sum * inv_n;
            if w.abs() > 1e-15 {
                taps.push(InterpTap {
                    src: qc as u32,
                    phi_flip: 0,
                    weight: w,
                });
            }
        }
        row_ptr.push(taps.len() as u32);
    }

    Sparse1D {
        n_out: n_f,
        row_ptr,
        taps,
    }
}

fn build_spectral_theta_interp(coarse_thetas: &[f64], fine_thetas: &[f64]) -> Sparse1D {
    let n_c = coarse_thetas.len();
    let n_f = fine_thetas.len();

    let mut c_mat = vec![0.0_f64; n_c * n_c];
    let mut s_mat = vec![0.0_f64; n_c * n_c];
    for p in 0..n_c {
        let th = coarse_thetas[p];
        for n in 0..n_c {
            c_mat[p * n_c + n] = ((n as f64) * th).cos();
            s_mat[p * n_c + n] = (((n + 1) as f64) * th).sin();
        }
    }
    let c_inv = invert_real_matrix(c_mat, n_c);
    let s_inv = invert_real_matrix(s_mat, n_c);

    let mut row_ptr = Vec::with_capacity(n_f + 1);
    let mut taps = Vec::with_capacity(n_f * 2 * n_c);
    row_ptr.push(0);

    for &th_f in fine_thetas {
        let mut c_row = vec![0.0_f64; n_c];
        let mut s_row = vec![0.0_f64; n_c];
        for n in 0..n_c {
            c_row[n] = ((n as f64) * th_f).cos();
            s_row[n] = (((n + 1) as f64) * th_f).sin();
        }

        for pc in 0..n_c {
            let mut w_even = 0.0_f64;
            let mut w_odd = 0.0_f64;
            for n in 0..n_c {
                w_even += c_row[n] * c_inv[n * n_c + pc];
                w_odd += s_row[n] * s_inv[n * n_c + pc];
            }
            let w_same = 0.5 * (w_even + w_odd);
            let w_flip = 0.5 * (w_even - w_odd);
            if w_same.abs() > 1e-15 {
                taps.push(InterpTap {
                    src: pc as u32,
                    phi_flip: 0,
                    weight: w_same,
                });
            }
            if w_flip.abs() > 1e-15 {
                taps.push(InterpTap {
                    src: pc as u32,
                    phi_flip: 1,
                    weight: w_flip,
                });
            }
        }
        row_ptr.push(taps.len() as u32);
    }

    Sparse1D {
        n_out: n_f,
        row_ptr,
        taps,
    }
}

fn transpose_sparse_1d(fwd: &Sparse1D, n_in: usize) -> Sparse1D {
    let mut buckets: Vec<Vec<InterpTap>> = vec![Vec::new(); n_in];
    for row in 0..fwd.n_out {
        let s = fwd.row_ptr[row] as usize;
        let e = fwd.row_ptr[row + 1] as usize;
        for tap in &fwd.taps[s..e] {
            buckets[tap.src as usize].push(InterpTap {
                src: row as u32,
                phi_flip: tap.phi_flip,
                weight: tap.weight,
            });
        }
    }

    let mut row_ptr = Vec::with_capacity(n_in + 1);
    let mut taps = Vec::with_capacity(fwd.taps.len());
    row_ptr.push(0);
    for bucket in buckets {
        taps.extend(bucket);
        row_ptr.push(taps.len() as u32);
    }

    Sparse1D {
        n_out: n_in,
        row_ptr,
        taps,
    }
}

#[derive(Debug, Clone)]
pub struct MlfmmLevelPlan {
    pub level: usize,
    pub grid: SphereGrid,
    pub translators: Vec<Complex64>,
    pub interp_from_child: Option<SphereInterp>,
}

#[derive(Debug, Clone)]
pub struct MlfmmPlan {
    pub k: f64,
    pub leaf_level: usize,
    pub levels: Vec<MlfmmLevelPlan>,
}

impl MlfmmPlan {
    pub fn build(octree: &Octree, k: f64, leaf_level: usize, digits: f64) -> Self {
        assert!(leaf_level >= 2 && leaf_level < octree.levels.len());

        let mut grids = Vec::with_capacity(leaf_level - 1);
        for l in 2..=leaf_level {
            let lvl = &octree.levels[l];
            let eff_diam = (2.0 * lvl.max_elem_radius).max(3.0_f64.sqrt() * lvl.box_size);
            let order = truncation_order_with_diam(k, eff_diam, lvl.box_size, digits);
            grids.push(SphereGrid::new(order));
        }

        let prefactor = Complex64::new(0.0, k / (16.0 * PI * PI));

        let mut level_plans = Vec::with_capacity(leaf_level - 1);
        for idx in 0..grids.len() {
            let l = idx + 2;
            let grid = &grids[idx];
            let oct_lvl = &octree.levels[l];
            let k_dirs = grid.num_dirs();
            let l_ord = grid.order;
            let a_l = oct_lvl.box_size;

            let shifts = &oct_lvl.unique_shifts;
            let translators_per_shift: Vec<Vec<Complex64>> = shifts
                .par_iter()
                .map(|&[dx, dy, dz]| {
                    let d = Vec3::new(dx as f64 * a_l, dy as f64 * a_l, dz as f64 * a_l);
                    let d_norm = d.norm();
                    let d_hat = d * (1.0 / d_norm);
                    let hankel = spherical_hankel_1(l_ord, k * d_norm);

                    let mut coeffs = Vec::with_capacity(l_ord + 1);
                    let mut i_pow = Complex64::new(1.0, 0.0);
                    for (ord, &h_val) in hankel.iter().enumerate() {
                        coeffs.push(i_pow * ((2 * ord + 1) as f64) * h_val);
                        i_pow = Complex64::new(-i_pow.im, i_pow.re);
                    }

                    let mut out = Vec::with_capacity(k_dirs);
                    for m in 0..k_dirs {
                        let u = grid.dirs[m].dot(d_hat).clamp(-1.0, 1.0);
                        let p_vals = legendre_p_all(l_ord, u);
                        let mut sum = Complex64::new(0.0, 0.0);
                        for ord in 0..=l_ord {
                            sum += coeffs[ord] * p_vals[ord];
                        }
                        out.push(prefactor * grid.weights[m] * sum);
                    }
                    out
                })
                .collect();

            let mut translators = Vec::with_capacity(shifts.len() * k_dirs);
            for chunk in translators_per_shift {
                translators.extend(chunk);
            }

            let interp_from_child = if idx + 1 < grids.len() {
                Some(SphereInterp::build(&grids[idx + 1], grid))
            } else {
                None
            };

            level_plans.push(MlfmmLevelPlan {
                level: l,
                grid: grid.clone(),
                translators,
                interp_from_child,
            });
        }

        Self {
            k,
            leaf_level,
            levels: level_plans,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FOUR_PI;

    #[test]
    fn spherical_hankel_matches_closed_form() {
        for x in [0.5, 2.0, 10.0, 35.0] {
            let h = spherical_hankel_1(2, x);
            let eix = Complex64::new(x.cos(), x.sin());
            let h0 = eix / Complex64::new(0.0, x);
            let h1 = -eix * Complex64::new(1.0, 1.0 / x) / x;
            let h2 =
                Complex64::new(0.0, 1.0) * eix * Complex64::new(1.0 - 3.0 / (x * x), 3.0 / x) / x;
            assert!((h[0] - h0).norm() / h0.norm() < 1e-13);
            assert!((h[1] - h1).norm() / h1.norm() < 1e-13);
            assert!((h[2] - h2).norm() / h2.norm() < 1e-13);
        }
    }

    #[test]
    fn sphere_interp_is_exact_adjoint() {
        let coarse = SphereGrid::new(8);
        let fine = SphereGrid::new(15);
        let interp = SphereInterp::build(&coarse, &fine);

        let m: Vec<Complex64> = (0..coarse.num_dirs())
            .map(|i| Complex64::new((i as f64 * 0.17).sin(), (i as f64 * 0.31).cos()))
            .collect();
        let l: Vec<Complex64> = (0..fine.num_dirs())
            .map(|i| Complex64::new((i as f64 * 0.23).cos(), (i as f64 * 0.41).sin()))
            .collect();

        let mut im = vec![Complex64::new(0.0, 0.0); fine.num_dirs()];
        interp.interpolate(&m, &mut im);
        let mut itl = vec![Complex64::new(0.0, 0.0); coarse.num_dirs()];
        interp.anterpolate_add(&l, &mut itl);

        let lhs: Complex64 = l.iter().zip(&im).map(|(&a, &b)| a * b).sum();
        let rhs: Complex64 = itl.iter().zip(&m).map(|(&a, &b)| a * b).sum();
        let rel = (lhs - rhs).norm() / lhs.norm();
        assert!(rel < 1e-14, "adjoint rel err = {rel:.3e}");

        // Bandlimited plane wave exp(i * v . s) with |v| = 4 on order 12 -> 24
        let c12 = SphereGrid::new(12);
        let f24 = SphereGrid::new(24);
        let i12 = SphereInterp::build(&c12, &f24);
        let v = Vec3::new(2.1, -1.7, 2.9);
        let src: Vec<Complex64> = c12
            .dirs
            .iter()
            .map(|&s| {
                let p = s.dot(v);
                Complex64::new(p.cos(), p.sin())
            })
            .collect();
        let mut dst = vec![Complex64::new(0.0, 0.0); f24.num_dirs()];
        i12.interpolate(&src, &mut dst);
        let max_err = f24
            .dirs
            .iter()
            .zip(&dst)
            .map(|(&s, &val)| {
                let p = s.dot(v);
                (val - Complex64::new(p.cos(), p.sin())).norm()
            })
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-5, "spectral interp err = {max_err:.3e}");
    }

    #[test]
    fn diagonal_translation_matches_exact_burton_miller_kernel() {
        let k = 120.0;
        let a = 0.025;
        let c_x = Vec3::new(0.0, 0.0, 0.0);
        let c_y = Vec3::new(2.0 * a, a, -a);
        let x = c_x + Vec3::new(0.006, -0.005, 0.004);
        let y = c_y + Vec3::new(-0.005, 0.007, -0.003);
        let nx = Vec3::new(0.3, -0.8, 0.5).normalized();
        let ny = Vec3::new(-0.6, 0.4, 0.7).normalized();

        let order = truncation_order(k, a, 5.0);
        let grid = SphereGrid::new(order);
        let d = c_y - c_x;
        let d_norm = d.norm();
        let d_hat = d * (1.0 / d_norm);
        let hankel = spherical_hankel_1(order, k * d_norm);
        let prefactor = Complex64::new(0.0, k / (16.0 * PI * PI));

        let mut fmm_val = Complex64::new(0.0, 0.0);
        for m in 0..grid.num_dirs() {
            let s = grid.dirs[m];
            let p_vals = legendre_p_all(order, s.dot(d_hat).clamp(-1.0, 1.0));
            let mut t_sum = Complex64::new(0.0, 0.0);
            let mut i_pow = Complex64::new(1.0, 0.0);
            for ord in 0..=order {
                t_sum += i_pow * ((2 * ord + 1) as f64) * hankel[ord] * p_vals[ord];
                i_pow = Complex64::new(-i_pow.im, i_pow.re);
            }
            let t_tilde = prefactor * grid.weights[m] * t_sum;

            let ph_y = k * s.dot(y - c_y);
            let rad = Complex64::new(0.0, k * s.dot(ny)) * Complex64::new(ph_y.cos(), ph_y.sin());

            let ph_x = -k * s.dot(x - c_x);
            let rec = (1.0 + s.dot(nx)) * Complex64::new(ph_x.cos(), ph_x.sin());

            fmm_val += rec * t_tilde * rad;
        }

        let diff = y - x;
        let r = diff.norm();
        let inv_r = 1.0 / r;
        let u = diff * inv_r;
        let zg = Complex64::new((k * r).cos(), (k * r).sin()) * (inv_r / FOUR_PI);
        let dg = zg * Complex64::new(-inv_r, k);
        let dr_dny = u.dot(ny);
        let dr_dnx = -u.dot(nx);
        let h = dg * dr_dny;
        let rq = dr_dny * dr_dnx;
        let nx_ny = nx.dot(ny);
        let inv_r2 = inv_r * inv_r;
        let e = zg
            * Complex64::new(
                (3.0 * inv_r2 - k * k) * rq + nx_ny * inv_r2,
                -k * inv_r * (3.0 * rq + nx_ny),
            );
        let exact = h + e * Complex64::new(0.0, 1.0 / k);

        let rel = (fmm_val - exact).norm() / exact.norm();
        assert!(rel < 1e-4, "fmm={fmm_val} exact={exact} rel={rel:.3e}");
    }
}
