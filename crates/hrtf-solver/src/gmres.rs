use hrtf_gpu::{ComputeBackend, GpuError, PrecisionMode};
use num_complex::Complex64;
use rayon::prelude::*;

const CHUNK_LEN: usize = 1024;

#[derive(Debug, Clone)]
pub struct GmresResult {
    pub solutions: Vec<Vec<Complex64>>,
    pub iterations: Vec<usize>,
    pub rel_residuals: Vec<f64>,
}

/// Reusable workspace across frequencies to avoid repeated large allocations and page faults.
#[derive(Default)]
pub struct GmresWorkspace {
    basis_pool: Vec<Vec<Complex64>>,
    packed_in: Vec<Complex64>,
    packed_out: Vec<Complex64>,
    chunk_scratch: Vec<Complex64>,
}

impl GmresWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn take_vec(&mut self, n: usize) -> Vec<Complex64> {
        if let Some(mut v) = self.basis_pool.pop() {
            if v.len() != n {
                v.resize(n, Complex64::new(0.0, 0.0));
            }
            v
        } else {
            vec![Complex64::new(0.0, 0.0); n]
        }
    }

    fn recycle_vecs(&mut self, vecs: &mut Vec<Vec<Complex64>>) {
        self.basis_pool.append(vecs);
    }
}

struct RhsState {
    x: Vec<Complex64>,
    b: Vec<Complex64>,
    b_norm: f64,
    v_basis: Vec<Vec<Complex64>>,
    h: Vec<Complex64>,
    cs: Vec<Complex64>,
    sn: Vec<Complex64>,
    g: Vec<Complex64>,
    k_done: usize,
    total_iters: usize,
    rel_err: f64,
    converged: bool,
    initial_r: Option<(Vec<Complex64>, f64)>,
}

#[inline]
fn norm_sqr_serial(v: &[Complex64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks, rem) = v.as_chunks::<4>();
    for ch in chunks {
        s0 += ch[0].re * ch[0].re + ch[0].im * ch[0].im;
        s1 += ch[1].re * ch[1].re + ch[1].im * ch[1].im;
        s2 += ch[2].re * ch[2].re + ch[2].im * ch[2].im;
        s3 += ch[3].re * ch[3].re + ch[3].im * ch[3].im;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for c in rem {
        s += c.re * c.re + c.im * c.im;
    }
    s
}

fn norm2(v: &[Complex64]) -> f64 {
    v.par_chunks(CHUNK_LEN)
        .map(norm_sqr_serial)
        .sum::<f64>()
        .sqrt()
}

#[inline]
fn dot_conj_serial(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let mut r0 = 0.0_f64;
    let mut i0 = 0.0_f64;
    let mut r1 = 0.0_f64;
    let mut i1 = 0.0_f64;
    let mut r2 = 0.0_f64;
    let mut i2 = 0.0_f64;
    let mut r3 = 0.0_f64;
    let mut i3 = 0.0_f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        r0 += xa[0].re * xb[0].re + xa[0].im * xb[0].im;
        i0 += xa[0].im * xb[0].re - xa[0].re * xb[0].im;
        r1 += xa[1].re * xb[1].re + xa[1].im * xb[1].im;
        i1 += xa[1].im * xb[1].re - xa[1].re * xb[1].im;
        r2 += xa[2].re * xb[2].re + xa[2].im * xb[2].im;
        i2 += xa[2].im * xb[2].re - xa[2].re * xb[2].im;
        r3 += xa[3].re * xb[3].re + xa[3].im * xb[3].im;
        i3 += xa[3].im * xb[3].re - xa[3].re * xb[3].im;
    }
    let mut re = (r0 + r1) + (r2 + r3);
    let mut im = (i0 + i1) + (i2 + i3);
    for (ai, bi) in ra.iter().zip(rb.iter()) {
        re += ai.re * bi.re + ai.im * bi.im;
        im += ai.im * bi.re - ai.re * bi.im;
    }
    Complex64::new(re, im)
}

#[inline]
fn axpy_sub_serial(w: &mut [Complex64], v: &[Complex64], d: Complex64) {
    let dr = d.re;
    let di = d.im;
    let (w_chunks, w_rem) = w.as_chunks_mut::<4>();
    let (v_chunks, v_rem) = v.as_chunks::<4>();
    for (xw, xv) in w_chunks.iter_mut().zip(v_chunks.iter()) {
        xw[0].re -= dr * xv[0].re - di * xv[0].im;
        xw[0].im -= dr * xv[0].im + di * xv[0].re;
        xw[1].re -= dr * xv[1].re - di * xv[1].im;
        xw[1].im -= dr * xv[1].im + di * xv[1].re;
        xw[2].re -= dr * xv[2].re - di * xv[2].im;
        xw[2].im -= dr * xv[2].im + di * xv[2].re;
        xw[3].re -= dr * xv[3].re - di * xv[3].im;
        xw[3].im -= dr * xv[3].im + di * xv[3].re;
    }
    for (wi, vi) in w_rem.iter_mut().zip(v_rem.iter()) {
        wi.re -= dr * vi.re - di * vi.im;
        wi.im -= dr * vi.im + di * vi.re;
    }
}

fn cgs_pass(
    w: &mut [Complex64],
    basis: &[Vec<Complex64>],
    dots: &mut [Complex64],
    chunk_scratch: &mut [Complex64],
    compute_w_norm_before: bool,
) -> (f64, f64) {
    let k = basis.len();
    let n = w.len();
    let num_chunks = n.div_ceil(CHUNK_LEN);
    let stride = k + 1;

    chunk_scratch[..num_chunks * stride]
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(c, out)| {
            let start = c * CHUNK_LEN;
            let end = (start + CHUNK_LEN).min(n);
            let w_chunk = &w[start..end];
            if compute_w_norm_before {
                out[k] = Complex64::new(norm_sqr_serial(w_chunk), 0.0);
            }
            for (i, v) in basis.iter().enumerate() {
                out[i] = dot_conj_serial(w_chunk, &v[start..end]);
            }
        });

    dots[..k].fill(Complex64::new(0.0, 0.0));
    let mut w_norm_before_sq = 0.0_f64;
    for c in 0..num_chunks {
        let base = c * stride;
        if compute_w_norm_before {
            w_norm_before_sq += chunk_scratch[base + k].re;
        }
        for i in 0..k {
            dots[i] += chunk_scratch[base + i];
        }
    }

    let w_norm_after_sq: f64 = w
        .par_chunks_mut(CHUNK_LEN)
        .enumerate()
        .map(|(c, w_chunk)| {
            let start = c * CHUNK_LEN;
            let end = start + w_chunk.len();
            for (i, v) in basis.iter().enumerate() {
                axpy_sub_serial(w_chunk, &v[start..end], dots[i]);
            }
            norm_sqr_serial(w_chunk)
        })
        .sum();

    (w_norm_before_sq, w_norm_after_sq)
}

pub fn solve_gmres_multi_rhs(
    backend: &mut dyn ComputeBackend,
    rhs_list: &[Vec<Complex64>],
    initial_guesses: Option<&[Vec<Complex64>]>,
    precision: PrecisionMode,
    restart: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GmresResult, GpuError> {
    let mut ws = GmresWorkspace::new();
    solve_gmres_multi_rhs_with_workspace(
        backend,
        rhs_list,
        initial_guesses,
        precision,
        restart,
        max_iters,
        tol,
        &mut ws,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_gmres_multi_rhs_with_workspace(
    backend: &mut dyn ComputeBackend,
    rhs_list: &[Vec<Complex64>],
    initial_guesses: Option<&[Vec<Complex64>]>,
    precision: PrecisionMode,
    restart: usize,
    max_iters: usize,
    tol: f64,
    ws: &mut GmresWorkspace,
) -> Result<GmresResult, GpuError> {
    let num_rhs = rhs_list.len();
    assert!(num_rhs == 1 || num_rhs == 2);
    let n = rhs_list[0].len();
    let num_chunks = n.div_ceil(CHUNK_LEN);

    let mut states: Vec<RhsState> = rhs_list
        .iter()
        .map(|b| {
            let b_norm = norm2(b);
            RhsState {
                x: vec![Complex64::new(0.0, 0.0); n],
                b: b.clone(),
                b_norm,
                v_basis: Vec::with_capacity(restart + 1),
                h: vec![Complex64::new(0.0, 0.0); (restart + 1) * restart],
                cs: vec![Complex64::new(0.0, 0.0); restart],
                sn: vec![Complex64::new(0.0, 0.0); restart],
                g: vec![Complex64::new(0.0, 0.0); restart + 1],
                k_done: 0,
                total_iters: 0,
                rel_err: if b_norm == 0.0 { 0.0 } else { 1.0 },
                converged: b_norm == 0.0,
                initial_r: None,
            }
        })
        .collect();

    let use_gpu_gmres = backend.supports_gpu_gmres();
    if ws.packed_in.len() < n * num_rhs {
        ws.packed_in.resize(n * num_rhs, Complex64::new(0.0, 0.0));
    }
    if ws.packed_out.len() < n * num_rhs {
        ws.packed_out.resize(n * num_rhs, Complex64::new(0.0, 0.0));
    }
    if !use_gpu_gmres {
        let need_scratch = num_chunks * (restart + 2);
        if ws.chunk_scratch.len() < need_scratch {
            ws.chunk_scratch
                .resize(need_scratch, Complex64::new(0.0, 0.0));
        }
    }

    if let Some(guesses) = initial_guesses {
        if guesses.len() == num_rhs && guesses.iter().all(|g| g.len() == n) {
            if num_rhs == 1 {
                backend.apply_raw_matvec(&guesses[0], 1, precision, &mut ws.packed_out[..n])?;
            } else {
                for (r_idx, guess) in guesses.iter().enumerate() {
                    ws.packed_in[r_idx * n..(r_idx + 1) * n].copy_from_slice(guess);
                }
                backend.apply_raw_matvec(
                    &ws.packed_in[..num_rhs * n],
                    num_rhs,
                    precision,
                    &mut ws.packed_out[..num_rhs * n],
                )?;
            }
            for (r_idx, st) in states.iter_mut().enumerate() {
                if st.converged {
                    continue;
                }
                let mut r = ws.take_vec(n);
                let ax = &ws.packed_out[r_idx * n..(r_idx + 1) * n];
                let res_sq: f64 = r
                    .par_chunks_mut(CHUNK_LEN)
                    .enumerate()
                    .map(|(c, rc)| {
                        let start = c * CHUNK_LEN;
                        let end = start + rc.len();
                        let mut sq = 0.0;
                        for ((ri, &bi), &axi) in
                            rc.iter_mut().zip(&st.b[start..end]).zip(&ax[start..end])
                        {
                            let d = bi - axi;
                            *ri = d;
                            sq += d.re * d.re + d.im * d.im;
                        }
                        sq
                    })
                    .sum();
                let res_norm = res_sq.sqrt();
                if res_norm < st.b_norm {
                    st.x.copy_from_slice(&guesses[r_idx]);
                    st.rel_err = res_norm / st.b_norm;
                    if st.rel_err <= tol {
                        st.converged = true;
                        ws.basis_pool.push(r);
                    } else {
                        st.initial_r = Some((r, res_norm));
                    }
                } else {
                    ws.basis_pool.push(r);
                }
            }
        }
    }

    let mut dots_buf = vec![Complex64::new(0.0, 0.0); restart + 1];
    let mut dots2_buf = vec![Complex64::new(0.0, 0.0); restart + 1];

    loop {
        let active_indices: Vec<usize> = states
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| (!s.converged && s.total_iters < max_iters).then_some(idx))
            .collect();
        if active_indices.is_empty() {
            break;
        }

        let need_matvec: Vec<usize> = active_indices
            .iter()
            .copied()
            .filter(|&idx| {
                states[idx].initial_r.is_none() && states[idx].x.iter().any(|c| c.norm_sqr() > 0.0)
            })
            .collect();

        if !need_matvec.is_empty() {
            let k_mv = need_matvec.len();
            if k_mv == 1 {
                backend.apply_raw_matvec(
                    &states[need_matvec[0]].x,
                    1,
                    precision,
                    &mut ws.packed_out[..n],
                )?;
            } else {
                for (slot, &idx) in need_matvec.iter().enumerate() {
                    ws.packed_in[slot * n..(slot + 1) * n].copy_from_slice(&states[idx].x);
                }
                backend.apply_raw_matvec(
                    &ws.packed_in[..k_mv * n],
                    k_mv,
                    precision,
                    &mut ws.packed_out[..k_mv * n],
                )?;
            }
        }

        let mut cycle_active = Vec::new();
        for &idx in &active_indices {
            let st = &mut states[idx];
            let (mut r, beta) = if let Some(cached) = st.initial_r.take() {
                cached
            } else if let Some(slot) = need_matvec.iter().position(|&id| id == idx) {
                let mut r_vec = ws.take_vec(n);
                let ax = &ws.packed_out[slot * n..(slot + 1) * n];
                let sq: f64 = r_vec
                    .par_chunks_mut(CHUNK_LEN)
                    .enumerate()
                    .map(|(c, rc)| {
                        let start = c * CHUNK_LEN;
                        let end = start + rc.len();
                        let mut s = 0.0;
                        for ((ri, &bi), &axi) in
                            rc.iter_mut().zip(&st.b[start..end]).zip(&ax[start..end])
                        {
                            let d = bi - axi;
                            *ri = d;
                            s += d.re * d.re + d.im * d.im;
                        }
                        s
                    })
                    .sum();
                (r_vec, sq.sqrt())
            } else {
                let mut r_vec = ws.take_vec(n);
                r_vec.copy_from_slice(&st.b);
                (r_vec, st.b_norm)
            };

            st.rel_err = beta / st.b_norm;
            if st.rel_err <= tol {
                st.converged = true;
                ws.basis_pool.push(r);
                continue;
            }
            ws.recycle_vecs(&mut st.v_basis);
            let inv_beta = 1.0 / beta;
            r.par_chunks_mut(CHUNK_LEN).for_each(|rc| {
                for c in rc {
                    c.re *= inv_beta;
                    c.im *= inv_beta;
                }
            });
            st.v_basis.push(r);
            st.h.fill(Complex64::new(0.0, 0.0));
            st.g.fill(Complex64::new(0.0, 0.0));
            st.g[0] = Complex64::new(beta, 0.0);
            st.k_done = 0;
            cycle_active.push(idx);
        }

        if cycle_active.is_empty() {
            break;
        }

        let m_limit = cycle_active
            .iter()
            .map(|&idx| restart.min(max_iters - states[idx].total_iters))
            .max()
            .unwrap_or(0);

        if use_gpu_gmres {
            {
                let v0_refs: Vec<&[Complex64]> = cycle_active
                    .iter()
                    .map(|&idx| states[idx].v_basis[0].as_slice())
                    .collect();
                backend.gmres_begin_cycle(&v0_refs, &cycle_active, restart, num_rhs)?;
            }
            for &idx in &cycle_active {
                ws.recycle_vecs(&mut states[idx].v_basis);
            }

            let mut h_cols: Vec<Vec<Complex64>> = (0..num_rhs)
                .map(|_| Vec::with_capacity(restart + 2))
                .collect();

            for j in 0..m_limit {
                let step_active: Vec<usize> = cycle_active
                    .iter()
                    .copied()
                    .filter(|&idx| !states[idx].converged && states[idx].total_iters < max_iters)
                    .collect();
                if step_active.is_empty() {
                    break;
                }
                let s_cnt = step_active.len();
                backend.gmres_arnoldi_step(j, &step_active, precision, &mut h_cols[..s_cnt])?;

                for (slot, &idx) in step_active.iter().enumerate() {
                    let st = &mut states[idx];
                    let col = &h_cols[slot];
                    for (i, &val) in col.iter().enumerate().take(j + 1) {
                        st.h[i * restart + j] = val;
                    }
                    st.h[(j + 1) * restart + j] = col[j + 1];

                    for i in 0..j {
                        let tmp = st.cs[i].conj() * st.h[i * restart + j]
                            + st.sn[i].conj() * st.h[(i + 1) * restart + j];
                        st.h[(i + 1) * restart + j] = -st.sn[i] * st.h[i * restart + j]
                            + st.cs[i] * st.h[(i + 1) * restart + j];
                        st.h[i * restart + j] = tmp;
                    }

                    let hjj = st.h[j * restart + j];
                    let hj1j = st.h[(j + 1) * restart + j];
                    let denom = (hjj.norm_sqr() + hj1j.norm_sqr()).sqrt();
                    if denom > 0.0 {
                        st.cs[j] = hjj / denom;
                        st.sn[j] = hj1j / denom;
                    } else {
                        st.cs[j] = Complex64::new(1.0, 0.0);
                        st.sn[j] = Complex64::new(0.0, 0.0);
                    }

                    st.h[j * restart + j] = st.cs[j].conj() * hjj + st.sn[j].conj() * hj1j;
                    st.h[(j + 1) * restart + j] = Complex64::new(0.0, 0.0);

                    let gj = st.g[j];
                    st.g[j] = st.cs[j].conj() * gj;
                    st.g[j + 1] = -st.sn[j] * gj;

                    st.total_iters += 1;
                    st.k_done = j + 1;
                    st.rel_err = st.g[j + 1].norm() / st.b_norm;
                    if st.rel_err <= tol {
                        st.converged = true;
                    }
                }
            }

            let u_cnt = cycle_active.len();
            let mut y_vecs: Vec<Vec<Complex64>> = Vec::with_capacity(u_cnt);
            for &idx in &cycle_active {
                let st = &states[idx];
                let k_done = st.k_done;
                let mut y = vec![Complex64::new(0.0, 0.0); k_done];
                for i in (0..k_done).rev() {
                    let mut sum = st.g[i];
                    for (j, &yj) in y.iter().enumerate().take(k_done).skip(i + 1) {
                        sum -= st.h[i * restart + j] * yj;
                    }
                    y[i] = sum / st.h[i * restart + i];
                }
                y_vecs.push(y);
            }
            let y_refs: Vec<&[Complex64]> = y_vecs.iter().map(|v| v.as_slice()).collect();
            backend.gmres_finish_cycle(&y_refs, &cycle_active, &mut ws.packed_out[..u_cnt * n])?;
            for (slot, &idx) in cycle_active.iter().enumerate() {
                let dx = &ws.packed_out[slot * n..(slot + 1) * n];
                states[idx]
                    .x
                    .par_chunks_mut(CHUNK_LEN)
                    .enumerate()
                    .for_each(|(c, xc)| {
                        let start = c * CHUNK_LEN;
                        let end = start + xc.len();
                        for (xi, &dxi) in xc.iter_mut().zip(&dx[start..end]) {
                            *xi += dxi;
                        }
                    });
            }
            continue;
        }

        for j in 0..m_limit {
            let step_active: Vec<usize> = cycle_active
                .iter()
                .copied()
                .filter(|&idx| !states[idx].converged && states[idx].total_iters < max_iters)
                .collect();
            if step_active.is_empty() {
                break;
            }
            let s_cnt = step_active.len();
            let mut single_w: Option<Vec<Complex64>> = None;
            if s_cnt == 1 {
                let idx = step_active[0];
                let mut w_buf = ws.take_vec(n);
                backend.apply_preconditioned_matvec(
                    &states[idx].v_basis[j],
                    1,
                    precision,
                    &mut w_buf,
                )?;
                single_w = Some(w_buf);
            } else {
                for (slot, &idx) in step_active.iter().enumerate() {
                    ws.packed_in[slot * n..(slot + 1) * n].copy_from_slice(&states[idx].v_basis[j]);
                }
                backend.apply_preconditioned_matvec(
                    &ws.packed_in[..s_cnt * n],
                    s_cnt,
                    precision,
                    &mut ws.packed_out[..s_cnt * n],
                )?;
            }

            for (slot, &idx) in step_active.iter().enumerate() {
                let st = &mut states[idx];
                let mut w = if let Some(w_buf) = single_w.take() {
                    w_buf
                } else {
                    let mut w_buf = ws.take_vec(n);
                    w_buf.copy_from_slice(&ws.packed_out[slot * n..(slot + 1) * n]);
                    w_buf
                };
                let basis_len = j + 1;

                let (w_norm_before_sq, mut w_norm_sq) = cgs_pass(
                    &mut w,
                    &st.v_basis[..basis_len],
                    &mut dots_buf[..basis_len],
                    &mut ws.chunk_scratch,
                    true,
                );
                for (i, &d) in dots_buf.iter().enumerate().take(basis_len) {
                    st.h[i * restart + j] = d;
                }

                if w_norm_sq < 0.5 * w_norm_before_sq {
                    let (_, sq2) = cgs_pass(
                        &mut w,
                        &st.v_basis[..basis_len],
                        &mut dots2_buf[..basis_len],
                        &mut ws.chunk_scratch,
                        false,
                    );
                    w_norm_sq = sq2;
                    for (i, &d) in dots2_buf.iter().enumerate().take(basis_len) {
                        st.h[i * restart + j] += d;
                    }
                }

                let h_next = w_norm_sq.sqrt();
                st.h[(j + 1) * restart + j] = Complex64::new(h_next, 0.0);
                if h_next > 1e-15 {
                    let inv_h = 1.0 / h_next;
                    w.par_chunks_mut(CHUNK_LEN).for_each(|wc| {
                        for c in wc {
                            c.re *= inv_h;
                            c.im *= inv_h;
                        }
                    });
                    st.v_basis.push(w);
                } else {
                    w.fill(Complex64::new(0.0, 0.0));
                    st.v_basis.push(w);
                }

                for i in 0..j {
                    let tmp = st.cs[i].conj() * st.h[i * restart + j]
                        + st.sn[i].conj() * st.h[(i + 1) * restart + j];
                    st.h[(i + 1) * restart + j] =
                        -st.sn[i] * st.h[i * restart + j] + st.cs[i] * st.h[(i + 1) * restart + j];
                    st.h[i * restart + j] = tmp;
                }

                let hjj = st.h[j * restart + j];
                let hj1j = st.h[(j + 1) * restart + j];
                let denom = (hjj.norm_sqr() + hj1j.norm_sqr()).sqrt();
                if denom > 0.0 {
                    st.cs[j] = hjj / denom;
                    st.sn[j] = hj1j / denom;
                } else {
                    st.cs[j] = Complex64::new(1.0, 0.0);
                    st.sn[j] = Complex64::new(0.0, 0.0);
                }

                st.h[j * restart + j] = st.cs[j].conj() * hjj + st.sn[j].conj() * hj1j;
                st.h[(j + 1) * restart + j] = Complex64::new(0.0, 0.0);

                let gj = st.g[j];
                st.g[j] = st.cs[j].conj() * gj;
                st.g[j + 1] = -st.sn[j] * gj;

                st.total_iters += 1;
                st.k_done = j + 1;
                st.rel_err = st.g[j + 1].norm() / st.b_norm;
                if st.rel_err <= tol {
                    st.converged = true;
                }
            }
        }

        let u_cnt = cycle_active.len();
        for (slot, &idx) in cycle_active.iter().enumerate() {
            let st = &states[idx];
            let k_done = st.k_done;
            let mut y = vec![Complex64::new(0.0, 0.0); k_done];
            for i in (0..k_done).rev() {
                let mut sum = st.g[i];
                for (j, &yj) in y.iter().enumerate().take(k_done).skip(i + 1) {
                    sum -= st.h[i * restart + j] * yj;
                }
                y[i] = sum / st.h[i * restart + i];
            }

            let dst = &mut ws.packed_in[slot * n..(slot + 1) * n];
            dst.par_chunks_mut(CHUNK_LEN)
                .enumerate()
                .for_each(|(c, dc)| {
                    let start = c * CHUNK_LEN;
                    let end = start + dc.len();
                    dc.fill(Complex64::new(0.0, 0.0));
                    for (j, &yj) in y.iter().enumerate() {
                        let yr = yj.re;
                        let yi = yj.im;
                        for (di, vi) in dc.iter_mut().zip(&st.v_basis[j][start..end]) {
                            di.re += yr * vi.re - yi * vi.im;
                            di.im += yr * vi.im + yi * vi.re;
                        }
                    }
                });
        }

        backend.apply_preconditioner(
            &ws.packed_in[..u_cnt * n],
            u_cnt,
            &mut ws.packed_out[..u_cnt * n],
        )?;
        for (slot, &idx) in cycle_active.iter().enumerate() {
            let dx = &ws.packed_out[slot * n..(slot + 1) * n];
            states[idx]
                .x
                .par_chunks_mut(CHUNK_LEN)
                .enumerate()
                .for_each(|(c, xc)| {
                    let start = c * CHUNK_LEN;
                    let end = start + xc.len();
                    for (xi, &dxi) in xc.iter_mut().zip(&dx[start..end]) {
                        *xi += dxi;
                    }
                });
        }
    }

    for st in &mut states {
        ws.recycle_vecs(&mut st.v_basis);
        if let Some((r, _)) = st.initial_r.take() {
            ws.basis_pool.push(r);
        }
    }

    let iterations: Vec<usize> = states.iter().map(|s| s.total_iters).collect();
    let rel_residuals: Vec<f64> = states.iter().map(|s| s.rel_err).collect();
    let solutions: Vec<Vec<Complex64>> = states.into_iter().map(|s| s.x).collect();
    Ok(GmresResult {
        solutions,
        iterations,
        rel_residuals,
    })
}
