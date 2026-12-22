use crate::backend::{ComputeBackend, DeviceInfo, PrecisionMode};
use crate::error::GpuError;
use crate::near_field::{invert_block_jacobi, NearFieldPattern, NEAR_PREC_OMEGA, NEAR_PREC_SWEEPS};
use hrtf_core::bem::{burton_miller_beta, regular_integrals, singular_integrals};
use hrtf_core::fmm::MlfmmPlan;
use hrtf_core::octree::Octree;
use hrtf_core::quadrature::{triangle_point, Subelement, TRI_GAUSS_4};
use hrtf_core::types::{BoundaryCondition, Mesh, Vec3, FOUR_PI};
use num_complex::Complex64;
use rayon::prelude::*;

pub struct CpuBackend {
    info: DeviceInfo,
    mesh: Option<Mesh>,
    near: Option<NearFieldPattern>,
    eval_points: Vec<Vec3>,
    bcs: Vec<BoundaryCondition>,
    k: f64,
    near_vals: Vec<Complex64>,
    inv_blocks: Vec<Complex64>,
    mlfmm: Option<(Octree, MlfmmPlan)>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            info: DeviceInfo {
                name: format!("CPU Rayon ({} threads)", rayon::current_num_threads()),
                is_gpu: false,
                unified_memory: true,
                device_local_bytes: 0,
                fp64_supported: true,
                subgroup_size: 1,
            },
            mesh: None,
            near: None,
            eval_points: Vec::new(),
            bcs: Vec::new(),
            k: 0.0,
            near_vals: Vec::new(),
            inv_blocks: Vec::new(),
            mlfmm: None,
        }
    }

    fn apply_far_and_near(&self, x: &[Complex64], num_rhs: usize, y: &mut [Complex64]) {
        if let Some((octree, plan)) = &self.mlfmm {
            self.apply_mlfmm_and_near(octree, plan, x, num_rhs, y);
            return;
        }
        let mesh = self.mesh.as_ref().unwrap();
        let near = self.near.as_ref().unwrap();
        let n = mesh.elements.len();
        let k = self.k;
        let k2 = k * k;
        let beta = burton_miller_beta(k);

        let bs = near.block_size;
        let rows_out: Vec<(Complex64, Complex64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let ei = &mesh.elements[i];
                let xi = ei.centroid;
                let ni = ei.normal;
                let my_block = i / bs;
                let mut acc0 = Complex64::new(0.0, 0.0);
                let mut acc1 = Complex64::new(0.0, 0.0);

                for (j, ej) in mesh.elements.iter().enumerate() {
                    if j / bs == my_block {
                        continue;
                    }
                    let diff_c = ej.centroid - xi;
                    let r2_c = diff_c.norm_sq();
                    let thresh2 = near.thresh_sq[j];
                    if r2_c >= thresh2 {
                        let [v0, v1, v2] = ej.vertices;
                        let w3 = ej.area / 3.0;
                        let use_one_pt = k2 * w3 < 0.015 && r2_c >= 6.0 * thresh2;
                        let q_pts: [Vec3; 3] = if use_one_pt {
                            [ej.centroid, ej.centroid, ej.centroid]
                        } else {
                            [
                                (4.0 * v0 + v1 + v2) * (1.0 / 6.0),
                                (v0 + 4.0 * v1 + v2) * (1.0 / 6.0),
                                (v0 + v1 + 4.0 * v2) * (1.0 / 6.0),
                            ]
                        };
                        let n_pts = if use_one_pt { 1 } else { 3 };
                        let w_pt = if use_one_pt { ej.area } else { w3 };
                        let mut m_ij = Complex64::new(0.0, 0.0);
                        for &y in &q_pts[..n_pts] {
                            let diff = y - xi;
                            let r = diff.norm();
                            let inv_r = 1.0 / r;
                            let u = diff * inv_r;
                            let (sin_kr, cos_kr) = (k * r).sin_cos();
                            let scale = w_pt * inv_r / FOUR_PI;
                            let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
                            let dg = zg * Complex64::new(-inv_r, k);

                            let dr_dny = u.dot(ej.normal);
                            let dr_dnx = -u.dot(ni);
                            m_ij += match self.bcs[j] {
                                BoundaryCondition::Velocity(_) => {
                                    let zhh = dg * dr_dny;
                                    let rq = dr_dny * dr_dnx;
                                    let nx_ny = ni.dot(ej.normal);
                                    let inv_r2 = inv_r * inv_r;
                                    let ze = zg
                                        * Complex64::new(
                                            (3.0 * inv_r2 - k2) * rq + nx_ny * inv_r2,
                                            -k * inv_r * (3.0 * rq + nx_ny),
                                        );
                                    zhh + ze * beta
                                }
                                BoundaryCondition::Admittance {
                                    normalized_admittance,
                                    ..
                                } => {
                                    let zhh = dg * dr_dny;
                                    let zht = dg * dr_dnx;
                                    let rq = dr_dny * dr_dnx;
                                    let nx_ny = ni.dot(ej.normal);
                                    let inv_r2 = inv_r * inv_r;
                                    let ze = zg
                                        * Complex64::new(
                                            (3.0 * inv_r2 - k2) * rq + nx_ny * inv_r2,
                                            -k * inv_r * (3.0 * rq + nx_ny),
                                        );
                                    let adm = normalized_admittance * Complex64::new(0.0, k);
                                    zhh + ze * beta + (zg + zht * beta) * adm
                                }
                                BoundaryCondition::Pressure(_) => {
                                    let zht = dg * dr_dnx;
                                    -(zg + zht * beta)
                                }
                            };
                        }

                        acc0 += m_ij * x[j];
                        if num_rhs > 1 {
                            acc1 += m_ij * x[n + j];
                        }
                    }
                }

                let start = near.row_ptr[i] as usize;
                let end = near.row_ptr[i + 1] as usize;
                for p in start..end {
                    let col = near.col_idx[p] as usize;
                    let a = self.near_vals[p];
                    acc0 += a * x[col];
                    if num_rhs > 1 {
                        acc1 += a * x[n + col];
                    }
                }

                (acc0, acc1)
            })
            .collect();

        for (i, (v0, v1)) in rows_out.into_iter().enumerate() {
            y[i] = v0;
            if num_rhs > 1 {
                y[n + i] = v1;
            }
        }
    }

    fn apply_mlfmm_and_near(
        &self,
        octree: &Octree,
        plan: &MlfmmPlan,
        x: &[Complex64],
        num_rhs: usize,
        y: &mut [Complex64],
    ) {
        let mesh = self.mesh.as_ref().unwrap();
        let near = self.near.as_ref().unwrap();
        let n = mesh.elements.len();
        let k = plan.k;
        let leaf_level = plan.leaf_level;
        let num_levels = plan.levels.len();

        let mut multipoles: Vec<Vec<Complex64>> = Vec::with_capacity(num_levels);
        let mut locals: Vec<Vec<Complex64>> = Vec::with_capacity(num_levels);
        for (idx, lp) in plan.levels.iter().enumerate() {
            let n_nodes = octree.levels[idx + 2].nodes.len();
            let k_dirs = lp.grid.num_dirs();
            multipoles.push(vec![Complex64::new(0.0, 0.0); num_rhs * n_nodes * k_dirs]);
            locals.push(vec![Complex64::new(0.0, 0.0); num_rhs * n_nodes * k_dirs]);
        }

        // P2M at leaf level
        let leaf_idx = num_levels - 1;
        let leaf_oct = &octree.levels[leaf_level];
        let leaf_grid = &plan.levels[leaf_idx].grid;
        let k_leaf = leaf_grid.num_dirs();
        let n_leaves = leaf_oct.nodes.len();

        let leaf_m: Vec<(Vec<Complex64>, Vec<Complex64>)> = leaf_oct
            .nodes
            .par_iter()
            .map(|node| {
                let mut m0 = vec![Complex64::new(0.0, 0.0); k_leaf];
                let mut m1 = if num_rhs > 1 {
                    vec![Complex64::new(0.0, 0.0); k_leaf]
                } else {
                    Vec::new()
                };
                for j in (node.elem_start as usize)..(node.elem_end as usize) {
                    let ej = &mesh.elements[j];
                    let [v0, v1, v2] = ej.vertices;
                    let q0 = (4.0 * v0 + v1 + v2) * (1.0 / 6.0) - node.center;
                    let q1 = (v0 + 4.0 * v1 + v2) * (1.0 / 6.0) - node.center;
                    let q2 = (v0 + v1 + 4.0 * v2) * (1.0 / 6.0) - node.center;
                    let w3 = ej.area / 3.0;
                    let x0 = x[j];
                    let x1 = if num_rhs > 1 {
                        x[n + j]
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    for m in 0..k_leaf {
                        let s = leaf_grid.dirs[m];
                        let (s0, c0) = (k * s.dot(q0)).sin_cos();
                        let (s1, c1) = (k * s.dot(q1)).sin_cos();
                        let (s2, c2) = (k * s.dot(q2)).sin_cos();
                        let esum = Complex64::new(c0 + c1 + c2, s0 + s1 + s2);
                        let fac = match self.bcs[j] {
                            BoundaryCondition::Velocity(_) => {
                                Complex64::new(0.0, k * s.dot(ej.normal)) * w3
                            }
                            BoundaryCondition::Admittance {
                                normalized_admittance,
                                ..
                            } => {
                                let adm = normalized_admittance * Complex64::new(0.0, k);
                                (Complex64::new(0.0, k * s.dot(ej.normal)) + adm) * w3
                            }
                            BoundaryCondition::Pressure(_) => Complex64::new(-w3, 0.0),
                        };
                        let rad = fac * esum;
                        m0[m] += rad * x0;
                        if num_rhs > 1 {
                            m1[m] += rad * x1;
                        }
                    }
                }
                (m0, m1)
            })
            .collect();

        for (nid, (m0, m1)) in leaf_m.into_iter().enumerate() {
            multipoles[leaf_idx][nid * k_leaf..(nid + 1) * k_leaf].copy_from_slice(&m0);
            if num_rhs > 1 {
                multipoles[leaf_idx][(n_leaves + nid) * k_leaf..(n_leaves + nid + 1) * k_leaf]
                    .copy_from_slice(&m1);
            }
        }

        // M2M upward pass
        for idx in (0..leaf_idx).rev() {
            let p_oct = &octree.levels[idx + 2];
            let c_oct = &octree.levels[idx + 3];
            let p_grid = &plan.levels[idx].grid;
            let c_grid = &plan.levels[idx + 1].grid;
            let interp = plan.levels[idx].interp_from_child.as_ref().unwrap();
            let k_p = p_grid.num_dirs();
            let k_c = c_grid.num_dirs();
            let n_p = p_oct.nodes.len();
            let n_c = c_oct.nodes.len();
            let child_m = &multipoles[idx + 1];

            let parent_m: Vec<(Vec<Complex64>, Vec<Complex64>)> = p_oct
                .nodes
                .par_iter()
                .map(|p_node| {
                    let mut acc0 = vec![Complex64::new(0.0, 0.0); k_p];
                    let mut acc1 = if num_rhs > 1 {
                        vec![Complex64::new(0.0, 0.0); k_p]
                    } else {
                        Vec::new()
                    };
                    let mut fine_tmp = vec![Complex64::new(0.0, 0.0); k_p];
                    let cs = p_node.child_start as usize;
                    let ce = cs + p_node.child_count as usize;
                    for c_id in cs..ce {
                        let delta = c_oct.nodes[c_id].center - p_node.center;
                        interp.interpolate(&child_m[c_id * k_c..(c_id + 1) * k_c], &mut fine_tmp);
                        for m in 0..k_p {
                            let (ss, cc) = (k * p_grid.dirs[m].dot(delta)).sin_cos();
                            acc0[m] += Complex64::new(cc, ss) * fine_tmp[m];
                        }
                        if num_rhs > 1 {
                            interp.interpolate(
                                &child_m[(n_c + c_id) * k_c..(n_c + c_id + 1) * k_c],
                                &mut fine_tmp,
                            );
                            for m in 0..k_p {
                                let (ss, cc) = (k * p_grid.dirs[m].dot(delta)).sin_cos();
                                acc1[m] += Complex64::new(cc, ss) * fine_tmp[m];
                            }
                        }
                    }
                    (acc0, acc1)
                })
                .collect();

            for (pid, (m0, m1)) in parent_m.into_iter().enumerate() {
                multipoles[idx][pid * k_p..(pid + 1) * k_p].copy_from_slice(&m0);
                if num_rhs > 1 {
                    multipoles[idx][(n_p + pid) * k_p..(n_p + pid + 1) * k_p].copy_from_slice(&m1);
                }
            }
        }

        // M2L at every level
        for idx in 0..num_levels {
            let oct = &octree.levels[idx + 2];
            let lp = &plan.levels[idx];
            let k_dirs = lp.grid.num_dirs();
            let n_nodes = oct.nodes.len();
            let m_buf = &multipoles[idx];

            let l_per_node: Vec<(Vec<Complex64>, Vec<Complex64>)> = (0..n_nodes)
                .into_par_iter()
                .map(|nid| {
                    let mut acc0 = vec![Complex64::new(0.0, 0.0); k_dirs];
                    let mut acc1 = if num_rhs > 1 {
                        vec![Complex64::new(0.0, 0.0); k_dirs]
                    } else {
                        Vec::new()
                    };
                    let ms = oct.m2l_row_ptr[nid] as usize;
                    let me = oct.m2l_row_ptr[nid + 1] as usize;
                    for p in ms..me {
                        let src = oct.m2l_src_node[p] as usize;
                        let s_idx = oct.m2l_shift_idx[p] as usize;
                        let tr = &lp.translators[s_idx * k_dirs..(s_idx + 1) * k_dirs];
                        let s0 = &m_buf[src * k_dirs..(src + 1) * k_dirs];
                        for m in 0..k_dirs {
                            acc0[m] += tr[m] * s0[m];
                        }
                        if num_rhs > 1 {
                            let s1 = &m_buf[(n_nodes + src) * k_dirs..(n_nodes + src + 1) * k_dirs];
                            for m in 0..k_dirs {
                                acc1[m] += tr[m] * s1[m];
                            }
                        }
                    }
                    (acc0, acc1)
                })
                .collect();

            for (nid, (l0, l1)) in l_per_node.into_iter().enumerate() {
                locals[idx][nid * k_dirs..(nid + 1) * k_dirs].copy_from_slice(&l0);
                if num_rhs > 1 {
                    locals[idx][(n_nodes + nid) * k_dirs..(n_nodes + nid + 1) * k_dirs]
                        .copy_from_slice(&l1);
                }
            }
        }

        // L2L downward pass
        for idx in 0..leaf_idx {
            let p_oct = &octree.levels[idx + 2];
            let c_oct = &octree.levels[idx + 3];
            let p_grid = &plan.levels[idx].grid;
            let c_grid = &plan.levels[idx + 1].grid;
            let interp = plan.levels[idx].interp_from_child.as_ref().unwrap();
            let k_p = p_grid.num_dirs();
            let k_c = c_grid.num_dirs();
            let n_p = p_oct.nodes.len();
            let n_c = c_oct.nodes.len();

            let (parent_slice, child_slice) = locals.split_at_mut(idx + 1);
            let p_loc = &parent_slice[idx];
            let c_loc = &mut child_slice[0];

            let delta_c: Vec<(Vec<Complex64>, Vec<Complex64>)> = c_oct
                .nodes
                .par_iter()
                .map(|c_node| {
                    let p_id = c_node.parent as usize;
                    let delta = c_node.center - p_oct.nodes[p_id].center;
                    let mut shifted = vec![Complex64::new(0.0, 0.0); k_p];
                    let mut add0 = vec![Complex64::new(0.0, 0.0); k_c];
                    let mut add1 = if num_rhs > 1 {
                        vec![Complex64::new(0.0, 0.0); k_c]
                    } else {
                        Vec::new()
                    };

                    for m in 0..k_p {
                        let (ss, cc) = (-k * p_grid.dirs[m].dot(delta)).sin_cos();
                        shifted[m] = Complex64::new(cc, ss) * p_loc[p_id * k_p + m];
                    }
                    interp.anterpolate_add(&shifted, &mut add0);

                    if num_rhs > 1 {
                        for m in 0..k_p {
                            let (ss, cc) = (-k * p_grid.dirs[m].dot(delta)).sin_cos();
                            shifted[m] = Complex64::new(cc, ss) * p_loc[(n_p + p_id) * k_p + m];
                        }
                        interp.anterpolate_add(&shifted, &mut add1);
                    }
                    (add0, add1)
                })
                .collect();

            for (cid, (a0, a1)) in delta_c.into_iter().enumerate() {
                for m in 0..k_c {
                    c_loc[cid * k_c + m] += a0[m];
                }
                if num_rhs > 1 {
                    for m in 0..k_c {
                        c_loc[(n_c + cid) * k_c + m] += a1[m];
                    }
                }
            }
        }

        // L2P + near-field SpMV
        let mut elem_leaf = vec![0usize; n];
        for (nid, node) in leaf_oct.nodes.iter().enumerate() {
            for idx in elem_leaf
                .iter_mut()
                .take(node.elem_end as usize)
                .skip(node.elem_start as usize)
            {
                *idx = nid;
            }
        }

        let leaf_loc = &locals[leaf_idx];
        let rows_out: Vec<(Complex64, Complex64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let ei = &mesh.elements[i];
                let lid = elem_leaf[i];
                let dx = ei.centroid - leaf_oct.nodes[lid].center;
                let ni = ei.normal;
                let mut acc0 = Complex64::new(0.0, 0.0);
                let mut acc1 = Complex64::new(0.0, 0.0);

                let base0 = lid * k_leaf;
                let base1 = (n_leaves + lid) * k_leaf;
                for m in 0..k_leaf {
                    let s = leaf_grid.dirs[m];
                    let (ss, cc) = (-k * s.dot(dx)).sin_cos();
                    let rec = Complex64::new(cc, ss) * (1.0 + s.dot(ni));
                    acc0 += rec * leaf_loc[base0 + m];
                    if num_rhs > 1 {
                        acc1 += rec * leaf_loc[base1 + m];
                    }
                }

                let start = near.row_ptr[i] as usize;
                let end = near.row_ptr[i + 1] as usize;
                for p in start..end {
                    let col = near.col_idx[p] as usize;
                    let a = self.near_vals[p];
                    acc0 += a * x[col];
                    if num_rhs > 1 {
                        acc1 += a * x[n + col];
                    }
                }

                (acc0, acc1)
            })
            .collect();

        for (i, (v0, v1)) in rows_out.into_iter().enumerate() {
            y[i] = v0;
            if num_rhs > 1 {
                y[n + i] = v1;
            }
        }
    }

    fn apply_block_jacobi(&self, x: &[Complex64], num_rhs: usize, y: &mut [Complex64]) {
        let near = self.near.as_ref().unwrap();
        let n = near.n;
        let bs = near.block_size;
        let num_blocks = n.div_ceil(bs);

        let block_out: Vec<Vec<(Complex64, Complex64)>> = (0..num_blocks)
            .into_par_iter()
            .map(|bid| {
                let base = bid * bs;
                let count = (n - base).min(bs);
                let mat = &self.inv_blocks[bid * bs * bs..(bid + 1) * bs * bs];
                let mut res = Vec::with_capacity(count);
                for i in 0..count {
                    let mut s0 = Complex64::new(0.0, 0.0);
                    let mut s1 = Complex64::new(0.0, 0.0);
                    for j in 0..count {
                        let a = mat[i * bs + j];
                        s0 += a * x[base + j];
                        if num_rhs > 1 {
                            s1 += a * x[n + base + j];
                        }
                    }
                    res.push((s0, s1));
                }
                res
            })
            .collect();

        for (bid, chunk) in block_out.into_iter().enumerate() {
            let base = bid * bs;
            for (i, (v0, v1)) in chunk.into_iter().enumerate() {
                y[base + i] = v0;
                if num_rhs > 1 {
                    y[n + base + i] = v1;
                }
            }
        }
    }
}

impl ComputeBackend for CpuBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn prepare_mesh(
        &mut self,
        mesh: &Mesh,
        near: &NearFieldPattern,
        eval_points: &[Vec3],
    ) -> Result<(), GpuError> {
        self.mesh = Some(mesh.clone());
        self.near = Some(near.clone());
        self.eval_points = eval_points.to_vec();
        Ok(())
    }

    fn assemble_frequency(&mut self, bcs: &[BoundaryCondition], k: f64) -> Result<(), GpuError> {
        let mesh = self
            .mesh
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let near = self
            .near
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Near pattern not prepared".into()))?;

        self.bcs = bcs.to_vec();
        self.k = k;
        let beta = burton_miller_beta(k);

        let nnz = near.nnz();
        self.near_vals = (0..nnz)
            .into_par_iter()
            .map_init(
                || Vec::<Subelement>::with_capacity(32),
                |subs, p| {
                    let i = near.pair_row[p] as usize;
                    let j = near.col_idx[p] as usize;
                    let ei = &mesh.elements[i];
                    let ej = &mesh.elements[j];

                    let ints = if i == j {
                        singular_integrals(ei, k)
                    } else {
                        regular_integrals(ei.centroid, ei.normal, ej, k, subs)
                    };

                    let mut val = match bcs[j] {
                        BoundaryCondition::Velocity(_) => ints.h + ints.e * beta,
                        BoundaryCondition::Admittance {
                            normalized_admittance,
                            ..
                        } => {
                            let adm = normalized_admittance * Complex64::new(0.0, k);
                            ints.h + ints.e * beta + (ints.g + ints.h_prime * beta) * adm
                        }
                        BoundaryCondition::Pressure(_) => -(ints.g + ints.h_prime * beta),
                    };

                    if i == j {
                        match bcs[i] {
                            BoundaryCondition::Velocity(_) => {
                                val += Complex64::new(-0.5, 0.0);
                            }
                            BoundaryCondition::Admittance {
                                normalized_admittance,
                                ..
                            } => {
                                let adm = normalized_admittance * Complex64::new(0.0, k);
                                val += (adm * beta - Complex64::new(1.0, 0.0)) * 0.5;
                            }
                            BoundaryCondition::Pressure(_) => {
                                val -= beta * 0.5;
                            }
                        }
                    }

                    val
                },
            )
            .collect();

        self.inv_blocks = invert_block_jacobi(near, &self.near_vals);
        Ok(())
    }

    fn prepare_mlfmm_frequency(
        &mut self,
        octree: &Octree,
        plan: &MlfmmPlan,
    ) -> Result<(), GpuError> {
        self.mlfmm = Some((octree.clone(), plan.clone()));
        Ok(())
    }

    fn clear_mlfmm_frequency(&mut self) {
        self.mlfmm = None;
    }

    fn apply_preconditioner(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        let near = self
            .near
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Near pattern not prepared".into()))?;
        let n = near.n;
        self.apply_block_jacobi(x, num_rhs, y);

        if NEAR_PREC_SWEEPS > 0 {
            let mut r = vec![Complex64::new(0.0, 0.0); n * num_rhs];
            let mut dz = vec![Complex64::new(0.0, 0.0); n * num_rhs];
            for _ in 0..NEAR_PREC_SWEEPS {
                let near = self.near.as_ref().unwrap();
                let res_rows: Vec<(Complex64, Complex64)> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let start = near.row_ptr[i] as usize;
                        let end = near.row_ptr[i + 1] as usize;
                        let mut a0 = Complex64::new(0.0, 0.0);
                        let mut a1 = Complex64::new(0.0, 0.0);
                        for p in start..end {
                            let col = near.col_idx[p] as usize;
                            let val = self.near_vals[p];
                            a0 += val * y[col];
                            if num_rhs > 1 {
                                a1 += val * y[n + col];
                            }
                        }
                        let r0 = x[i] - a0;
                        let r1 = if num_rhs > 1 {
                            x[n + i] - a1
                        } else {
                            Complex64::new(0.0, 0.0)
                        };
                        (r0, r1)
                    })
                    .collect();
                for (i, (r0, r1)) in res_rows.into_iter().enumerate() {
                    r[i] = r0;
                    if num_rhs > 1 {
                        r[n + i] = r1;
                    }
                }
                self.apply_block_jacobi(&r, num_rhs, &mut dz);
                for i in 0..(n * num_rhs) {
                    y[i] += dz[i] * NEAR_PREC_OMEGA;
                }
            }
        }
        Ok(())
    }

    fn apply_preconditioned_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        _precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        let mut z = vec![Complex64::new(0.0, 0.0); x.len()];
        self.apply_preconditioner(x, num_rhs, &mut z)?;
        self.apply_far_and_near(&z, num_rhs, y);
        Ok(())
    }

    fn apply_raw_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        _precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        self.apply_far_and_near(x, num_rhs, y);
        Ok(())
    }

    fn evaluate_grid(
        &mut self,
        surf_phi: &[Complex64],
        surf_vel: &[Complex64],
        num_rhs: usize,
        k: f64,
        rpfact: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let mesh = self
            .mesh
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let near = self
            .near
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Near pattern not prepared".into()))?;
        let n_elem = mesh.elements.len();
        let n_eval = self.eval_points.len();
        let i_rpfact = Complex64::new(0.0, rpfact);

        let per_eval: Vec<(Complex64, Complex64)> = self
            .eval_points
            .par_iter()
            .map(|&x_eval| {
                let mut acc0 = Complex64::new(0.0, 0.0);
                let mut acc1 = Complex64::new(0.0, 0.0);

                for (j, el) in mesh.elements.iter().enumerate() {
                    let diff_c = el.centroid - x_eval;
                    let r2_c = diff_c.norm_sq();
                    let (g_int, h_int) = if r2_c >= near.thresh_sq[j] {
                        let [v0, v1, v2] = el.vertices;
                        let qs = [
                            (4.0 * v0 + v1 + v2) * (1.0 / 6.0),
                            (v0 + 4.0 * v1 + v2) * (1.0 / 6.0),
                            (v0 + v1 + 4.0 * v2) * (1.0 / 6.0),
                        ];
                        let w3 = el.area / 3.0;
                        let mut g_s = Complex64::new(0.0, 0.0);
                        let mut h_s = Complex64::new(0.0, 0.0);
                        for y in qs {
                            let diff = y - x_eval;
                            let r = diff.norm();
                            let inv_r = 1.0 / r;
                            let u = diff * inv_r;
                            let (sin_kr, cos_kr) = (k * r).sin_cos();
                            let scale = w3 * inv_r / FOUR_PI;
                            let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
                            let dg = zg * Complex64::new(-inv_r, k) * u.dot(el.normal);
                            g_s += zg;
                            h_s += dg;
                        }
                        (g_s, h_s)
                    } else {
                        let mut g_s = Complex64::new(0.0, 0.0);
                        let mut h_s = Complex64::new(0.0, 0.0);
                        for gp in &TRI_GAUSS_4 {
                            let y = triangle_point(&el.vertices, gp.s, gp.t);
                            let diff = y - x_eval;
                            let r = diff.norm();
                            let inv_r = 1.0 / r;
                            let u = diff * inv_r;
                            let (sin_kr, cos_kr) = (k * r).sin_cos();
                            let scale = (gp.w * el.jacobian) * inv_r / FOUR_PI;
                            let zg = Complex64::new(cos_kr * scale, sin_kr * scale);
                            let dg = zg * Complex64::new(-inv_r, k) * u.dot(el.normal);
                            g_s += zg;
                            h_s += dg;
                        }
                        (g_s, h_s)
                    };

                    acc0 += h_int * surf_phi[j] - g_int * surf_vel[j];
                    if num_rhs > 1 {
                        acc1 += h_int * surf_phi[n_elem + j] - g_int * surf_vel[n_elem + j];
                    }
                }

                (acc0 * i_rpfact, acc1 * i_rpfact)
            })
            .collect();

        let mut out = vec![Complex64::new(0.0, 0.0); n_eval * num_rhs];
        for (m, (p0, p1)) in per_eval.into_iter().enumerate() {
            out[m] = p0;
            if num_rhs > 1 {
                out[n_eval + m] = p1;
            }
        }
        Ok(out)
    }
}
