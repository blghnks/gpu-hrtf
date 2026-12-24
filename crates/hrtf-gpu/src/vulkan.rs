use crate::backend::{BackendTimings, ComputeBackend, DeviceInfo, PrecisionMode};
use crate::error::GpuError;
use crate::near_field::{invert_block_jacobi, NearFieldPattern, NEAR_PREC_OMEGA, NEAR_PREC_SWEEPS};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use hrtf_core::fmm::{InterpTap, MlfmmPlan};
use hrtf_core::octree::Octree;
use hrtf_core::types::{BoundaryCondition, Mesh, Vec3};
use num_complex::Complex64;
use rayon::prelude::*;
use std::ffi::CStr;
use std::ptr;
use std::time::Instant;

const SPV_BEM_FAR_F32_RHS1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bem_matvec_far_f32_rhs1.spv"));
const SPV_BEM_FAR_F32_RHS2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bem_matvec_far_f32_rhs2.spv"));
const SPV_FAR_P2M_DIR_RHS1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/far_p2m_dir_rhs1.spv"));
const SPV_FAR_P2M_DIR_RHS2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/far_p2m_dir_rhs2.spv"));
const SPV_FAR_M2L_L2P_RHS1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/far_m2l_l2p_f32_rhs1.spv"));
const SPV_FAR_M2L_L2P_RHS2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/far_m2l_l2p_f32_rhs2.spv"));
const SPV_BEM_FAR_F64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bem_matvec_far_f64.spv"));
const SPV_SPMV_CSR_F64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spmv_csr_f64.spv"));
const SPV_NEAR_ASSEMBLE_F64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/near_field_assemble_f64.spv"));
const SPV_NEAR_ASSEMBLE_F32: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/near_field_assemble_f32.spv"));
const SPV_NEAR_SPECIAL_F64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/near_field_special_f64.spv"));
const SPV_BLOCK_JACOBI_F64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/block_jacobi_solve_f64.spv"));
const SPV_BLOCK_GS_F32_RHS1: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/block_gs_sweep_f32_rhs1.spv"));
const SPV_BLOCK_GS_F32_RHS2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/block_gs_sweep_f32_rhs2.spv"));
const SPV_BLOCK_INVERT_F64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/block_jacobi_invert_f64.spv"));
const SPV_NEAR_RESIDUAL_F64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/near_residual_f64.spv"));
const SPV_EVAL_GRID_F64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eval_grid_f64.spv"));
const SPV_EVAL_GRID_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eval_grid_f32.spv"));
const SPV_GMRES_CGS_DOT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gmres_cgs_dot.spv"));
const SPV_GMRES_CGS_REDUCE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gmres_cgs_reduce.spv"));
const SPV_GMRES_VEC_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gmres_vec_ops.spv"));
const SPV_MLFMM_P2M: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_p2m.spv"));
const SPV_MLFMM_M2M_PHI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_m2m_phi.spv"));
const SPV_MLFMM_M2M_THETA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_m2m_theta.spv"));
const SPV_MLFMM_M2L: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_m2l.spv"));
const SPV_MLFMM_L2L_THETA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_l2l_theta.spv"));
const SPV_MLFMM_L2L_PHI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_l2l_phi.spv"));
const SPV_MLFMM_L2P: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlfmm_l2p.spv"));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemGeomF32 {
    centroid_w3: [f32; 4],
    normal_thresh2: [f32; 4],
    q0_pad: [f32; 4],
    q1_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClusterInfoF32 {
    center_radius: [f32; 4],
    thresh2_w3_meta: [f32; 4],
    ax0: [f32; 4],
    ax1: [f32; 4],
    ax2: [f32; 4],
    nodes: [[f32; 4]; 14],
}

/// 3x3 symmetric Jacobi eigensolver returning orthonormal eigenvector rows `vt[row][col]`.
fn sym3_eigenvectors(mut a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-18 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let r = 3 - p - q;

        let arp = a[r][p];
        let arq = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];

        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    // Transpose columns of v into rows of vt
    [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ]
}

fn build_cluster_info(
    mesh: &Mesh,
    thresh_sq: &[f64],
    start: usize,
    end: usize,
    full_size: usize,
) -> ClusterInfoF32 {
    const NODE_A: f64 = 0.78;
    const NODE_B: f64 = 0.85;
    const REF_NODES: [[f64; 3]; 14] = [
        [-NODE_A, -NODE_A, -NODE_A],
        [-NODE_A, -NODE_A, NODE_A],
        [-NODE_A, NODE_A, -NODE_A],
        [-NODE_A, NODE_A, NODE_A],
        [NODE_A, -NODE_A, -NODE_A],
        [NODE_A, -NODE_A, NODE_A],
        [NODE_A, NODE_A, -NODE_A],
        [NODE_A, NODE_A, NODE_A],
        [-NODE_B, 0.0, 0.0],
        [NODE_B, 0.0, 0.0],
        [0.0, -NODE_B, 0.0],
        [0.0, NODE_B, 0.0],
        [0.0, 0.0, -NODE_B],
        [0.0, 0.0, NODE_B],
    ];

    let count = end - start;
    let cnt_f = count as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    let mut max_th2 = 0.0_f64;
    let mut max_w3 = 0.0_f64;
    for (el, &th2) in mesh.elements[start..end].iter().zip(&thresh_sq[start..end]) {
        cx += el.centroid.x;
        cy += el.centroid.y;
        cz += el.centroid.z;
        max_th2 = max_th2.max(th2);
        max_w3 = max_w3.max(el.area / (12.0 * std::f64::consts::PI));
    }
    cx /= cnt_f;
    cy /= cnt_f;
    cz /= cnt_f;

    let mut max_r2 = 0.0_f64;
    let mut cov = [[0.0_f64; 3]; 3];
    for el in &mesh.elements[start..end] {
        let c = el.centroid;
        let dx = c.x - cx;
        let dy = c.y - cy;
        let dz = c.z - cz;
        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
        cov[0][0] += dx * dx;
        cov[0][1] += dx * dy;
        cov[0][2] += dx * dz;
        cov[1][1] += dy * dy;
        cov[1][2] += dy * dz;
        cov[2][2] += dz * dz;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let radius = max_r2.sqrt();
    let vt = sym3_eigenvectors(cov);

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for el in &mesh.elements[start..end] {
        let c = el.centroid;
        let d = [c.x - cx, c.y - cy, c.z - cz];
        for a in 0..3 {
            let coord = vt[a][0] * d[0] + vt[a][1] * d[1] + vt[a][2] * d[2];
            lo[a] = lo[a].min(coord);
            hi[a] = hi[a].max(coord);
        }
    }

    let mut mid = [0.0_f64; 3];
    let mut half = [0.0_f64; 3];
    let mut ax = [[0.0_f32; 4]; 3];
    let eps = 1e-6 * radius.max(1e-6);
    for a in 0..3 {
        mid[a] = 0.5 * (lo[a] + hi[a]);
        half[a] = 0.5 * (hi[a] - lo[a]);
        if half[a] > eps {
            let inv_h = 1.0 / half[a];
            ax[a] = [
                (vt[a][0] * inv_h) as f32,
                (vt[a][1] * inv_h) as f32,
                (vt[a][2] * inv_h) as f32,
                (-mid[a] * inv_h) as f32,
            ];
        } else {
            half[a] = 0.0;
            ax[a] = [0.0; 4];
        }
    }

    let mut nodes = [[0.0_f32; 4]; 14];
    for (m, rn) in REF_NODES.iter().enumerate() {
        let lx = rn[0] * half[0] + mid[0];
        let ly = rn[1] * half[1] + mid[1];
        let lz = rn[2] * half[2] + mid[2];
        let wx = cx + lx * vt[0][0] + ly * vt[1][0] + lz * vt[2][0];
        let wy = cy + lx * vt[0][1] + ly * vt[1][1] + lz * vt[2][1];
        let wz = cz + lx * vt[0][2] + ly * vt[1][2] + lz * vt[2][2];
        nodes[m] = [wx as f32, wy as f32, wz as f32, 0.0];
    }

    let valid_compress = if count == full_size && radius > 1e-9 && radius.is_finite() {
        1.0_f32
    } else {
        0.0_f32
    };

    ClusterInfoF32 {
        center_radius: [cx as f32, cy as f32, cz as f32, radius as f32],
        thresh2_w3_meta: [max_th2 as f32, max_w3 as f32, count as f32, valid_compress],
        ax0: ax[0],
        ax1: ax[1],
        ax2: ax[2],
        nodes,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemBcF32 {
    adm_kind: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemGeomF64 {
    v0_area: [f64; 4],
    v1_jac: [f64; 4],
    v2_thresh2: [f64; 4],
    centroid_pad: [f64; 4],
    normal_pad: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemBcF64 {
    adm_kind: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct P2mJobF32 {
    dir_invd: [f32; 4],
    cluster_idx: u32,
    elem_start: u32,
    chunk_size: u32,
    reps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TgtM2lBinF32 {
    dir_invd: [f32; 4],
    list_start: u32,
    list_count: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FarP2mPush {
    n: u32,
    num_jobs: u32,
    q_rhs_stride: u32,
    k: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FarM2lPush {
    n: u32,
    num_rhs: u32,
    q_rhs_stride: u32,
    pad: u32,
    k: f32,
    beta_im: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FarF32Push {
    n: u32,
    num_rhs: u32,
    block_size: u32,
    q_rhs_stride: u32,
    k: f32,
    beta_im: f32,
    accum_y: u32,
}

fn far_dir_grids(k: f64) -> (u32, u32) {
    if k < 45.0 {
        (1, 1)
    } else if k < 110.0 {
        (3, 2)
    } else if k < 210.0 {
        (5, 3)
    } else if k < 320.0 {
        (7, 4)
    } else {
        (8, 5)
    }
}

#[inline]
fn cubemap_lookup_host(dx: f32, dy: f32, dz: f32, g: u32) -> (u32, [f32; 3]) {
    let ax = dx.abs();
    let ay = dy.abs();
    let az = dz.abs();
    let (face, u, v) = if ax >= ay && ax >= az {
        (if dx >= 0.0 { 0u32 } else { 1u32 }, dy / ax, dz / ax)
    } else if ay >= az {
        (if dy >= 0.0 { 2u32 } else { 3u32 }, dx / ay, dz / ay)
    } else {
        (if dz >= 0.0 { 4u32 } else { 5u32 }, dx / az, dy / az)
    };
    let gf = g as f32;
    let iu = (((u + 1.0) * 0.5 * gf).floor().max(0.0) as u32).min(g - 1);
    let iv = (((v + 1.0) * 0.5 * gf).floor().max(0.0) as u32).min(g - 1);
    let inv_g = 2.0 / gf;
    let cu = (iu as f32 + 0.5) * inv_g - 1.0;
    let cv = (iv as f32 + 0.5) * inv_g - 1.0;
    let raw = match face {
        0 => [1.0, cu, cv],
        1 => [-1.0, cu, cv],
        2 => [cu, 1.0, cv],
        3 => [cu, -1.0, cv],
        4 => [cu, cv, 1.0],
        _ => [cu, cv, -1.0],
    };
    let inv_n = 1.0 / (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    (
        (face * g + iu) * g + iv,
        [raw[0] * inv_n, raw[1] * inv_n, raw[2] * inv_n],
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cluster_admissible_host(
    c_t: [f32; 3],
    r_t: f32,
    src: &ClusterInfoF32,
    overlaps: bool,
    g: u32,
    k: f32,
    k2: f32,
) -> Option<(u32, [f32; 4])> {
    const THRESH_K2_W3_FF: f32 = 0.13;
    const FRESNEL_COEFF: f32 = 450.0;
    const ETA_S: f32 = 0.24;
    const SUM_RATIO: f32 = 0.55;
    const PHASE_MAX: f32 = 0.72;

    if overlaps || src.thresh2_w3_meta[3] < 0.5 {
        return None;
    }
    let dx = src.center_radius[0] - c_t[0];
    let dy = src.center_radius[1] - c_t[1];
    let dz = src.center_radius[2] - c_t[2];
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2 <= 1e-12 {
        return None;
    }
    let d = d2.sqrt();
    let inv_d = 1.0 / d;
    let r_s = src.center_radius[3];
    let dmin_c = d - r_t;
    let dmin = dmin_c - r_s;
    if dmin <= 0.0 || dmin_c <= 0.0 {
        return None;
    }
    if r_s >= ETA_S * dmin_c || (r_t + r_s) >= SUM_RATIO * d {
        return None;
    }
    let max_th2 = src.thresh2_w3_meta[0];
    let max_k2w3 = k2 * src.thresh2_w3_meta[1];
    if max_k2w3 >= THRESH_K2_W3_FF {
        return None;
    }
    let dmin2 = dmin * dmin;
    if dmin2 < (16.0_f32.max(FRESNEL_COEFF * max_k2w3)) * max_th2 {
        return None;
    }
    let (dir_idx, cone) = cubemap_lookup_host(dx, dy, dz, g);
    let ux = dx * inv_d;
    let uy = dy * inv_d;
    let uz = dz * inv_d;
    let cos_ang = ux * cone[0] + uy * cone[1] + uz * cone[2];
    let ang = (2.0 - 2.0 * cos_ang).max(0.0).sqrt();
    let phase_res = k * r_s * (ang + (r_t + 0.15 * r_s) * inv_d);
    if phase_res < PHASE_MAX {
        Some((dir_idx, [ux, uy, uz, inv_d]))
    } else {
        None
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn m2l_target_admissible_host(
    tgt: &ClusterInfoF32,
    src: &ClusterInfoF32,
    du: [f32; 4],
    g_tgt: u32,
    k: f32,
) -> Option<u32> {
    const ETA_T: f32 = 0.20;
    const PHASE_MAX_T: f32 = 0.55;

    if tgt.thresh2_w3_meta[3] < 0.5 {
        return None;
    }
    let r_t = tgt.center_radius[3];
    let r_s = src.center_radius[3];
    let inv_d = du[3];
    let d = 1.0 / inv_d;
    let dmin_t = d - r_s;
    if dmin_t <= 0.0 || r_t >= ETA_T * dmin_t {
        return None;
    }
    let ux = du[0];
    let uy = du[1];
    let uz = du[2];
    let (dir_t, cone_t) = cubemap_lookup_host(ux, uy, uz, g_tgt);
    let cos_ang = ux * cone_t[0] + uy * cone_t[1] + uz * cone_t[2];
    let ang = (2.0 - 2.0 * cos_ang).max(0.0).sqrt();
    let phase_res = k * r_t * (ang + (r_s + 0.15 * r_t) * inv_d);
    if phase_res < PHASE_MAX_T {
        Some(dir_t)
    } else {
        None
    }
}

struct FarPlanHost {
    p2m_jobs: Vec<P2mJobF32>,
    tgt_comp_ptr: Vec<u32>,
    tgt_comp_list: Vec<[u32; 2]>,
    tgt_dir_ptr: Vec<u32>,
    tgt_dir_list: Vec<[u32; 4]>,
    tgt_m2l_bin_ptr: Vec<u32>,
    tgt_m2l_bins: Vec<TgtM2lBinF32>,
    tgt_m2l_list: Vec<[u32; 2]>,
    wg_order: Vec<u32>,
}

fn build_far_plan_host(
    n: usize,
    block_size: usize,
    clusters: &[ClusterInfoF32],
    k_f64: f64,
) -> FarPlanHost {
    let n_u32 = n as u32;
    let bs = block_size as u32;
    let num_t64 = n.div_ceil(64);
    let num_t256 = n.div_ceil(256);
    let num_t32 = n.div_ceil(32);
    let num_t512 = n.div_ceil(512);
    let base_t256 = num_t64;
    let base_t32 = num_t64 + num_t256;
    let base_t512 = base_t32 + num_t32;
    let (g_big, g_small) = far_dir_grids(k_f64);
    let g_tgt = g_big;
    let k = k_f64 as f32;
    let k2 = k * k;

    // Step 1: Build per-WG compressed (M2L or M2P) & direct interaction lists in parallel
    // Tuple: (c_idx, src_dir_idx, elem_start, chunk_size, reps, du, opt_tgt_dir_u32)
    // opt_tgt_dir_u32 == u32::MAX means M2P; otherwise M2L target direction bin id
    type CompEntry = (u32, u32, u32, u32, u32, [f32; 4], u32);
    type WgRaw = (Vec<CompEntry>, Vec<[u32; 4]>);
    let per_wg: Vec<WgRaw> = (0..num_t64)
        .into_par_iter()
        .map(|wid| {
            let base_gid = (wid * 64) as u32;
            let b_start_wg = (base_gid / bs) * bs;
            let b_end_wg = (((base_gid + 63).min(n_u32 - 1)) / bs + 1) * bs;
            let tgt = &clusters[wid];
            let c_t = [
                tgt.center_radius[0],
                tgt.center_radius[1],
                tgt.center_radius[2],
            ];
            let r_t = tgt.center_radius[3];

            let mut comps = Vec::with_capacity(512);
            let mut dirs = Vec::with_capacity(256);

            let push_comp = |comps: &mut Vec<CompEntry>,
                             c_idx: usize,
                             dir_idx: u32,
                             elem_start: u32,
                             chunk_size: u32,
                             reps: u32,
                             du: [f32; 4]| {
                let tgt_dir = m2l_target_admissible_host(tgt, &clusters[c_idx], du, g_tgt, k)
                    .unwrap_or(u32::MAX);
                comps.push((
                    c_idx as u32,
                    dir_idx,
                    elem_start,
                    chunk_size,
                    reps,
                    du,
                    tgt_dir,
                ));
            };

            for s512 in 0..num_t512 {
                let base512 = (s512 * 512) as u32;
                let c512_idx = base_t512 + s512;
                let ov512 = base512 < b_end_wg && base512 + 512 > b_start_wg;
                if let Some((dir_idx, du)) =
                    cluster_admissible_host(c_t, r_t, &clusters[c512_idx], ov512, g_big, k, k2)
                {
                    push_comp(&mut comps, c512_idx, dir_idx, base512, 64u32, 8u32, du);
                    continue;
                }

                let s256_start = s512 * 2;
                let s256_end = (s256_start + 2).min(num_t256);
                for s256 in s256_start..s256_end {
                    let base256 = (s256 * 256) as u32;
                    let c256_idx = base_t256 + s256;
                    let ov256 = base256 < b_end_wg && base256 + 256 > b_start_wg;
                    if let Some((dir_idx, du)) =
                        cluster_admissible_host(c_t, r_t, &clusters[c256_idx], ov256, g_big, k, k2)
                    {
                        push_comp(&mut comps, c256_idx, dir_idx, base256, 64u32, 4u32, du);
                        continue;
                    }

                    let s64_start = s256 * 4;
                    let s64_end = (s64_start + 4).min(num_t64);
                    for s64 in s64_start..s64_end {
                        let tile = (s64 * 64) as u32;
                        let ov64 = tile < b_end_wg && tile + 64 > b_start_wg;
                        if let Some((dir_idx, du)) =
                            cluster_admissible_host(c_t, r_t, &clusters[s64], ov64, g_big, k, k2)
                        {
                            push_comp(&mut comps, s64, dir_idx, tile, 64u32, 1u32, du);
                            continue;
                        }

                        if !ov64 {
                            let s32_0 = s64 * 2;
                            let s32_1 = s32_0 + 1;
                            let c0 = if s32_0 < num_t32 {
                                cluster_admissible_host(
                                    c_t,
                                    r_t,
                                    &clusters[base_t32 + s32_0],
                                    false,
                                    g_small,
                                    k,
                                    k2,
                                )
                            } else {
                                None
                            };
                            let c1 = if s32_1 < num_t32 {
                                cluster_admissible_host(
                                    c_t,
                                    r_t,
                                    &clusters[base_t32 + s32_1],
                                    false,
                                    g_small,
                                    k,
                                    k2,
                                )
                            } else {
                                None
                            };
                            if c0.is_some() || c1.is_some() {
                                if let Some((dir_idx, du)) = c0 {
                                    push_comp(
                                        &mut comps,
                                        base_t32 + s32_0,
                                        dir_idx,
                                        (s32_0 * 32) as u32,
                                        32u32,
                                        1u32,
                                        du,
                                    );
                                } else if s32_0 < num_t32 {
                                    let b0 = (s32_0 * 32) as u32;
                                    dirs.push([
                                        (base_t32 + s32_0) as u32,
                                        b0,
                                        (n_u32 - b0).min(32),
                                        0,
                                    ]);
                                }
                                if let Some((dir_idx, du)) = c1 {
                                    push_comp(
                                        &mut comps,
                                        base_t32 + s32_1,
                                        dir_idx,
                                        (s32_1 * 32) as u32,
                                        32u32,
                                        1u32,
                                        du,
                                    );
                                } else if s32_1 < num_t32 {
                                    let b1 = (s32_1 * 32) as u32;
                                    dirs.push([
                                        (base_t32 + s32_1) as u32,
                                        b1,
                                        (n_u32 - b1).min(32),
                                        0,
                                    ]);
                                }
                                continue;
                            }
                        }

                        // Coalesced 64-element direct tile
                        dirs.push([s64 as u32, tile, (n_u32 - tile).min(64), u32::from(ov64)]);
                    }
                }
            }
            (comps, dirs)
        })
        .collect();

    // Step 2: Deduplicate active (cluster_idx, dir_idx) using an O(1) direct-indexed table
    // (zero SipHash overhead!) and group each WG's M2L entries by tgt_dir.
    struct JobAccum {
        cluster_idx: u32,
        dir_idx: u32,
        elem_start: u32,
        chunk_size: u32,
        reps: u32,
        sum_dir: [f64; 3],
        sum_inv_d: f64,
        cnt: u32,
    }

    let dir_stride = (6 * g_big.max(g_small) * g_big.max(g_small)) as usize;
    let mut slot_to_raw = vec![u32::MAX; clusters.len() * dir_stride];
    let mut raw_jobs: Vec<JobAccum> = Vec::with_capacity(49_152);
    let total_comp: usize = per_wg.iter().map(|(c, _)| c.len()).sum();
    let total_dir: usize = per_wg.iter().map(|(_, d)| d.len()).sum();

    let mut tgt_comp_ptr = Vec::with_capacity(num_t64 + 1);
    let mut tgt_comp_list = Vec::with_capacity(total_comp / 3 + 64);
    let mut tgt_dir_ptr = Vec::with_capacity(num_t64 + 1);
    let mut tgt_dir_list = Vec::with_capacity(total_dir);
    let mut tgt_m2l_bin_ptr = Vec::with_capacity(num_t64 + 1);
    let mut tgt_m2l_bins = Vec::with_capacity(num_t64 * 32);
    let mut tgt_m2l_list = Vec::with_capacity(total_comp);
    tgt_comp_ptr.push(0);
    tgt_dir_ptr.push(0);
    tgt_m2l_bin_ptr.push(0);

    let mut m2l_scratch: Vec<(u32, u32, u32, [f32; 4])> = Vec::with_capacity(512);
    for (comps, dirs) in per_wg {
        m2l_scratch.clear();
        for (c_idx, dir_idx, elem_start, chunk_size, reps, du, tgt_dir) in comps {
            let slot = (c_idx as usize) * dir_stride + (dir_idx as usize);
            let existing = slot_to_raw[slot];
            let raw_id = if existing != u32::MAX {
                let acc = &mut raw_jobs[existing as usize];
                acc.sum_dir[0] += du[0] as f64;
                acc.sum_dir[1] += du[1] as f64;
                acc.sum_dir[2] += du[2] as f64;
                acc.sum_inv_d += du[3] as f64;
                acc.cnt += 1;
                existing
            } else {
                let id = raw_jobs.len() as u32;
                slot_to_raw[slot] = id;
                raw_jobs.push(JobAccum {
                    cluster_idx: c_idx,
                    dir_idx,
                    elem_start,
                    chunk_size,
                    reps,
                    sum_dir: [du[0] as f64, du[1] as f64, du[2] as f64],
                    sum_inv_d: du[3] as f64,
                    cnt: 1,
                });
                id
            };
            if tgt_dir == u32::MAX {
                tgt_comp_list.push([c_idx, raw_id]);
            } else {
                m2l_scratch.push((tgt_dir, c_idx, raw_id, du));
            }
        }
        if !m2l_scratch.is_empty() {
            m2l_scratch.sort_unstable_by_key(|&(td, ci, _, _)| (td, ci));
            let mut idx = 0usize;
            while idx < m2l_scratch.len() {
                let td = m2l_scratch[idx].0;
                let start_idx = idx;
                while idx < m2l_scratch.len() && m2l_scratch[idx].0 == td {
                    idx += 1;
                }
                let cnt = (idx - start_idx) as u32;
                if cnt < 2 {
                    // Single cluster in this target direction bin -> cheaper in Loop 1 M2P
                    for &(_, ci, rid, _) in &m2l_scratch[start_idx..idx] {
                        tgt_comp_list.push([ci, rid]);
                    }
                    continue;
                }
                let list_start = tgt_m2l_list.len() as u32;
                let mut sum_d = [0.0f64; 3];
                let mut sum_inv_d = 0.0f64;
                for &(_, ci, rid, du) in &m2l_scratch[start_idx..idx] {
                    sum_d[0] += du[0] as f64;
                    sum_d[1] += du[1] as f64;
                    sum_d[2] += du[2] as f64;
                    sum_inv_d += du[3] as f64;
                    tgt_m2l_list.push([ci, rid]);
                }
                let norm = (sum_d[0] * sum_d[0] + sum_d[1] * sum_d[1] + sum_d[2] * sum_d[2])
                    .sqrt()
                    .max(1e-12);
                let inv_n = 1.0 / norm;
                tgt_m2l_bins.push(TgtM2lBinF32 {
                    dir_invd: [
                        (sum_d[0] * inv_n) as f32,
                        (sum_d[1] * inv_n) as f32,
                        (sum_d[2] * inv_n) as f32,
                        (sum_inv_d / cnt as f64) as f32,
                    ],
                    list_start,
                    list_count: cnt,
                    pad0: 0,
                    pad1: 0,
                });
            }
        }
        tgt_comp_ptr.push(tgt_comp_list.len() as u32);
        tgt_dir_list.extend_from_slice(&dirs);
        tgt_dir_ptr.push(tgt_dir_list.len() as u32);
        tgt_m2l_bin_ptr.push(tgt_m2l_bins.len() as u32);
    }

    // Sort P2M jobs by (reps desc, cluster_idx asc, dir_idx asc) for L1/L2 cache locality
    let mut order: Vec<usize> = (0..raw_jobs.len()).collect();
    order.sort_unstable_by_key(|&i| {
        let j = &raw_jobs[i];
        (std::cmp::Reverse(j.reps), j.cluster_idx, j.dir_idx)
    });
    let mut old_to_new = vec![0u32; raw_jobs.len()];
    let mut p2m_jobs = Vec::with_capacity(raw_jobs.len());
    for (new_id, &old_id) in order.iter().enumerate() {
        old_to_new[old_id] = new_id as u32;
        let acc = &raw_jobs[old_id];
        let norm = (acc.sum_dir[0] * acc.sum_dir[0]
            + acc.sum_dir[1] * acc.sum_dir[1]
            + acc.sum_dir[2] * acc.sum_dir[2])
            .sqrt()
            .max(1e-12);
        let inv_n = 1.0 / norm;
        let inv_d_avg = acc.sum_inv_d / (acc.cnt as f64);
        p2m_jobs.push(P2mJobF32 {
            dir_invd: [
                (acc.sum_dir[0] * inv_n) as f32,
                (acc.sum_dir[1] * inv_n) as f32,
                (acc.sum_dir[2] * inv_n) as f32,
                inv_d_avg as f32,
            ],
            cluster_idx: acc.cluster_idx,
            elem_start: acc.elem_start,
            chunk_size: acc.chunk_size,
            reps: acc.reps,
        });
    }
    for entry in &mut tgt_comp_list {
        entry[1] = old_to_new[entry[1] as usize];
    }
    for entry in &mut tgt_m2l_list {
        entry[1] = old_to_new[entry[1] as usize];
    }

    // Longest-Processing-Time (LPT) workgroup scheduling: launch heaviest pinna clusters first
    // so wide GPUs (A100/G4) don't stall on straggler workgroups at the tail of the far-field pass.
    let mut wg_order: Vec<u32> = (0..num_t64 as u32).collect();
    let wg_costs: Vec<u32> = (0..num_t64)
        .map(|w| {
            let dir_tiles = tgt_dir_ptr[w + 1] - tgt_dir_ptr[w];
            let comp_cnt = tgt_comp_ptr[w + 1] - tgt_comp_ptr[w];
            let mut m2l_cnt = 0u32;
            for b in tgt_m2l_bin_ptr[w]..tgt_m2l_bin_ptr[w + 1] {
                m2l_cnt += tgt_m2l_bins[b as usize].list_count;
            }
            dir_tiles * 6 + comp_cnt * 2 + m2l_cnt
        })
        .collect();
    wg_order.sort_unstable_by_key(|&w| std::cmp::Reverse(wg_costs[w as usize]));

    FarPlanHost {
        p2m_jobs,
        tgt_comp_ptr,
        tgt_comp_list,
        tgt_dir_ptr,
        tgt_dir_list,
        tgt_m2l_bin_ptr,
        tgt_m2l_bins,
        tgt_m2l_list,
        wg_order,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FarF64Push {
    n: u32,
    num_rhs: u32,
    block_size: u32,
    pad: u32,
    k: f64,
    beta_im: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpmvPush {
    n: u32,
    num_rhs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NearPush {
    nnz: u32,
    pad: u32,
    k: f64,
    beta_im: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NearRegularPush {
    num_reg: u32,
    n4: u32,
    n47: u32,
    pad: u32,
    k: f64,
    beta_im: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlockPush {
    n: u32,
    num_rhs: u32,
    block_size: u32,
    accum: u32,
    omega: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GsSweepPush {
    n: u32,
    num_rhs: u32,
    color_offset: u32,
    color_stride: u32,
    write_f64: u32,
    omega: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlockInvertPush {
    n: u32,
    block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvalPush {
    n_elem: u32,
    n_eval: u32,
    num_rhs: u32,
    pad: u32,
    k: f64,
    rpfact: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NodeInfoGpu {
    ranges: [u32; 4],
    parent_pad: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InterpTapGpu {
    src: u32,
    phi_flip: u32,
    weight: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct P2mPush {
    n_elem: u32,
    num_nodes: u32,
    k_dirs: u32,
    num_rhs: u32,
    k: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M2mPhiPush {
    num_nodes: u32,
    n_theta_c: u32,
    n_phi_c: u32,
    n_phi_f: u32,
    num_rhs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M2mThetaPush {
    num_parents: u32,
    num_children: u32,
    n_theta_c: u32,
    n_theta_f: u32,
    n_phi_f: u32,
    num_rhs: u32,
    k: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M2lPush {
    num_nodes: u32,
    k_dirs: u32,
    num_rhs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct L2lThetaPush {
    num_children: u32,
    num_parents: u32,
    n_theta_c: u32,
    n_theta_f: u32,
    n_phi_f: u32,
    num_rhs: u32,
    k: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct L2lPhiPush {
    num_nodes: u32,
    n_theta_c: u32,
    n_phi_c: u32,
    n_phi_f: u32,
    num_rhs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct L2pPush {
    n_elem: u32,
    num_leaves: u32,
    k_dirs: u32,
    num_rhs: u32,
    k: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GmresDotPush {
    n: u32,
    basis_len: u32,
    v_stride_rhs: u32,
    h_stride: u32,
    p_stride_rhs: u32,
    flag_slot: u32,
    rhs_map_0: u32,
    rhs_map_1: u32,
    is_pass2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GmresReducePush {
    basis_len: u32,
    h_stride: u32,
    p_stride_rhs: u32,
    norm_slot: u32,
    flag_slot: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GmresVecPush {
    n: u32,
    basis_len: u32,
    v_stride_rhs: u32,
    h_stride: u32,
    p_stride_rhs: u32,
    flag_slot: u32,
    rhs_map_0: u32,
    rhs_map_1: u32,
    mode: u32,
    is_pass2: u32,
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    mapped: *mut u8,
}

impl GpuBuffer {
    unsafe fn create(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        preferred: vk::MemoryPropertyFlags,
        fallback: vk::MemoryPropertyFlags,
    ) -> Result<Self, GpuError> {
        let alloc_size = size.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = device.create_buffer(&info, None)?;
        let req = device.get_buffer_memory_requirements(buffer);

        let mem_idx = find_memory_type(mem_props, req.memory_type_bits, preferred)
            .or_else(|| find_memory_type(mem_props, req.memory_type_bits, fallback))
            .ok_or_else(|| {
                GpuError::UnsupportedFeature("No compatible Vulkan memory type".into())
            })?;

        let is_host_visible = mem_props.memory_types[mem_idx as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let memory = device.allocate_memory(&alloc, None)?;
        device.bind_buffer_memory(buffer, memory, 0)?;

        let mapped = if is_host_visible {
            device.map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())? as *mut u8
        } else {
            ptr::null_mut()
        };

        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            mapped,
        })
    }

    unsafe fn create_staging(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, GpuError> {
        let alloc_size = size.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = device.create_buffer(&info, None)?;
        let req = device.get_buffer_memory_requirements(buffer);

        let mem_idx = find_staging_memory_type(mem_props, req.memory_type_bits).ok_or_else(|| {
            GpuError::UnsupportedFeature("No compatible Vulkan staging memory type".into())
        })?;

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let memory = device.allocate_memory(&alloc, None)?;
        device.bind_buffer_memory(buffer, memory, 0)?;

        let mapped =
            device.map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())? as *mut u8;

        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            mapped,
        })
    }

    fn is_mapped(&self) -> bool {
        !self.mapped.is_null()
    }

    unsafe fn destroy(&mut self, device: &ash::Device) {
        if !self.mapped.is_null() {
            device.unmap_memory(self.memory);
            self.mapped = ptr::null_mut();
        }
        device.destroy_buffer(self.buffer, None);
        device.free_memory(self.memory, None);
    }
}

struct ComputePipe {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ComputePipe {
    unsafe fn create(
        device: &ash::Device,
        cache: vk::PipelineCache,
        spv_bytes: &[u8],
        num_bindings: u32,
        push_size: u32,
    ) -> Result<Self, GpuError> {
        Self::create_with_spec(device, cache, spv_bytes, num_bindings, push_size, &[])
    }

    unsafe fn create_with_spec(
        device: &ash::Device,
        cache: vk::PipelineCache,
        spv_bytes: &[u8],
        num_bindings: u32,
        push_size: u32,
        spec_u32: &[(u32, u32)],
    ) -> Result<Self, GpuError> {
        let (chunks, rem) = spv_bytes.as_chunks::<4>();
        assert!(rem.is_empty());
        let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();

        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = device.create_shader_module(&module_info, None)?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..num_bindings)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();

        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size);
        let set_layouts = [set_layout];
        let push_ranges = [push_range];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let layout = device.create_pipeline_layout(&layout_info, None)?;

        let mut map_entries = Vec::with_capacity(spec_u32.len());
        let mut data_bytes = Vec::with_capacity(spec_u32.len() * 4);
        for &(id, val) in spec_u32 {
            map_entries.push(
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(data_bytes.len() as u32)
                    .size(4),
            );
            data_bytes.extend_from_slice(&val.to_ne_bytes());
        }
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(&data_bytes);

        let entry = c"main";
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry);
        if !spec_u32.is_empty() {
            stage = stage.specialization_info(&spec_info);
        }
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);

        let pipelines = device
            .create_compute_pipelines(cache, &[pipe_info], None)
            .map_err(|(_, e)| GpuError::Vulkan(e))?;
        device.destroy_shader_module(module, None);

        Ok(Self {
            set_layout,
            layout,
            pipeline: pipelines[0],
        })
    }

    unsafe fn destroy(&self, device: &ash::Device) {
        device.destroy_pipeline(self.pipeline, None);
        device.destroy_pipeline_layout(self.layout, None);
        device.destroy_descriptor_set_layout(self.set_layout, None);
    }
}

struct MeshGpuResources {
    n: usize,
    nnz: usize,
    num_special: usize,
    num_reg: usize,
    num_reg4: usize,
    num_reg47: usize,
    n_eval: usize,
    block_size: usize,
    pattern: Option<NearFieldPattern>,
    geom_f32: GpuBuffer,
    tile_info_f32: GpuBuffer,
    clusters_host: std::sync::Arc<Vec<ClusterInfoF32>>,
    p2m_jobs_buf: GpuBuffer,
    q_dir_f32: GpuBuffer,
    tgt_comp_ptr_buf: GpuBuffer,
    tgt_comp_list_buf: GpuBuffer,
    tgt_dir_ptr_buf: GpuBuffer,
    tgt_dir_list_buf: GpuBuffer,
    tgt_m2l_bin_ptr_buf: GpuBuffer,
    tgt_m2l_bins_buf: GpuBuffer,
    tgt_m2l_list_buf: GpuBuffer,
    wg_order_buf: GpuBuffer,
    p2m_num_jobs: u32,
    m2l_has_bins: bool,
    p2m_jobs_cap: usize,
    comp_list_cap: usize,
    dir_list_cap: usize,
    m2l_bins_cap: usize,
    m2l_list_cap: usize,
    q_rhs_stride: u32,
    bc_rigid_uploaded: bool,
    geom_f64: GpuBuffer,
    bc_f32: GpuBuffer,
    bc_f64: GpuBuffer,
    row_ptr: GpuBuffer,
    col_idx: GpuBuffer,
    pair_row: GpuBuffer,
    special_pairs: GpuBuffer,
    regular_pairs: GpuBuffer,
    near_vals: GpuBuffer,
    near_vals_f32: GpuBuffer,
    inv_blocks: GpuBuffer,
    block_gamma: GpuBuffer,
    vec_x: GpuBuffer,
    vec_z: GpuBuffer,
    vec_z_f32_a: GpuBuffer,
    vec_z_f32_b: GpuBuffer,
    vec_r: GpuBuffer,
    vec_y: GpuBuffer,
    eval_pts: GpuBuffer,
    eval_out: GpuBuffer,
    desc_pool: vk::DescriptorPool,
    ds_far_f32_z: vk::DescriptorSet,
    ds_far_f32_x: vk::DescriptorSet,
    ds_far_p2m_z: vk::DescriptorSet,
    ds_far_p2m_x: vk::DescriptorSet,
    ds_far_m2l: vk::DescriptorSet,
    ds_far_f64_z: vk::DescriptorSet,
    ds_far_f64_x: vk::DescriptorSet,
    ds_spmv_z: vk::DescriptorSet,
    ds_spmv_x: vk::DescriptorSet,
    ds_near: vk::DescriptorSet,
    ds_near_special: vk::DescriptorSet,
    ds_block_z: vk::DescriptorSet,
    ds_block_y: vk::DescriptorSet,
    ds_block_rz: vk::DescriptorSet,
    ds_block_ry: vk::DescriptorSet,
    ds_near_res_z: vk::DescriptorSet,
    ds_near_res_y: vk::DescriptorSet,
    ds_gs_z_ab: vk::DescriptorSet,
    ds_gs_z_ba: vk::DescriptorSet,
    ds_gs_y_ab: vk::DescriptorSet,
    ds_gs_y_ba: vk::DescriptorSet,
    ds_block_invert: vk::DescriptorSet,
    ds_eval: vk::DescriptorSet,
    ds_eval_f32: vk::DescriptorSet,
}

impl MeshGpuResources {
    fn total_bytes(&self) -> u64 {
        self.geom_f32.size
            + self.tile_info_f32.size
            + self.p2m_jobs_buf.size
            + self.q_dir_f32.size
            + self.tgt_comp_ptr_buf.size
            + self.tgt_comp_list_buf.size
            + self.tgt_dir_ptr_buf.size
            + self.tgt_dir_list_buf.size
            + self.tgt_m2l_bin_ptr_buf.size
            + self.tgt_m2l_bins_buf.size
            + self.tgt_m2l_list_buf.size
            + self.wg_order_buf.size
            + self.geom_f64.size
            + self.bc_f32.size
            + self.bc_f64.size
            + self.row_ptr.size
            + self.col_idx.size
            + self.pair_row.size
            + self.special_pairs.size
            + self.regular_pairs.size
            + self.near_vals.size
            + self.near_vals_f32.size
            + self.inv_blocks.size
            + self.block_gamma.size
            + self.vec_x.size
            + self.vec_z.size
            + self.vec_z_f32_a.size
            + self.vec_z_f32_b.size
            + self.vec_r.size
            + self.vec_y.size
            + self.eval_pts.size
            + self.eval_out.size
    }

    unsafe fn destroy(&mut self, device: &ash::Device) {
        device.destroy_descriptor_pool(self.desc_pool, None);
        self.geom_f32.destroy(device);
        self.tile_info_f32.destroy(device);
        self.p2m_jobs_buf.destroy(device);
        self.q_dir_f32.destroy(device);
        self.tgt_comp_ptr_buf.destroy(device);
        self.tgt_comp_list_buf.destroy(device);
        self.tgt_dir_ptr_buf.destroy(device);
        self.tgt_dir_list_buf.destroy(device);
        self.tgt_m2l_bin_ptr_buf.destroy(device);
        self.tgt_m2l_bins_buf.destroy(device);
        self.tgt_m2l_list_buf.destroy(device);
        self.wg_order_buf.destroy(device);
        self.geom_f64.destroy(device);
        self.bc_f32.destroy(device);
        self.bc_f64.destroy(device);
        self.row_ptr.destroy(device);
        self.col_idx.destroy(device);
        self.pair_row.destroy(device);
        self.special_pairs.destroy(device);
        self.regular_pairs.destroy(device);
        self.near_vals.destroy(device);
        self.near_vals_f32.destroy(device);
        self.inv_blocks.destroy(device);
        self.block_gamma.destroy(device);
        self.vec_x.destroy(device);
        self.vec_z.destroy(device);
        self.vec_z_f32_a.destroy(device);
        self.vec_z_f32_b.destroy(device);
        self.vec_r.destroy(device);
        self.vec_y.destroy(device);
        self.eval_pts.destroy(device);
        self.eval_out.destroy(device);
    }
}

struct MlfmmLevelGpu {
    num_nodes: usize,
    n_theta: usize,
    n_phi: usize,
    k_dirs: usize,
    node_centers: GpuBuffer,
    node_info: GpuBuffer,
    dirs: GpuBuffer,
    m2l_row_ptr: GpuBuffer,
    m2l_src: GpuBuffer,
    m2l_shift: GpuBuffer,
    translators: GpuBuffer,
    mult_buf: GpuBuffer,
    loc_buf: GpuBuffer,
    ds_m2l: vk::DescriptorSet,
    interp: Option<MlfmmInterpGpu>,
}

struct MlfmmInterpGpu {
    phi_interp_ptr: GpuBuffer,
    phi_interp_taps: GpuBuffer,
    theta_interp_ptr: GpuBuffer,
    theta_interp_taps: GpuBuffer,
    theta_anterp_ptr: GpuBuffer,
    theta_anterp_taps: GpuBuffer,
    phi_anterp_ptr: GpuBuffer,
    phi_anterp_taps: GpuBuffer,
    ds_m2m_phi: vk::DescriptorSet,
    ds_m2m_theta: vk::DescriptorSet,
    ds_l2l_theta: vk::DescriptorSet,
    ds_l2l_phi: vk::DescriptorSet,
}

struct MlfmmGpuResources {
    k: f64,
    elem_leaf: GpuBuffer,
    interp_tmp: GpuBuffer,
    levels: Vec<MlfmmLevelGpu>,
    desc_pool: vk::DescriptorPool,
    ds_p2m_z: vk::DescriptorSet,
    ds_p2m_x: vk::DescriptorSet,
    ds_l2p: vk::DescriptorSet,
}

impl MlfmmGpuResources {
    fn total_bytes(&self) -> u64 {
        let mut s = self.elem_leaf.size + self.interp_tmp.size;
        for lvl in &self.levels {
            s += lvl.node_centers.size
                + lvl.node_info.size
                + lvl.dirs.size
                + lvl.m2l_row_ptr.size
                + lvl.m2l_src.size
                + lvl.m2l_shift.size
                + lvl.translators.size
                + lvl.mult_buf.size
                + lvl.loc_buf.size;
            if let Some(interp) = &lvl.interp {
                s += interp.phi_interp_ptr.size
                    + interp.phi_interp_taps.size
                    + interp.theta_interp_ptr.size
                    + interp.theta_interp_taps.size
                    + interp.theta_anterp_ptr.size
                    + interp.theta_anterp_taps.size
                    + interp.phi_anterp_ptr.size
                    + interp.phi_anterp_taps.size;
            }
        }
        s
    }

    unsafe fn destroy(&mut self, device: &ash::Device) {
        device.destroy_descriptor_pool(self.desc_pool, None);
        self.elem_leaf.destroy(device);
        self.interp_tmp.destroy(device);
        for lvl in &mut self.levels {
            lvl.node_centers.destroy(device);
            lvl.node_info.destroy(device);
            lvl.dirs.destroy(device);
            lvl.m2l_row_ptr.destroy(device);
            lvl.m2l_src.destroy(device);
            lvl.m2l_shift.destroy(device);
            lvl.translators.destroy(device);
            lvl.mult_buf.destroy(device);
            lvl.loc_buf.destroy(device);
            if let Some(interp) = &mut lvl.interp {
                interp.phi_interp_ptr.destroy(device);
                interp.phi_interp_taps.destroy(device);
                interp.theta_interp_ptr.destroy(device);
                interp.theta_interp_taps.destroy(device);
                interp.theta_anterp_ptr.destroy(device);
                interp.theta_anterp_taps.destroy(device);
                interp.phi_anterp_ptr.destroy(device);
                interp.phi_anterp_taps.destroy(device);
            }
        }
    }
}

struct GmresGpuResources {
    n: usize,
    restart: usize,
    max_num_rhs: usize,
    v_basis: GpuBuffer,
    partials: GpuBuffer,
    h_tmp: GpuBuffer,
    h_buf: GpuBuffer,
    h_staging: Option<GpuBuffer>,
    desc_pool: vk::DescriptorPool,
    ds_dot: vk::DescriptorSet,
    ds_reduce: vk::DescriptorSet,
    ds_vec: vk::DescriptorSet,
}

impl GmresGpuResources {
    fn total_bytes(&self) -> u64 {
        self.v_basis.size + self.partials.size + self.h_tmp.size + self.h_buf.size
    }

    unsafe fn destroy(&mut self, device: &ash::Device) {
        device.destroy_descriptor_pool(self.desc_pool, None);
        self.v_basis.destroy(device);
        self.partials.destroy(device);
        self.h_tmp.destroy(device);
        self.h_buf.destroy(device);
        if let Some(mut stg) = self.h_staging.take() {
            stg.destroy(device);
        }
    }
}

pub struct VulkanBackend {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: vk::QueryPool,
    timestamp_period_ns: f64,
    timings: BackendTimings,
    vram_allocated_bytes: std::cell::Cell<u64>,
    vram_peak_bytes: std::cell::Cell<u64>,
    staging: std::cell::RefCell<Option<GpuBuffer>>,
    max_workgroup_count_x: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    info: DeviceInfo,
    pipe_far_f32: [ComputePipe; 4],
    pipe_far_p2m: [ComputePipe; 2],
    pipe_far_m2l: [ComputePipe; 2],
    pipe_far_f64: ComputePipe,
    pipe_spmv: ComputePipe,
    pipe_near: ComputePipe,
    pipe_near_f32: ComputePipe,
    pipe_near_special: ComputePipe,
    pipe_block: ComputePipe,
    pipe_block_gs: [ComputePipe; 2],
    pipe_block_invert: ComputePipe,
    pipe_near_res: ComputePipe,
    pipe_eval: ComputePipe,
    pipe_eval_f32: ComputePipe,
    pipe_gmres_dot: ComputePipe,
    pipe_gmres_reduce: ComputePipe,
    pipe_gmres_vec: ComputePipe,
    pipe_p2m: ComputePipe,
    pipe_m2m_phi: ComputePipe,
    pipe_m2m_theta: ComputePipe,
    pipe_m2l: ComputePipe,
    pipe_l2l_theta: ComputePipe,
    pipe_l2l_phi: ComputePipe,
    pipe_l2p: ComputePipe,
    mesh_res: Option<MeshGpuResources>,
    gmres_res: Option<GmresGpuResources>,
    mlfmm_res: Option<MlfmmGpuResources>,
    k: f64,
    all_rigid: bool,
    last_precision: PrecisionMode,
    near_precision: PrecisionMode,
    prec_sweeps: usize,
    use_mlfmm_next: bool,
    prefetched_plan: Option<(f64, std::thread::JoinHandle<FarPlanHost>)>,
}

impl VulkanBackend {
    pub fn new() -> Result<Self, GpuError> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| GpuError::VulkanLoad(e.to_string()))?;
            let app_info = vk::ApplicationInfo::default()
                .application_name(c"gpu-hrtf")
                .application_version(vk::make_api_version(0, 0, 1, 0))
                .engine_name(c"gpu-hrtf")
                .engine_version(vk::make_api_version(0, 0, 1, 0))
                .api_version(vk::make_api_version(0, 1, 3, 0));

            let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry.create_instance(&inst_info, None)?;

            let pdevices = instance.enumerate_physical_devices()?;
            if pdevices.is_empty() {
                instance.destroy_instance(None);
                return Err(GpuError::NoDevice);
            }

            let chosen_idx = select_physical_device(&instance, &pdevices)?;
            let pdev = pdevices[chosen_idx];
            let props = instance.get_physical_device_properties(pdev);
            let feats = instance.get_physical_device_features(pdev);
            let mem_props = instance.get_physical_device_memory_properties(pdev);

            let mut sub_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub_props);
            instance.get_physical_device_properties2(pdev, &mut props2);

            if feats.shader_float64 == vk::FALSE {
                instance.destroy_instance(None);
                return Err(GpuError::UnsupportedFeature(
                    "Device does not support shaderFloat64".into(),
                ));
            }

            let queue_families = instance.get_physical_device_queue_family_properties(pdev);
            let qf_index = queue_families
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|(i, _)| i as u32)
                .ok_or(GpuError::NoDevice)?;

            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qf_index)
                .queue_priorities(&priorities);
            let enabled_feats = vk::PhysicalDeviceFeatures::default().shader_float64(true);
            let queue_infos = [queue_info];
            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_features(&enabled_feats);
            let device = instance.create_device(pdev, &dev_info, None)?;
            let queue = device.get_device_queue(qf_index, 0);

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(qf_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = device.create_command_pool(&pool_info, None)?;

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd_buf = device.allocate_command_buffers(&alloc_info)?[0];

            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let timestamp_valid = queue_families[qf_index as usize].timestamp_valid_bits > 0
                && props.limits.timestamp_period > 0.0;
            let (query_pool, timestamp_period_ns) = if timestamp_valid {
                let qp_info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(8);
                (
                    device.create_query_pool(&qp_info, None)?,
                    props.limits.timestamp_period as f64,
                )
            } else {
                (vk::QueryPool::null(), 0.0)
            };

            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut device_local_bytes = 0u64;
            for i in 0..mem_props.memory_heap_count as usize {
                if mem_props.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                {
                    device_local_bytes = device_local_bytes.max(mem_props.memory_heaps[i].size);
                }
            }
            let uma_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let unified_memory = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                && (0..mem_props.memory_type_count as usize).any(|i| {
                    let mt = mem_props.memory_types[i];
                    mt.property_flags.contains(uma_flags)
                        && mem_props.memory_heaps[mt.heap_index as usize].size >= 1024 * 1024 * 1024
                });

            let info = DeviceInfo {
                name,
                is_gpu: props.device_type != vk::PhysicalDeviceType::CPU,
                unified_memory,
                device_local_bytes,
                fp64_supported: true,
                subgroup_size: sub_props.subgroup_size,
            };

            let (pipe_cache, pipe_cache_path) = load_disk_pipeline_cache(&device, &props);

            let far_f32_push = size_of::<FarF32Push>() as u32;
            let pipe_far_f32 = [
                ComputePipe::create_with_spec(
                    &device,
                    pipe_cache,
                    SPV_BEM_FAR_F32_RHS1,
                    11,
                    far_f32_push,
                    &[(1, 0)],
                )?,
                ComputePipe::create_with_spec(
                    &device,
                    pipe_cache,
                    SPV_BEM_FAR_F32_RHS1,
                    11,
                    far_f32_push,
                    &[(1, 1)],
                )?,
                ComputePipe::create_with_spec(
                    &device,
                    pipe_cache,
                    SPV_BEM_FAR_F32_RHS2,
                    11,
                    far_f32_push,
                    &[(1, 0)],
                )?,
                ComputePipe::create_with_spec(
                    &device,
                    pipe_cache,
                    SPV_BEM_FAR_F32_RHS2,
                    11,
                    far_f32_push,
                    &[(1, 1)],
                )?,
            ];
            let p2m_push = size_of::<FarP2mPush>() as u32;
            let pipe_far_p2m = [
                ComputePipe::create(&device, pipe_cache, SPV_FAR_P2M_DIR_RHS1, 5, p2m_push)?,
                ComputePipe::create(&device, pipe_cache, SPV_FAR_P2M_DIR_RHS2, 5, p2m_push)?,
            ];
            let m2l_push = size_of::<FarM2lPush>() as u32;
            let pipe_far_m2l = [
                ComputePipe::create(&device, pipe_cache, SPV_FAR_M2L_L2P_RHS1, 8, m2l_push)?,
                ComputePipe::create(&device, pipe_cache, SPV_FAR_M2L_L2P_RHS2, 8, m2l_push)?,
            ];
            let pipe_far_f64 = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_BEM_FAR_F64,
                4,
                size_of::<FarF64Push>() as u32,
            )?;
            let pipe_spmv = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_SPMV_CSR_F64,
                5,
                size_of::<SpmvPush>() as u32,
            )?;
            let pipe_near = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_NEAR_ASSEMBLE_F64,
                7,
                size_of::<NearRegularPush>() as u32,
            )?;
            let pipe_near_f32 = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_NEAR_ASSEMBLE_F32,
                7,
                size_of::<NearRegularPush>() as u32,
            )?;
            let pipe_near_special = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_NEAR_SPECIAL_F64,
                7,
                size_of::<NearPush>() as u32,
            )?;
            let pipe_block = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_BLOCK_JACOBI_F64,
                4,
                size_of::<BlockPush>() as u32,
            )?;
            let gs_push = size_of::<GsSweepPush>() as u32;
            let pipe_block_gs = [
                ComputePipe::create(&device, pipe_cache, SPV_BLOCK_GS_F32_RHS1, 9, gs_push)?,
                ComputePipe::create(&device, pipe_cache, SPV_BLOCK_GS_F32_RHS2, 9, gs_push)?,
            ];
            let pipe_block_invert = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_BLOCK_INVERT_F64,
                5,
                size_of::<BlockInvertPush>() as u32,
            )?;
            let pipe_near_res = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_NEAR_RESIDUAL_F64,
                6,
                size_of::<SpmvPush>() as u32,
            )?;
            let pipe_eval = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_EVAL_GRID_F64,
                5,
                size_of::<EvalPush>() as u32,
            )?;
            let pipe_eval_f32 = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_EVAL_GRID_F32,
                5,
                size_of::<EvalPush>() as u32,
            )?;
            let pipe_gmres_dot = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_GMRES_CGS_DOT,
                4,
                size_of::<GmresDotPush>() as u32,
            )?;
            let pipe_gmres_reduce = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_GMRES_CGS_REDUCE,
                3,
                size_of::<GmresReducePush>() as u32,
            )?;
            let pipe_gmres_vec = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_GMRES_VEC_OPS,
                6,
                size_of::<GmresVecPush>() as u32,
            )?;
            let pipe_p2m = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_P2M,
                7,
                size_of::<P2mPush>() as u32,
            )?;
            let pipe_m2m_phi = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_M2M_PHI,
                4,
                size_of::<M2mPhiPush>() as u32,
            )?;
            let pipe_m2m_theta = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_M2M_THETA,
                8,
                size_of::<M2mThetaPush>() as u32,
            )?;
            let pipe_m2l = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_M2L,
                6,
                size_of::<M2lPush>() as u32,
            )?;
            let pipe_l2l_theta = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_L2L_THETA,
                8,
                size_of::<L2lThetaPush>() as u32,
            )?;
            let pipe_l2l_phi = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_L2L_PHI,
                4,
                size_of::<L2lPhiPush>() as u32,
            )?;
            let pipe_l2p = ComputePipe::create(
                &device,
                pipe_cache,
                SPV_MLFMM_L2P,
                6,
                size_of::<L2pPush>() as u32,
            )?;

            save_and_destroy_pipeline_cache(&device, pipe_cache, pipe_cache_path.as_deref());

            Ok(Self {
                _entry: entry,
                instance,
                device,
                queue,
                cmd_pool,
                cmd_buf,
                fence,
                query_pool,
                timestamp_period_ns,
                timings: BackendTimings::default(),
                vram_allocated_bytes: std::cell::Cell::new(0),
                vram_peak_bytes: std::cell::Cell::new(0),
                staging: std::cell::RefCell::new(None),
                max_workgroup_count_x: props.limits.max_compute_work_group_count[0],
                mem_props,
                info,
                pipe_far_f32,
                pipe_far_p2m,
                pipe_far_m2l,
                pipe_far_f64,
                pipe_spmv,
                pipe_near,
                pipe_near_f32,
                pipe_near_special,
                pipe_block,
                pipe_block_gs,
                pipe_block_invert,
                pipe_near_res,
                pipe_eval,
                pipe_eval_f32,
                pipe_gmres_dot,
                pipe_gmres_reduce,
                pipe_gmres_vec,
                pipe_p2m,
                pipe_m2m_phi,
                pipe_m2m_theta,
                pipe_m2l,
                pipe_l2l_theta,
                pipe_l2l_phi,
                pipe_l2p,
                mesh_res: None,
                gmres_res: None,
                mlfmm_res: None,
                k: 0.0,
                all_rigid: true,
                last_precision: PrecisionMode::Mixed,
                near_precision: PrecisionMode::Fp64,
                prec_sweeps: std::env::var("GPU_HRTF_PREC_SWEEPS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(NEAR_PREC_SWEEPS),
                use_mlfmm_next: false,
                prefetched_plan: None,
            })
        }
    }

    unsafe fn alloc_storage(&self, bytes: usize) -> Result<GpuBuffer, GpuError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let preferred = if self.info.unified_memory {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let fallback = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let buf = GpuBuffer::create(
            &self.device,
            &self.mem_props,
            bytes as vk::DeviceSize,
            usage,
            preferred,
            fallback,
        )?;
        self.track_alloc(buf.size);
        Ok(buf)
    }

    fn track_alloc(&self, size: u64) {
        let cur = self.vram_allocated_bytes.get().saturating_add(size);
        self.vram_allocated_bytes.set(cur);
        if cur > self.vram_peak_bytes.get() {
            self.vram_peak_bytes.set(cur);
        }
    }

    fn track_free(&self, size: u64) {
        let cur = self.vram_allocated_bytes.get().saturating_sub(size);
        self.vram_allocated_bytes.set(cur);
    }

    unsafe fn alloc_readback(&self, bytes: usize) -> Result<GpuBuffer, GpuError> {
        if !self.info.unified_memory {
            return self.alloc_storage(bytes);
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let preferred = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let fallback = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let buf = GpuBuffer::create(
            &self.device,
            &self.mem_props,
            bytes as vk::DeviceSize,
            usage,
            preferred,
            fallback,
        )?;
        self.track_alloc(buf.size);
        Ok(buf)
    }

    unsafe fn with_staging<F>(&self, min_bytes: usize, f: F) -> Result<(), GpuError>
    where
        F: FnOnce(&GpuBuffer) -> Result<(), GpuError>,
    {
        let mut slot = self.staging.borrow_mut();
        let need_realloc = match slot.as_ref() {
            Some(buf) => (buf.size as usize) < min_bytes,
            None => true,
        };
        if need_realloc {
            if let Some(mut old) = slot.take() {
                old.destroy(&self.device);
            }
            let cap = min_bytes.next_power_of_two().max(64 * 1024);
            let buf = GpuBuffer::create_staging(
                &self.device,
                &self.mem_props,
                cap as vk::DeviceSize,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            *slot = Some(buf);
        }
        f(slot.as_ref().unwrap())
    }

    unsafe fn upload_bytes_offset(
        &self,
        dst: &GpuBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<(), GpuError> {
        if data.is_empty() {
            return Ok(());
        }
        if dst.is_mapped() {
            ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped.add(byte_offset), data.len());
            return Ok(());
        }
        self.with_staging(data.len(), |staging| {
            ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len());
            self.submit_one_shot(|dev, cmd| {
                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(byte_offset as vk::DeviceSize)
                    .size(data.len() as vk::DeviceSize);
                dev.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &[region]);
            })
        })
    }

    unsafe fn upload_bytes(&self, dst: &GpuBuffer, data: &[u8]) -> Result<(), GpuError> {
        self.upload_bytes_offset(dst, 0, data)
    }

    unsafe fn download_bytes(&self, src: &GpuBuffer, out: &mut [u8]) -> Result<(), GpuError> {
        if out.is_empty() {
            return Ok(());
        }
        if src.is_mapped() {
            ptr::copy_nonoverlapping(src.mapped, out.as_mut_ptr(), out.len());
            return Ok(());
        }
        self.with_staging(out.len(), |staging| {
            self.submit_one_shot(|dev, cmd| {
                let region = vk::BufferCopy::default().size(out.len() as vk::DeviceSize);
                dev.cmd_copy_buffer(cmd, src.buffer, staging.buffer, &[region]);
            })?;
            ptr::copy_nonoverlapping(staging.mapped, out.as_mut_ptr(), out.len());
            Ok(())
        })
    }

    unsafe fn submit_one_shot<F>(&self, record: F) -> Result<(), GpuError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
        self.device
            .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.device.begin_command_buffer(self.cmd_buf, &begin)?;
        record(&self.device, self.cmd_buf);
        self.device.end_command_buffer(self.cmd_buf)?;

        self.device.reset_fences(&[self.fence])?;
        let cmds = [self.cmd_buf];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        self.device
            .queue_submit(self.queue, &[submit], self.fence)?;
        self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
        Ok(())
    }

    unsafe fn read_timestamps(&self, count: u32) -> [u64; 8] {
        let mut ts = [0u64; 8];
        if self.query_pool != vk::QueryPool::null() && count > 0 {
            let _ = self.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut ts[..count as usize],
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        ts
    }

    fn ts_ms(&self, start: u64, end: u64) -> f64 {
        if self.query_pool == vk::QueryPool::null() || end < start {
            0.0
        } else {
            ((end - start) as f64) * self.timestamp_period_ns * 1e-6
        }
    }

    unsafe fn write_descriptor_set(&self, ds: vk::DescriptorSet, buffers: &[&GpuBuffer]) {
        let infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(0)
                    .range(b.size)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        self.device.update_descriptor_sets(&writes, &[]);
    }

    unsafe fn upload_taps(&self, taps: &[InterpTap]) -> Result<GpuBuffer, GpuError> {
        let host: Vec<InterpTapGpu> = taps
            .iter()
            .map(|t| InterpTapGpu {
                src: t.src,
                phi_flip: t.phi_flip,
                weight: t.weight,
            })
            .collect();
        let buf = self.alloc_storage(host.len().max(1) * size_of::<InterpTapGpu>())?;
        if !host.is_empty() {
            self.upload_bytes(&buf, bytemuck::cast_slice(&host))?;
        }
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_far_f32(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        res: &MeshGpuResources,
        num_rhs: u32,
        use_z: bool,
        k: f64,
        beta_im: f64,
    ) {
        let n = res.n as u32;
        let num_t64 = n.div_ceil(64);

        let mut accum_y = 0u32;
        if self.all_rigid && res.p2m_num_jobs > 0 {
            let pipe_p2m = &self.pipe_far_p2m[if num_rhs > 1 { 1 } else { 0 }];
            let ds_p2m = if use_z {
                res.ds_far_p2m_z
            } else {
                res.ds_far_p2m_x
            };
            let p2m_push = FarP2mPush {
                n,
                num_jobs: res.p2m_num_jobs,
                q_rhs_stride: res.q_rhs_stride,
                k: k as f32,
            };
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_p2m.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe_p2m.layout,
                0,
                &[ds_p2m],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                pipe_p2m.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&p2m_push),
            );
            dev.cmd_dispatch(cmd, res.p2m_num_jobs, 1, 1);

            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );

            if res.m2l_has_bins {
                let pipe_m2l = &self.pipe_far_m2l[if num_rhs > 1 { 1 } else { 0 }];
                let m2l_push = FarM2lPush {
                    n,
                    num_rhs,
                    q_rhs_stride: res.q_rhs_stride,
                    pad: 0,
                    k: k as f32,
                    beta_im: beta_im as f32,
                };
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_m2l.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe_m2l.layout,
                    0,
                    &[res.ds_far_m2l],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    pipe_m2l.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&m2l_push),
                );
                dev.cmd_dispatch(cmd, num_t64, 1, 1);
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                accum_y = 1;
            }
        }

        let push = FarF32Push {
            n,
            num_rhs,
            block_size: res.block_size as u32,
            q_rhs_stride: res.q_rhs_stride,
            k: k as f32,
            beta_im: beta_im as f32,
            accum_y,
        };
        let variant = (if num_rhs > 1 { 2 } else { 0 }) | (if self.all_rigid { 1 } else { 0 });
        let pipe = &self.pipe_far_f32[variant];
        let ds_far = if use_z {
            res.ds_far_f32_z
        } else {
            res.ds_far_f32_x
        };
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe.layout,
            0,
            &[ds_far],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            pipe.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&push),
        );
        dev.cmd_dispatch(cmd, num_t64, 1, 1);
    }

    unsafe fn record_preconditioner(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        res: &MeshGpuResources,
        num_rhs: u32,
        to_z: bool,
    ) {
        let n = res.n as u32;
        let bs = res.block_size as u32;
        let block_groups = n.div_ceil(bs);
        let spmv_groups = n.div_ceil(8);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

        let ds_init = if to_z { res.ds_block_z } else { res.ds_block_y };
        let ds_res = if to_z {
            res.ds_near_res_z
        } else {
            res.ds_near_res_y
        };
        let ds_corr = if to_z {
            res.ds_block_rz
        } else {
            res.ds_block_ry
        };

        let init_push = BlockPush {
            n,
            num_rhs,
            block_size: bs,
            accum: 0,
            omega: 1.0,
        };
        dev.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.pipe_block.pipeline,
        );
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.pipe_block.layout,
            0,
            &[ds_init],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            self.pipe_block.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&init_push),
        );
        dev.cmd_dispatch(cmd, block_groups, 1, 1);

        if bs == 32 {
            // Fused FP32 Red-Black (2-color) Block Gauss-Seidel with ping-pong z_f32_a <-> z_f32_b
            let pipe_gs = &self.pipe_block_gs[if num_rhs > 1 { 1 } else { 0 }];
            let (ds_ab, ds_ba) = if to_z {
                (res.ds_gs_z_ab, res.ds_gs_z_ba)
            } else {
                (res.ds_gs_y_ab, res.ds_gs_y_ba)
            };
            let color_stride = 2u32;
            let sweeps = self.prec_sweeps;
            let omega = NEAR_PREC_OMEGA as f32;
            let mut use_ab = true;
            for s in 0..sweeps {
                let is_last_sweep = s + 1 == sweeps;
                for color in 0..color_stride {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    let gs_push = GsSweepPush {
                        n,
                        num_rhs,
                        color_offset: color,
                        color_stride,
                        write_f64: u32::from(is_last_sweep && color + 1 == color_stride),
                        omega,
                    };
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_gs.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipe_gs.layout,
                        0,
                        &[if use_ab { ds_ab } else { ds_ba }],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        pipe_gs.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&gs_push),
                    );
                    dev.cmd_dispatch(cmd, block_groups.div_ceil(color_stride), 1, 1);
                    use_ab = !use_ab;
                }
            }
            return;
        }

        let res_push = SpmvPush { n, num_rhs };
        let corr_push = BlockPush {
            n,
            num_rhs,
            block_size: bs,
            accum: 1,
            omega: NEAR_PREC_OMEGA,
        };
        for _ in 0..NEAR_PREC_SWEEPS {
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_near_res.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_near_res.layout,
                0,
                &[ds_res],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_near_res.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&res_push),
            );
            dev.cmd_dispatch(cmd, spmv_groups, 1, 1);

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_block.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_block.layout,
                0,
                &[ds_corr],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_block.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&corr_push),
            );
            dev.cmd_dispatch(cmd, block_groups, 1, 1);
        }
    }

    unsafe fn record_mlfmm_far(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        res: &MeshGpuResources,
        mlfmm: &MlfmmGpuResources,
        num_rhs: u32,
        preconditioned: bool,
    ) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let sync = |dev: &ash::Device, cmd: vk::CommandBuffer| {
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        };

        let num_levels = mlfmm.levels.len();
        let leaf_idx = num_levels - 1;
        let leaf = &mlfmm.levels[leaf_idx];

        let p2m_push = P2mPush {
            n_elem: res.n as u32,
            num_nodes: leaf.num_nodes as u32,
            k_dirs: leaf.k_dirs as u32,
            num_rhs,
            k: mlfmm.k,
        };
        let ds_p2m = if preconditioned {
            mlfmm.ds_p2m_z
        } else {
            mlfmm.ds_p2m_x
        };
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_p2m.pipeline);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.pipe_p2m.layout,
            0,
            &[ds_p2m],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            self.pipe_p2m.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&p2m_push),
        );
        dev.cmd_dispatch(
            cmd,
            leaf.num_nodes as u32,
            (leaf.k_dirs as u32).div_ceil(64),
            1,
        );
        sync(dev, cmd);

        for idx in (0..leaf_idx).rev() {
            let parent = &mlfmm.levels[idx];
            let child = &mlfmm.levels[idx + 1];
            let interp = parent.interp.as_ref().unwrap();

            let phi_push = M2mPhiPush {
                num_nodes: child.num_nodes as u32,
                n_theta_c: child.n_theta as u32,
                n_phi_c: child.n_phi as u32,
                n_phi_f: parent.n_phi as u32,
                num_rhs,
            };
            let mid_stride = (child.n_theta * parent.n_phi) as u32;
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_m2m_phi.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_m2m_phi.layout,
                0,
                &[interp.ds_m2m_phi],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_m2m_phi.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&phi_push),
            );
            dev.cmd_dispatch(cmd, child.num_nodes as u32, mid_stride.div_ceil(64), 1);
            sync(dev, cmd);

            let th_push = M2mThetaPush {
                num_parents: parent.num_nodes as u32,
                num_children: child.num_nodes as u32,
                n_theta_c: child.n_theta as u32,
                n_theta_f: parent.n_theta as u32,
                n_phi_f: parent.n_phi as u32,
                num_rhs,
                k: mlfmm.k,
            };
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_m2m_theta.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_m2m_theta.layout,
                0,
                &[interp.ds_m2m_theta],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_m2m_theta.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&th_push),
            );
            dev.cmd_dispatch(
                cmd,
                parent.num_nodes as u32,
                (parent.k_dirs as u32).div_ceil(64),
                1,
            );
            sync(dev, cmd);
        }

        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_m2l.pipeline);
        for lvl in &mlfmm.levels {
            let m2l_push = M2lPush {
                num_nodes: lvl.num_nodes as u32,
                k_dirs: lvl.k_dirs as u32,
                num_rhs,
            };
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_m2l.layout,
                0,
                &[lvl.ds_m2l],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_m2l.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&m2l_push),
            );
            dev.cmd_dispatch(
                cmd,
                lvl.num_nodes as u32,
                (lvl.k_dirs as u32).div_ceil(64),
                1,
            );
        }
        sync(dev, cmd);

        for idx in 0..leaf_idx {
            let parent = &mlfmm.levels[idx];
            let child = &mlfmm.levels[idx + 1];
            let interp = parent.interp.as_ref().unwrap();

            let th_push = L2lThetaPush {
                num_children: child.num_nodes as u32,
                num_parents: parent.num_nodes as u32,
                n_theta_c: child.n_theta as u32,
                n_theta_f: parent.n_theta as u32,
                n_phi_f: parent.n_phi as u32,
                num_rhs,
                k: mlfmm.k,
            };
            let mid_stride = (child.n_theta * parent.n_phi) as u32;
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_l2l_theta.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_l2l_theta.layout,
                0,
                &[interp.ds_l2l_theta],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_l2l_theta.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&th_push),
            );
            dev.cmd_dispatch(cmd, child.num_nodes as u32, mid_stride.div_ceil(64), 1);
            sync(dev, cmd);

            let phi_push = L2lPhiPush {
                num_nodes: child.num_nodes as u32,
                n_theta_c: child.n_theta as u32,
                n_phi_c: child.n_phi as u32,
                n_phi_f: parent.n_phi as u32,
                num_rhs,
            };
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_l2l_phi.pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_l2l_phi.layout,
                0,
                &[interp.ds_l2l_phi],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipe_l2l_phi.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&phi_push),
            );
            dev.cmd_dispatch(
                cmd,
                child.num_nodes as u32,
                (child.k_dirs as u32).div_ceil(64),
                1,
            );
            sync(dev, cmd);
        }

        let l2p_push = L2pPush {
            n_elem: res.n as u32,
            num_leaves: leaf.num_nodes as u32,
            k_dirs: leaf.k_dirs as u32,
            num_rhs,
            k: mlfmm.k,
        };
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_l2p.pipeline);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.pipe_l2p.layout,
            0,
            &[mlfmm.ds_l2p],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            self.pipe_l2p.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&l2p_push),
        );
        dev.cmd_dispatch(cmd, (res.n as u32).div_ceil(64), 1, 1);
    }
}

impl ComputeBackend for VulkanBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn prepare_mesh(
        &mut self,
        mesh: &Mesh,
        near: &NearFieldPattern,
        eval_points: &[Vec3],
    ) -> Result<(), GpuError> {
        unsafe {
            if let Some(mut old_gmres) = self.gmres_res.take() {
                self.device.device_wait_idle()?;
                self.track_free(old_gmres.total_bytes());
                old_gmres.destroy(&self.device);
            }
            if let Some(mut old_fmm) = self.mlfmm_res.take() {
                self.device.device_wait_idle()?;
                self.track_free(old_fmm.total_bytes());
                old_fmm.destroy(&self.device);
            }
            if let Some((_, handle)) = self.prefetched_plan.take() {
                let _ = handle.join();
            }
            if let Some(mut old) = self.mesh_res.take() {
                self.device.device_wait_idle()?;
                self.track_free(old.total_bytes());
                old.destroy(&self.device);
            }

            let n = mesh.elements.len();
            let nnz = near.nnz();
            let n_eval = eval_points.len();
            let bs = near.block_size;
            let num_blocks = n.div_ceil(bs);

            let geom_f32_host: Vec<ElemGeomF32> = mesh
                .elements
                .par_iter()
                .enumerate()
                .map(|(j, el)| {
                    let [v0, v1, v2] = el.vertices;
                    let q0 = (4.0 * v0 + v1 + v2) * (1.0 / 6.0) - el.centroid;
                    let q1 = (v0 + 4.0 * v1 + v2) * (1.0 / 6.0) - el.centroid;
                    ElemGeomF32 {
                        centroid_w3: [
                            el.centroid.x as f32,
                            el.centroid.y as f32,
                            el.centroid.z as f32,
                            (el.area / (12.0 * std::f64::consts::PI)) as f32,
                        ],
                        normal_thresh2: [
                            el.normal.x as f32,
                            el.normal.y as f32,
                            el.normal.z as f32,
                            near.thresh_sq[j] as f32,
                        ],
                        q0_pad: [q0.x as f32, q0.y as f32, q0.z as f32, 0.0],
                        q1_pad: [q1.x as f32, q1.y as f32, q1.z as f32, 0.0],
                    }
                })
                .collect();

            let geom_f64_host: Vec<ElemGeomF64> = mesh
                .elements
                .par_iter()
                .enumerate()
                .map(|(j, el)| ElemGeomF64 {
                    v0_area: [
                        el.vertices[0].x,
                        el.vertices[0].y,
                        el.vertices[0].z,
                        el.area,
                    ],
                    v1_jac: [
                        el.vertices[1].x,
                        el.vertices[1].y,
                        el.vertices[1].z,
                        el.jacobian,
                    ],
                    v2_thresh2: [
                        el.vertices[2].x,
                        el.vertices[2].y,
                        el.vertices[2].z,
                        near.thresh_sq[j],
                    ],
                    centroid_pad: [el.centroid.x, el.centroid.y, el.centroid.z, 0.0],
                    normal_pad: [el.normal.x, el.normal.y, el.normal.z, 0.0],
                })
                .collect();

            let eval_host: Vec<[f64; 4]> =
                eval_points.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();

            let num_t64 = n.div_ceil(64);
            let num_t256 = n.div_ceil(256);
            let num_t32 = n.div_ceil(32);
            let num_t512 = n.div_ceil(512);
            let mut tile_info_host: Vec<ClusterInfoF32> = (0..num_t64)
                .into_par_iter()
                .map(|t| {
                    let start = t * 64;
                    let end = (start + 64).min(n);
                    build_cluster_info(mesh, &near.thresh_sq, start, end, 64)
                })
                .collect();
            let t256_host: Vec<ClusterInfoF32> = (0..num_t256)
                .into_par_iter()
                .map(|t| {
                    let start = t * 256;
                    let end = (start + 256).min(n);
                    build_cluster_info(mesh, &near.thresh_sq, start, end, 256)
                })
                .collect();
            let t32_host: Vec<ClusterInfoF32> = (0..num_t32)
                .into_par_iter()
                .map(|t| {
                    let start = t * 32;
                    let end = (start + 32).min(n);
                    build_cluster_info(mesh, &near.thresh_sq, start, end, 32)
                })
                .collect();
            let t512_host: Vec<ClusterInfoF32> = (0..num_t512)
                .into_par_iter()
                .map(|t| {
                    let start = t * 512;
                    let end = (start + 512).min(n);
                    build_cluster_info(mesh, &near.thresh_sq, start, end, 512)
                })
                .collect();
            tile_info_host.extend_from_slice(&t256_host);
            tile_info_host.extend_from_slice(&t32_host);
            tile_info_host.extend_from_slice(&t512_host);

            let geom_f32 = self.alloc_storage(n * size_of::<ElemGeomF32>())?;
            let tile_info_f32 =
                self.alloc_storage(tile_info_host.len().max(1) * size_of::<ClusterInfoF32>())?;
            let p2m_jobs_cap = 16usize;
            let comp_list_cap = 16usize;
            let dir_list_cap = 16usize;
            let m2l_bins_cap = 16usize;
            let m2l_list_cap = 16usize;
            let q_rhs_stride = (p2m_jobs_cap * 14) as u32;
            let p2m_jobs_buf = self.alloc_storage(p2m_jobs_cap * size_of::<P2mJobF32>())?;
            let q_dir_f32 = self.alloc_storage(2 * (q_rhs_stride as usize) * 32)?;
            let tgt_comp_ptr_buf = self.alloc_storage((num_t64 + 1) * size_of::<u32>())?;
            let tgt_comp_list_buf = self.alloc_storage(comp_list_cap * size_of::<[u32; 2]>())?;
            let tgt_dir_ptr_buf = self.alloc_storage((num_t64 + 1) * size_of::<u32>())?;
            let tgt_dir_list_buf = self.alloc_storage(dir_list_cap * size_of::<[u32; 4]>())?;
            let tgt_m2l_bin_ptr_buf = self.alloc_storage((num_t64 + 1) * size_of::<u32>())?;
            let tgt_m2l_bins_buf = self.alloc_storage(m2l_bins_cap * size_of::<TgtM2lBinF32>())?;
            let tgt_m2l_list_buf = self.alloc_storage(m2l_list_cap * size_of::<[u32; 2]>())?;
            let wg_order_buf = self.alloc_storage(num_t64.max(1) * size_of::<u32>())?;
            let identity_wg: Vec<u32> = (0..num_t64 as u32).collect();
            if !identity_wg.is_empty() {
                self.upload_bytes(&wg_order_buf, bytemuck::cast_slice(&identity_wg))?;
            }
            let geom_f64 = self.alloc_storage(n * size_of::<ElemGeomF64>())?;
            let bc_f32 = self.alloc_storage(n * size_of::<ElemBcF32>())?;
            let bc_f64 = self.alloc_storage(n * size_of::<ElemBcF64>())?;
            // Partition near-field pairs in parallel:
            //   special: diagonal (i == j) first, then subdivided (dist^2 < 1.69 * area_j)
            //   regular: pre-sorted by quadrature order (4-pt, 7-pt, 13-pt) for 0% warp divergence
            let pair_classes: Vec<u8> = (0..nnz)
                .into_par_iter()
                .map(|p| {
                    let i = near.pair_row[p] as usize;
                    let j = near.col_idx[p] as usize;
                    if i == j {
                        0u8
                    } else {
                        let dc = mesh.elements[j].centroid - mesh.elements[i].centroid;
                        let dist2 = dc.norm_sq();
                        let area_j = mesh.elements[j].area;
                        if dist2 < 1.69 * area_j {
                            1u8
                        } else {
                            let ratdis = (dist2 / area_j).sqrt();
                            let x = 0.5 / ratdis.max(1e-6);
                            let x2 = x * x;
                            let mut pw = x * x2 * x2;
                            let mut ord = 6u8;
                            for m in 2..=6 {
                                let mf = m as f64;
                                let eg = 32.0 * pw;
                                let eh = 64.0 * (2.0 * mf + 1.0) * pw * x;
                                let ee = 128.0 * (mf + 1.0) * (2.0 * mf + 1.0) * pw * x2;
                                if eg < 1e-3 && eh < 1e-3 && ee < 1e-3 {
                                    ord = m as u8;
                                    break;
                                }
                                pw *= x2;
                            }
                            if ord == 2 {
                                2u8
                            } else if ord == 3 {
                                3u8
                            } else {
                                4u8
                            }
                        }
                    }
                })
                .collect();

            let mut diag_pairs = Vec::with_capacity(n);
            let mut subdiv_pairs = Vec::with_capacity(nnz / 8);
            let mut reg4_pairs = Vec::with_capacity(nnz / 2);
            let mut reg7_pairs = Vec::with_capacity(nnz / 3);
            let mut reg13_pairs = Vec::with_capacity(nnz / 6);
            for (p, &cls) in pair_classes.iter().enumerate() {
                let pu = p as u32;
                match cls {
                    0 => diag_pairs.push(pu),
                    1 => subdiv_pairs.push(pu),
                    2 => reg4_pairs.push(pu),
                    3 => reg7_pairs.push(pu),
                    _ => reg13_pairs.push(pu),
                }
            }
            diag_pairs.extend_from_slice(&subdiv_pairs);
            let special_pairs_host = diag_pairs;
            let num_special = special_pairs_host.len();
            let num_reg4 = reg4_pairs.len();
            let num_reg47 = num_reg4 + reg7_pairs.len();
            let mut regular_pairs_host = reg4_pairs;
            regular_pairs_host.extend_from_slice(&reg7_pairs);
            regular_pairs_host.extend_from_slice(&reg13_pairs);
            let num_reg = regular_pairs_host.len();

            let row_ptr = self.alloc_storage((n + 1) * size_of::<u32>())?;
            let col_idx = self.alloc_storage(nnz.max(1) * size_of::<u32>())?;
            let pair_row = self.alloc_storage(nnz.max(1) * size_of::<u32>())?;
            let special_pairs = self.alloc_storage(num_special.max(1) * size_of::<u32>())?;
            let regular_pairs = self.alloc_storage(num_reg.max(1) * size_of::<u32>())?;
            let near_vals = self.alloc_storage(nnz.max(1) * 16)?;
            let near_vals_f32 = self.alloc_storage(nnz.max(1) * 8)?;
            let inv_blocks = self.alloc_storage(num_blocks.max(1) * bs * bs * 8)?;
            let block_gamma = self.alloc_storage(num_blocks.max(1) * size_of::<f32>())?;
            let vec_x = self.alloc_storage(n * 2 * 16)?;
            let vec_z = self.alloc_storage(n * 2 * 16)?;
            let vec_z_f32_a = self.alloc_storage(n * 2 * 8)?;
            let vec_z_f32_b = self.alloc_storage(n * 2 * 8)?;
            let vec_r = self.alloc_storage(n * 2 * 16)?;
            let vec_y = self.alloc_readback(n * 2 * 16)?;
            let eval_pts = self.alloc_storage(n_eval.max(1) * 32)?;
            let eval_out = self.alloc_readback(n_eval.max(1) * 2 * 16)?;

            self.upload_bytes(&geom_f32, bytemuck::cast_slice(&geom_f32_host))?;
            if !tile_info_host.is_empty() {
                self.upload_bytes(&tile_info_f32, bytemuck::cast_slice(&tile_info_host))?;
            }
            self.upload_bytes(&geom_f64, bytemuck::cast_slice(&geom_f64_host))?;
            self.upload_bytes(&row_ptr, bytemuck::cast_slice(&near.row_ptr))?;
            if !near.col_idx.is_empty() {
                self.upload_bytes(&col_idx, bytemuck::cast_slice(&near.col_idx))?;
            }
            if !near.pair_row.is_empty() {
                self.upload_bytes(&pair_row, bytemuck::cast_slice(&near.pair_row))?;
            }
            if !special_pairs_host.is_empty() {
                self.upload_bytes(&special_pairs, bytemuck::cast_slice(&special_pairs_host))?;
            }
            if !regular_pairs_host.is_empty() {
                self.upload_bytes(&regular_pairs, bytemuck::cast_slice(&regular_pairs_host))?;
            }
            if !eval_host.is_empty() {
                self.upload_bytes(&eval_pts, bytemuck::cast_slice(&eval_host))?;
            }

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(240)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(28)
                .pool_sizes(&pool_sizes);
            let desc_pool = self.device.create_descriptor_pool(&pool_info, None)?;

            let layouts = [
                self.pipe_far_f32[0].set_layout,
                self.pipe_far_f32[0].set_layout,
                self.pipe_far_f64.set_layout,
                self.pipe_far_f64.set_layout,
                self.pipe_spmv.set_layout,
                self.pipe_spmv.set_layout,
                self.pipe_near.set_layout,
                self.pipe_block.set_layout,
                self.pipe_block.set_layout,
                self.pipe_eval.set_layout,
                self.pipe_block_invert.set_layout,
                self.pipe_block.set_layout,
                self.pipe_block.set_layout,
                self.pipe_near_res.set_layout,
                self.pipe_near_res.set_layout,
                self.pipe_near_special.set_layout,
                self.pipe_eval_f32.set_layout,
                self.pipe_block_gs[0].set_layout,
                self.pipe_block_gs[0].set_layout,
                self.pipe_block_gs[0].set_layout,
                self.pipe_block_gs[0].set_layout,
                self.pipe_far_p2m[0].set_layout,
                self.pipe_far_p2m[0].set_layout,
                self.pipe_far_m2l[0].set_layout,
            ];
            let alloc_ds = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&layouts);
            let sets = self.device.allocate_descriptor_sets(&alloc_ds)?;

            let ds_far_f32_z = sets[0];
            let ds_far_f32_x = sets[1];
            let ds_far_f64_z = sets[2];
            let ds_far_f64_x = sets[3];
            let ds_spmv_z = sets[4];
            let ds_spmv_x = sets[5];
            let ds_near = sets[6];
            let ds_block_z = sets[7];
            let ds_block_y = sets[8];
            let ds_eval = sets[9];
            let ds_block_invert = sets[10];
            let ds_block_rz = sets[11];
            let ds_block_ry = sets[12];
            let ds_near_res_z = sets[13];
            let ds_near_res_y = sets[14];
            let ds_near_special = sets[15];
            let ds_eval_f32 = sets[16];
            let ds_gs_z_ab = sets[17];
            let ds_gs_z_ba = sets[18];
            let ds_gs_y_ab = sets[19];
            let ds_gs_y_ba = sets[20];
            let ds_far_p2m_z = sets[21];
            let ds_far_p2m_x = sets[22];
            let ds_far_m2l = sets[23];

            self.write_descriptor_set(
                ds_far_f32_z,
                &[
                    &geom_f32,
                    &bc_f32,
                    &vec_z,
                    &vec_y,
                    &tile_info_f32,
                    &q_dir_f32,
                    &tgt_comp_ptr_buf,
                    &tgt_comp_list_buf,
                    &tgt_dir_ptr_buf,
                    &tgt_dir_list_buf,
                    &wg_order_buf,
                ],
            );
            self.write_descriptor_set(
                ds_far_f32_x,
                &[
                    &geom_f32,
                    &bc_f32,
                    &vec_x,
                    &vec_y,
                    &tile_info_f32,
                    &q_dir_f32,
                    &tgt_comp_ptr_buf,
                    &tgt_comp_list_buf,
                    &tgt_dir_ptr_buf,
                    &tgt_dir_list_buf,
                    &wg_order_buf,
                ],
            );
            self.write_descriptor_set(
                ds_far_m2l,
                &[
                    &geom_f32,
                    &vec_y,
                    &tile_info_f32,
                    &q_dir_f32,
                    &tgt_m2l_bin_ptr_buf,
                    &tgt_m2l_bins_buf,
                    &tgt_m2l_list_buf,
                    &wg_order_buf,
                ],
            );
            self.write_descriptor_set(
                ds_far_p2m_z,
                &[&geom_f32, &vec_z, &tile_info_f32, &p2m_jobs_buf, &q_dir_f32],
            );
            self.write_descriptor_set(
                ds_far_p2m_x,
                &[&geom_f32, &vec_x, &tile_info_f32, &p2m_jobs_buf, &q_dir_f32],
            );
            self.write_descriptor_set(ds_far_f64_z, &[&geom_f64, &bc_f64, &vec_z, &vec_y]);
            self.write_descriptor_set(ds_far_f64_x, &[&geom_f64, &bc_f64, &vec_x, &vec_y]);
            self.write_descriptor_set(ds_spmv_z, &[&row_ptr, &col_idx, &near_vals, &vec_z, &vec_y]);
            self.write_descriptor_set(ds_spmv_x, &[&row_ptr, &col_idx, &near_vals, &vec_x, &vec_y]);
            self.write_descriptor_set(
                ds_near,
                &[
                    &geom_f64,
                    &bc_f64,
                    &pair_row,
                    &col_idx,
                    &near_vals,
                    &near_vals_f32,
                    &regular_pairs,
                ],
            );
            self.write_descriptor_set(
                ds_near_special,
                &[
                    &geom_f64,
                    &bc_f64,
                    &pair_row,
                    &col_idx,
                    &near_vals,
                    &special_pairs,
                    &near_vals_f32,
                ],
            );
            self.write_descriptor_set(ds_block_z, &[&inv_blocks, &vec_x, &vec_z, &vec_z_f32_a]);
            self.write_descriptor_set(ds_block_y, &[&inv_blocks, &vec_x, &vec_y, &vec_z_f32_a]);
            self.write_descriptor_set(ds_block_rz, &[&inv_blocks, &vec_r, &vec_z, &vec_z_f32_a]);
            self.write_descriptor_set(ds_block_ry, &[&inv_blocks, &vec_r, &vec_y, &vec_z_f32_a]);
            self.write_descriptor_set(
                ds_gs_z_ab,
                &[
                    &row_ptr,
                    &col_idx,
                    &near_vals_f32,
                    &inv_blocks,
                    &vec_x,
                    &vec_z_f32_a,
                    &vec_z_f32_b,
                    &vec_z,
                    &block_gamma,
                ],
            );
            self.write_descriptor_set(
                ds_gs_z_ba,
                &[
                    &row_ptr,
                    &col_idx,
                    &near_vals_f32,
                    &inv_blocks,
                    &vec_x,
                    &vec_z_f32_b,
                    &vec_z_f32_a,
                    &vec_z,
                    &block_gamma,
                ],
            );
            self.write_descriptor_set(
                ds_gs_y_ab,
                &[
                    &row_ptr,
                    &col_idx,
                    &near_vals_f32,
                    &inv_blocks,
                    &vec_x,
                    &vec_z_f32_a,
                    &vec_z_f32_b,
                    &vec_y,
                    &block_gamma,
                ],
            );
            self.write_descriptor_set(
                ds_gs_y_ba,
                &[
                    &row_ptr,
                    &col_idx,
                    &near_vals_f32,
                    &inv_blocks,
                    &vec_x,
                    &vec_z_f32_b,
                    &vec_z_f32_a,
                    &vec_y,
                    &block_gamma,
                ],
            );
            self.write_descriptor_set(
                ds_near_res_z,
                &[&row_ptr, &col_idx, &near_vals, &vec_x, &vec_z, &vec_r],
            );
            self.write_descriptor_set(
                ds_near_res_y,
                &[&row_ptr, &col_idx, &near_vals, &vec_x, &vec_y, &vec_r],
            );
            self.write_descriptor_set(ds_eval, &[&geom_f64, &eval_pts, &vec_x, &vec_z, &eval_out]);
            self.write_descriptor_set(
                ds_eval_f32,
                &[&geom_f32, &eval_pts, &vec_x, &vec_z, &eval_out],
            );
            self.write_descriptor_set(
                ds_block_invert,
                &[&row_ptr, &col_idx, &near_vals, &inv_blocks, &block_gamma],
            );

            self.mesh_res = Some(MeshGpuResources {
                n,
                nnz,
                num_special,
                num_reg,
                num_reg4,
                num_reg47,
                n_eval,
                block_size: bs,
                pattern: if bs > 32 { Some(near.clone()) } else { None },
                geom_f32,
                tile_info_f32,
                clusters_host: std::sync::Arc::new(tile_info_host),
                p2m_jobs_buf,
                q_dir_f32,
                tgt_comp_ptr_buf,
                tgt_comp_list_buf,
                tgt_dir_ptr_buf,
                tgt_dir_list_buf,
                tgt_m2l_bin_ptr_buf,
                tgt_m2l_bins_buf,
                tgt_m2l_list_buf,
                wg_order_buf,
                p2m_num_jobs: 0,
                m2l_has_bins: false,
                p2m_jobs_cap,
                comp_list_cap,
                dir_list_cap,
                m2l_bins_cap,
                m2l_list_cap,
                q_rhs_stride,
                bc_rigid_uploaded: false,
                geom_f64,
                bc_f32,
                bc_f64,
                row_ptr,
                col_idx,
                pair_row,
                special_pairs,
                regular_pairs,
                near_vals,
                near_vals_f32,
                inv_blocks,
                block_gamma,
                vec_x,
                vec_z,
                vec_z_f32_a,
                vec_z_f32_b,
                vec_r,
                vec_y,
                eval_pts,
                eval_out,
                desc_pool,
                ds_far_f32_z,
                ds_far_f32_x,
                ds_far_p2m_z,
                ds_far_p2m_x,
                ds_far_m2l,
                ds_far_f64_z,
                ds_far_f64_x,
                ds_spmv_z,
                ds_spmv_x,
                ds_near,
                ds_near_special,
                ds_block_z,
                ds_block_y,
                ds_block_rz,
                ds_block_ry,
                ds_near_res_z,
                ds_near_res_y,
                ds_gs_z_ab,
                ds_gs_z_ba,
                ds_gs_y_ab,
                ds_gs_y_ba,
                ds_block_invert,
                ds_eval,
                ds_eval_f32,
            });
            Ok(())
        }
    }

    fn assemble_frequency(&mut self, bcs: &[BoundaryCondition], k: f64) -> Result<(), GpuError> {
        let prefetched = self.prefetched_plan.take();
        let mut res = self
            .mesh_res
            .take()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        self.k = k;
        self.all_rigid = bcs
            .iter()
            .all(|bc| matches!(bc, BoundaryCondition::Velocity(_)));

        let far_plan = if self.all_rigid && !self.use_mlfmm_next {
            match prefetched {
                Some((pk, handle)) if (pk - k).abs() <= 1e-12 => match handle.join() {
                    Ok(plan) => Some(plan),
                    Err(_) => Some(build_far_plan_host(
                        res.n,
                        res.block_size,
                        &res.clusters_host,
                        k,
                    )),
                },
                Some((_, handle)) => {
                    let _ = handle.join();
                    Some(build_far_plan_host(
                        res.n,
                        res.block_size,
                        &res.clusters_host,
                        k,
                    ))
                }
                None => Some(build_far_plan_host(
                    res.n,
                    res.block_size,
                    &res.clusters_host,
                    k,
                )),
            }
        } else {
            if let Some((_, handle)) = prefetched {
                let _ = handle.join();
            }
            None
        };
        if let Some(plan) = &far_plan {
            let max_wg = self.max_workgroup_count_x as usize;
            let peak_wg = plan
                .p2m_jobs
                .len()
                .max(plan.tgt_m2l_bins.len())
                .max(res.n.div_ceil(8));
            if peak_wg > max_wg {
                self.mesh_res = Some(res);
                return Err(GpuError::UnsupportedFeature(format!(
                    "Dispatch workgroup count {peak_wg} exceeds device maxComputeWorkGroupCount[0] ({max_wg})"
                )));
            }
        }

        if let Some(plan) = &far_plan {
            let need_jobs = plan.p2m_jobs.len().max(1);
            let need_comp = plan.tgt_comp_list.len().max(1);
            let need_dir = plan.tgt_dir_list.len().max(1);
            let need_m2l_bins = plan.tgt_m2l_bins.len().max(1);
            let need_m2l_list = plan.tgt_m2l_list.len().max(1);
            let mut rebind = false;
            unsafe {
                if need_jobs > res.p2m_jobs_cap {
                    let new_cap = (need_jobs * 5 / 4).max(1024);
                    self.track_free(res.p2m_jobs_buf.size + res.q_dir_f32.size);
                    res.p2m_jobs_buf.destroy(&self.device);
                    res.q_dir_f32.destroy(&self.device);
                    res.p2m_jobs_buf = self.alloc_storage(new_cap * size_of::<P2mJobF32>())?;
                    res.q_rhs_stride = (new_cap * 14) as u32;
                    res.q_dir_f32 = self.alloc_storage(2 * (res.q_rhs_stride as usize) * 32)?;
                    res.p2m_jobs_cap = new_cap;
                    rebind = true;
                }
                if need_comp > res.comp_list_cap {
                    let new_cap = (need_comp * 5 / 4).max(1024);
                    self.track_free(res.tgt_comp_list_buf.size);
                    res.tgt_comp_list_buf.destroy(&self.device);
                    res.tgt_comp_list_buf = self.alloc_storage(new_cap * size_of::<[u32; 2]>())?;
                    res.comp_list_cap = new_cap;
                    rebind = true;
                }
                if need_dir > res.dir_list_cap {
                    let new_cap = (need_dir * 5 / 4).max(1024);
                    self.track_free(res.tgt_dir_list_buf.size);
                    res.tgt_dir_list_buf.destroy(&self.device);
                    res.tgt_dir_list_buf = self.alloc_storage(new_cap * size_of::<[u32; 4]>())?;
                    res.dir_list_cap = new_cap;
                    rebind = true;
                }
                if need_m2l_bins > res.m2l_bins_cap {
                    let new_cap = (need_m2l_bins * 5 / 4).max(1024);
                    self.track_free(res.tgt_m2l_bins_buf.size);
                    res.tgt_m2l_bins_buf.destroy(&self.device);
                    res.tgt_m2l_bins_buf =
                        self.alloc_storage(new_cap * size_of::<TgtM2lBinF32>())?;
                    res.m2l_bins_cap = new_cap;
                    rebind = true;
                }
                if need_m2l_list > res.m2l_list_cap {
                    let new_cap = (need_m2l_list * 5 / 4).max(1024);
                    self.track_free(res.tgt_m2l_list_buf.size);
                    res.tgt_m2l_list_buf.destroy(&self.device);
                    res.tgt_m2l_list_buf = self.alloc_storage(new_cap * size_of::<[u32; 2]>())?;
                    res.m2l_list_cap = new_cap;
                    rebind = true;
                }
                if rebind {
                    self.write_descriptor_set(
                        res.ds_far_f32_z,
                        &[
                            &res.geom_f32,
                            &res.bc_f32,
                            &res.vec_z,
                            &res.vec_y,
                            &res.tile_info_f32,
                            &res.q_dir_f32,
                            &res.tgt_comp_ptr_buf,
                            &res.tgt_comp_list_buf,
                            &res.tgt_dir_ptr_buf,
                            &res.tgt_dir_list_buf,
                            &res.wg_order_buf,
                        ],
                    );
                    self.write_descriptor_set(
                        res.ds_far_f32_x,
                        &[
                            &res.geom_f32,
                            &res.bc_f32,
                            &res.vec_x,
                            &res.vec_y,
                            &res.tile_info_f32,
                            &res.q_dir_f32,
                            &res.tgt_comp_ptr_buf,
                            &res.tgt_comp_list_buf,
                            &res.tgt_dir_ptr_buf,
                            &res.tgt_dir_list_buf,
                            &res.wg_order_buf,
                        ],
                    );
                    self.write_descriptor_set(
                        res.ds_far_m2l,
                        &[
                            &res.geom_f32,
                            &res.vec_y,
                            &res.tile_info_f32,
                            &res.q_dir_f32,
                            &res.tgt_m2l_bin_ptr_buf,
                            &res.tgt_m2l_bins_buf,
                            &res.tgt_m2l_list_buf,
                            &res.wg_order_buf,
                        ],
                    );
                    self.write_descriptor_set(
                        res.ds_far_p2m_z,
                        &[
                            &res.geom_f32,
                            &res.vec_z,
                            &res.tile_info_f32,
                            &res.p2m_jobs_buf,
                            &res.q_dir_f32,
                        ],
                    );
                    self.write_descriptor_set(
                        res.ds_far_p2m_x,
                        &[
                            &res.geom_f32,
                            &res.vec_x,
                            &res.tile_info_f32,
                            &res.p2m_jobs_buf,
                            &res.q_dir_f32,
                        ],
                    );
                }
                res.p2m_num_jobs = plan.p2m_jobs.len() as u32;
                res.m2l_has_bins = !plan.tgt_m2l_bins.is_empty();
            }
        } else {
            res.p2m_num_jobs = 0;
            res.m2l_has_bins = false;
        }

        let skip_bc_upload = self.all_rigid && res.bc_rigid_uploaded;
        res.bc_rigid_uploaded = self.all_rigid;

        self.mesh_res = Some(res);
        let res = self.mesh_res.as_ref().unwrap();

        unsafe {
            // Collect all per-frequency uploads and either memcpy directly (UMA) or batch them
            // into ONE staging copy + TRANSFER->COMPUTE barrier inside the near-field submit!
            let mut bc_f32_host: Vec<ElemBcF32> = Vec::new();
            let mut bc_f64_host: Vec<ElemBcF64> = Vec::new();
            if !skip_bc_upload {
                bc_f32_host.reserve(res.n);
                bc_f64_host.reserve(res.n);
                for &bc in bcs {
                    let (adm_re, adm_im, kind) = match bc {
                        BoundaryCondition::Velocity(_) => (0.0, 0.0, 0.0),
                        BoundaryCondition::Admittance {
                            normalized_admittance,
                            ..
                        } => {
                            let adm = normalized_admittance * Complex64::new(0.0, k);
                            (adm.re, adm.im, -1.0)
                        }
                        BoundaryCondition::Pressure(_) => (0.0, 0.0, 1.0),
                    };
                    bc_f32_host.push(ElemBcF32 {
                        adm_kind: [adm_re as f32, adm_im as f32, kind as f32, 0.0],
                    });
                    bc_f64_host.push(ElemBcF64 {
                        adm_kind: [adm_re, adm_im, kind, 0.0],
                    });
                }
            }

            let mut pending: Vec<(&GpuBuffer, &[u8])> = Vec::with_capacity(11);
            if let Some(plan) = &far_plan {
                if !plan.p2m_jobs.is_empty() {
                    pending.push((&res.p2m_jobs_buf, bytemuck::cast_slice(&plan.p2m_jobs)));
                }
                pending.push((&res.tgt_comp_ptr_buf, bytemuck::cast_slice(&plan.tgt_comp_ptr)));
                if !plan.tgt_comp_list.is_empty() {
                    pending.push((&res.tgt_comp_list_buf, bytemuck::cast_slice(&plan.tgt_comp_list)));
                }
                pending.push((&res.tgt_dir_ptr_buf, bytemuck::cast_slice(&plan.tgt_dir_ptr)));
                if !plan.tgt_dir_list.is_empty() {
                    pending.push((&res.tgt_dir_list_buf, bytemuck::cast_slice(&plan.tgt_dir_list)));
                }
                pending.push((&res.tgt_m2l_bin_ptr_buf, bytemuck::cast_slice(&plan.tgt_m2l_bin_ptr)));
                if !plan.tgt_m2l_bins.is_empty() {
                    pending.push((&res.tgt_m2l_bins_buf, bytemuck::cast_slice(&plan.tgt_m2l_bins)));
                }
                if !plan.tgt_m2l_list.is_empty() {
                    pending.push((&res.tgt_m2l_list_buf, bytemuck::cast_slice(&plan.tgt_m2l_list)));
                }
                if !plan.wg_order.is_empty() {
                    pending.push((&res.wg_order_buf, bytemuck::cast_slice(&plan.wg_order)));
                }
            }
            if !skip_bc_upload {
                pending.push((&res.bc_f32, bytemuck::cast_slice(&bc_f32_host)));
                pending.push((&res.bc_f64, bytemuck::cast_slice(&bc_f64_host)));
            }

            let mut staged_copies: Vec<(vk::Buffer, vk::DeviceSize, vk::DeviceSize)> = Vec::new();
            let mut staged_total = 0usize;
            for &(dst, data) in &pending {
                if data.is_empty() {
                    continue;
                }
                if dst.is_mapped() {
                    ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped, data.len());
                } else {
                    staged_total = (staged_total + 15) & !15;
                    staged_copies.push((dst.buffer, staged_total as vk::DeviceSize, data.len() as vk::DeviceSize));
                    staged_total += data.len();
                }
            }

            let reg_push = NearRegularPush {
                num_reg: res.num_reg as u32,
                n4: res.num_reg4 as u32,
                n47: res.num_reg47 as u32,
                pad: 0,
                k,
                beta_im: 1.0 / k,
            };
            let special_push = NearPush {
                nnz: res.num_special as u32,
                pad: 0,
                k,
                beta_im: 1.0 / k,
            };
            let reg_groups = (res.num_reg as u32).div_ceil(64);
            let special_groups = (res.num_special as u32).div_ceil(64);
            let near_pipe = if self.near_precision == PrecisionMode::Mixed {
                &self.pipe_near_f32
            } else {
                &self.pipe_near
            };
            let qp = self.query_pool;
            let gpu_invert = res.block_size <= 32;
            let inv_push = BlockInvertPush {
                n: res.n as u32,
                block_size: res.block_size as u32,
            };
            let block_groups = (res.n as u32).div_ceil(res.block_size as u32);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

            let record_near_assemble = |dev: &ash::Device, cmd: vk::CommandBuffer, stg_buf: Option<vk::Buffer>| {
                if let Some(sb) = stg_buf {
                    for &(dst_buf, src_off, sz) in &staged_copies {
                        let region = vk::BufferCopy::default().src_offset(src_off).size(sz);
                        dev.cmd_copy_buffer(cmd, sb, dst_buf, &[region]);
                    }
                    let xfer_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[xfer_barrier],
                        &[],
                        &[],
                    );
                }
                if qp != vk::QueryPool::null() {
                    dev.cmd_reset_query_pool(cmd, qp, 0, if gpu_invert { 3 } else { 2 });
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }
                if reg_groups > 0 {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, near_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        near_pipe.layout,
                        0,
                        &[res.ds_near],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        near_pipe.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&reg_push),
                    );
                    dev.cmd_dispatch(cmd, reg_groups, 1, 1);
                }
                if special_groups > 0 {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_near_special.pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_near_special.layout,
                        0,
                        &[res.ds_near_special],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pipe_near_special.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&special_push),
                    );
                    dev.cmd_dispatch(cmd, special_groups, 1, 1);
                }
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                }
                if gpu_invert {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_block_invert.pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_block_invert.layout,
                        0,
                        &[res.ds_block_invert],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pipe_block_invert.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&inv_push),
                    );
                    dev.cmd_dispatch(cmd, block_groups, 1, 1);
                    if qp != vk::QueryPool::null() {
                        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2);
                    }
                }
            };

            if staged_copies.is_empty() {
                self.submit_one_shot(|dev, cmd| record_near_assemble(dev, cmd, None))?;
            } else {
                self.with_staging(staged_total, |staging| {
                    let mut off = 0usize;
                    for &(dst, data) in &pending {
                        if data.is_empty() || dst.is_mapped() {
                            continue;
                        }
                        off = (off + 15) & !15;
                        ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped.add(off), data.len());
                        off += data.len();
                    }
                    self.submit_one_shot(|dev, cmd| {
                        record_near_assemble(dev, cmd, Some(staging.buffer));
                    })
                })?;
            }
            let ts = self.read_timestamps(if gpu_invert { 3 } else { 2 });
            self.timings.near_assemble_gpu_ms += self.ts_ms(ts[0], ts[1]);

            if gpu_invert {
                self.timings.block_invert_cpu_ms += self.ts_ms(ts[1], ts[2]);
            } else {
                let t_dl = Instant::now();
                let mut near_vals = vec![Complex64::new(0.0, 0.0); res.nnz];
                let out_bytes = std::slice::from_raw_parts_mut(
                    near_vals.as_mut_ptr() as *mut u8,
                    res.nnz * size_of::<Complex64>(),
                );
                self.download_bytes(&res.near_vals, out_bytes)?;
                self.timings.near_download_ms += t_dl.elapsed().as_secs_f64() * 1e3;

                let t_inv = Instant::now();
                let inv_blocks = invert_block_jacobi(res.pattern.as_ref().unwrap(), &near_vals);
                let bs = res.block_size;
                let num_blocks = res.n.div_ceil(bs);
                let mut inv_col_f32 = vec![[0.0f32; 2]; num_blocks * bs * bs];
                for bid in 0..num_blocks {
                    let b = bid * bs * bs;
                    for row in 0..bs {
                        for col in 0..bs {
                            let c = inv_blocks[b + row * bs + col];
                            inv_col_f32[b + col * bs + row] = [c.re as f32, c.im as f32];
                        }
                    }
                }
                self.upload_bytes(&res.inv_blocks, bytemuck::cast_slice(&inv_col_f32))?;
                self.timings.block_invert_cpu_ms += t_inv.elapsed().as_secs_f64() * 1e3;
            }
        }

        Ok(())
    }

    fn prepare_mlfmm_frequency(
        &mut self,
        octree: &Octree,
        plan: &MlfmmPlan,
    ) -> Result<(), GpuError> {
        unsafe {
            if let Some(mut old_fmm) = self.mlfmm_res.take() {
                self.device.device_wait_idle()?;
                self.track_free(old_fmm.total_bytes());
                old_fmm.destroy(&self.device);
            }

            let res = self
                .mesh_res
                .as_ref()
                .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;

            let num_levels = plan.levels.len();
            let leaf_oct = &octree.levels[plan.leaf_level];
            let mut elem_leaf_host = vec![0u32; res.n];
            for (nid, node) in leaf_oct.nodes.iter().enumerate() {
                for slot in elem_leaf_host
                    .iter_mut()
                    .take(node.elem_end as usize)
                    .skip(node.elem_start as usize)
                {
                    *slot = nid as u32;
                }
            }
            let elem_leaf = self.alloc_storage(res.n * size_of::<u32>())?;
            self.upload_bytes(&elem_leaf, bytemuck::cast_slice(&elem_leaf_host))?;

            let mut max_mid_elems = 1usize;
            for idx in 0..(num_levels - 1) {
                let c_nodes = octree.levels[idx + 3].nodes.len();
                let n_theta_c = plan.levels[idx + 1].grid.n_theta;
                let n_phi_f = plan.levels[idx].grid.n_phi;
                max_mid_elems = max_mid_elems.max(2 * c_nodes * n_theta_c * n_phi_f);
            }
            let interp_tmp = self.alloc_storage(max_mid_elems * 16)?;

            let max_sets = (3 + 5 * num_levels) as u32;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count((20 + 30 * num_levels) as u32)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(max_sets)
                .pool_sizes(&pool_sizes);
            let desc_pool = self.device.create_descriptor_pool(&pool_info, None)?;

            let mut base_layouts = vec![
                self.pipe_p2m.set_layout,
                self.pipe_p2m.set_layout,
                self.pipe_l2p.set_layout,
            ];
            for idx in 0..num_levels {
                base_layouts.push(self.pipe_m2l.set_layout);
                if idx + 1 < num_levels {
                    base_layouts.push(self.pipe_m2m_phi.set_layout);
                    base_layouts.push(self.pipe_m2m_theta.set_layout);
                    base_layouts.push(self.pipe_l2l_theta.set_layout);
                    base_layouts.push(self.pipe_l2l_phi.set_layout);
                }
            }
            let alloc_ds = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&base_layouts);
            let sets = self.device.allocate_descriptor_sets(&alloc_ds)?;

            let ds_p2m_z = sets[0];
            let ds_p2m_x = sets[1];
            let ds_l2p = sets[2];
            let mut cursor = 3usize;

            let mut levels_gpu = Vec::with_capacity(num_levels);
            for (idx, lp) in plan.levels.iter().enumerate() {
                let oct_lvl = &octree.levels[idx + 2];
                let num_nodes = oct_lvl.nodes.len();
                let k_dirs = lp.grid.num_dirs();

                let centers_host: Vec<[f64; 4]> = oct_lvl
                    .nodes
                    .iter()
                    .map(|nd| [nd.center.x, nd.center.y, nd.center.z, nd.half_size])
                    .collect();
                let info_host: Vec<NodeInfoGpu> = oct_lvl
                    .nodes
                    .iter()
                    .map(|nd| NodeInfoGpu {
                        ranges: [nd.elem_start, nd.elem_end, nd.child_start, nd.child_count],
                        parent_pad: [nd.parent, 0, 0, 0],
                    })
                    .collect();
                let dirs_host: Vec<[f64; 4]> =
                    lp.grid.dirs.iter().map(|d| [d.x, d.y, d.z, 0.0]).collect();

                let node_centers = self.alloc_storage(num_nodes * 32)?;
                let node_info = self.alloc_storage(num_nodes * size_of::<NodeInfoGpu>())?;
                let dirs = self.alloc_storage(k_dirs * 32)?;
                let m2l_row_ptr = self.alloc_storage((num_nodes + 1) * size_of::<u32>())?;
                let m2l_src =
                    self.alloc_storage(oct_lvl.m2l_src_node.len().max(1) * size_of::<u32>())?;
                let m2l_shift =
                    self.alloc_storage(oct_lvl.m2l_shift_idx.len().max(1) * size_of::<u32>())?;
                let translators = self.alloc_storage(lp.translators.len().max(1) * 16)?;
                let mult_buf = self.alloc_storage(2 * num_nodes * k_dirs * 16)?;
                let loc_buf = self.alloc_storage(2 * num_nodes * k_dirs * 16)?;

                self.upload_bytes(&node_centers, bytemuck::cast_slice(&centers_host))?;
                self.upload_bytes(&node_info, bytemuck::cast_slice(&info_host))?;
                self.upload_bytes(&dirs, bytemuck::cast_slice(&dirs_host))?;
                self.upload_bytes(&m2l_row_ptr, bytemuck::cast_slice(&oct_lvl.m2l_row_ptr))?;
                if !oct_lvl.m2l_src_node.is_empty() {
                    self.upload_bytes(&m2l_src, bytemuck::cast_slice(&oct_lvl.m2l_src_node))?;
                    self.upload_bytes(&m2l_shift, bytemuck::cast_slice(&oct_lvl.m2l_shift_idx))?;
                }
                if !lp.translators.is_empty() {
                    let tr_bytes = std::slice::from_raw_parts(
                        lp.translators.as_ptr() as *const u8,
                        lp.translators.len() * size_of::<Complex64>(),
                    );
                    self.upload_bytes(&translators, tr_bytes)?;
                }

                let ds_m2l = sets[cursor];
                cursor += 1;
                self.write_descriptor_set(
                    ds_m2l,
                    &[
                        &mult_buf,
                        &m2l_row_ptr,
                        &m2l_src,
                        &m2l_shift,
                        &translators,
                        &loc_buf,
                    ],
                );

                let interp = if let Some(sp_interp) = &lp.interp_from_child {
                    let phi_interp_ptr =
                        self.alloc_storage(sp_interp.phi_interp.row_ptr.len() * size_of::<u32>())?;
                    self.upload_bytes(
                        &phi_interp_ptr,
                        bytemuck::cast_slice(&sp_interp.phi_interp.row_ptr),
                    )?;
                    let phi_interp_taps = self.upload_taps(&sp_interp.phi_interp.taps)?;

                    let theta_interp_ptr = self
                        .alloc_storage(sp_interp.theta_interp.row_ptr.len() * size_of::<u32>())?;
                    self.upload_bytes(
                        &theta_interp_ptr,
                        bytemuck::cast_slice(&sp_interp.theta_interp.row_ptr),
                    )?;
                    let theta_interp_taps = self.upload_taps(&sp_interp.theta_interp.taps)?;

                    let theta_anterp_ptr = self
                        .alloc_storage(sp_interp.theta_anterp.row_ptr.len() * size_of::<u32>())?;
                    self.upload_bytes(
                        &theta_anterp_ptr,
                        bytemuck::cast_slice(&sp_interp.theta_anterp.row_ptr),
                    )?;
                    let theta_anterp_taps = self.upload_taps(&sp_interp.theta_anterp.taps)?;

                    let phi_anterp_ptr =
                        self.alloc_storage(sp_interp.phi_anterp.row_ptr.len() * size_of::<u32>())?;
                    self.upload_bytes(
                        &phi_anterp_ptr,
                        bytemuck::cast_slice(&sp_interp.phi_anterp.row_ptr),
                    )?;
                    let phi_anterp_taps = self.upload_taps(&sp_interp.phi_anterp.taps)?;

                    let ds_m2m_phi = sets[cursor];
                    let ds_m2m_theta = sets[cursor + 1];
                    let ds_l2l_theta = sets[cursor + 2];
                    let ds_l2l_phi = sets[cursor + 3];
                    cursor += 4;

                    Some(MlfmmInterpGpu {
                        phi_interp_ptr,
                        phi_interp_taps,
                        theta_interp_ptr,
                        theta_interp_taps,
                        theta_anterp_ptr,
                        theta_anterp_taps,
                        phi_anterp_ptr,
                        phi_anterp_taps,
                        ds_m2m_phi,
                        ds_m2m_theta,
                        ds_l2l_theta,
                        ds_l2l_phi,
                    })
                } else {
                    None
                };

                levels_gpu.push(MlfmmLevelGpu {
                    num_nodes,
                    n_theta: lp.grid.n_theta,
                    n_phi: lp.grid.n_phi,
                    k_dirs,
                    node_centers,
                    node_info,
                    dirs,
                    m2l_row_ptr,
                    m2l_src,
                    m2l_shift,
                    translators,
                    mult_buf,
                    loc_buf,
                    ds_m2l,
                    interp,
                });
            }

            for idx in 0..(num_levels - 1) {
                let parent = &levels_gpu[idx];
                let child = &levels_gpu[idx + 1];
                let interp = parent.interp.as_ref().unwrap();
                self.write_descriptor_set(
                    interp.ds_m2m_phi,
                    &[
                        &child.mult_buf,
                        &interp.phi_interp_ptr,
                        &interp.phi_interp_taps,
                        &interp_tmp,
                    ],
                );
                self.write_descriptor_set(
                    interp.ds_m2m_theta,
                    &[
                        &interp_tmp,
                        &interp.theta_interp_ptr,
                        &interp.theta_interp_taps,
                        &parent.node_centers,
                        &parent.node_info,
                        &child.node_centers,
                        &parent.dirs,
                        &parent.mult_buf,
                    ],
                );
                self.write_descriptor_set(
                    interp.ds_l2l_theta,
                    &[
                        &parent.loc_buf,
                        &interp.theta_anterp_ptr,
                        &interp.theta_anterp_taps,
                        &parent.node_centers,
                        &child.node_centers,
                        &child.node_info,
                        &parent.dirs,
                        &interp_tmp,
                    ],
                );
                self.write_descriptor_set(
                    interp.ds_l2l_phi,
                    &[
                        &interp_tmp,
                        &interp.phi_anterp_ptr,
                        &interp.phi_anterp_taps,
                        &child.loc_buf,
                    ],
                );
            }

            let leaf = &levels_gpu[num_levels - 1];
            self.write_descriptor_set(
                ds_p2m_z,
                &[
                    &res.geom_f64,
                    &res.bc_f64,
                    &res.vec_z,
                    &leaf.node_centers,
                    &leaf.node_info,
                    &leaf.dirs,
                    &leaf.mult_buf,
                ],
            );
            self.write_descriptor_set(
                ds_p2m_x,
                &[
                    &res.geom_f64,
                    &res.bc_f64,
                    &res.vec_x,
                    &leaf.node_centers,
                    &leaf.node_info,
                    &leaf.dirs,
                    &leaf.mult_buf,
                ],
            );
            self.write_descriptor_set(
                ds_l2p,
                &[
                    &res.geom_f64,
                    &elem_leaf,
                    &leaf.node_centers,
                    &leaf.dirs,
                    &leaf.loc_buf,
                    &res.vec_y,
                ],
            );

            self.mlfmm_res = Some(MlfmmGpuResources {
                k: plan.k,
                elem_leaf,
                interp_tmp,
                levels: levels_gpu,
                desc_pool,
                ds_p2m_z,
                ds_p2m_x,
                ds_l2p,
            });
            Ok(())
        }
    }

    fn clear_mlfmm_frequency(&mut self) {
        unsafe {
            if let Some(mut old_fmm) = self.mlfmm_res.take() {
                let _ = self.device.device_wait_idle();
            if let Some((_, handle)) = self.prefetched_plan.take() {
                let _ = handle.join();
            }
                self.track_free(old_fmm.total_bytes());
                old_fmm.destroy(&self.device);
            }
        }
    }

    fn apply_preconditioned_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        self.last_precision = precision;
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let n = res.n;
        let len = n * num_rhs;
        let k = self.k;
        let beta_im = 1.0 / k;

        let t_wall = Instant::now();
        unsafe {
            let x_bytes =
                std::slice::from_raw_parts(x.as_ptr() as *const u8, len * size_of::<Complex64>());
            self.upload_bytes(&res.vec_x, x_bytes)?;

            let elem_groups = (n as u32).div_ceil(64);
            let spmv_groups = (n as u32).div_ceil(8);
            let spmv_push = SpmvPush {
                n: n as u32,
                num_rhs: num_rhs as u32,
            };

            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

            let qp = self.query_pool;
            self.submit_one_shot(|dev, cmd| {
                if qp != vk::QueryPool::null() {
                    dev.cmd_reset_query_pool(cmd, qp, 0, 4);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }
                self.record_preconditioner(dev, cmd, res, num_rhs as u32, true);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                }

                if let Some(mlfmm) = &self.mlfmm_res {
                    self.record_mlfmm_far(dev, cmd, res, mlfmm, num_rhs as u32, true);
                } else {
                    match precision {
                        PrecisionMode::Mixed => {
                            self.record_far_f32(dev, cmd, res, num_rhs as u32, true, k, beta_im);
                        }
                        PrecisionMode::Fp64 => {
                            let push = FarF64Push {
                                n: n as u32,
                                num_rhs: num_rhs as u32,
                                block_size: res.block_size as u32,
                                pad: 0,
                                k,
                                beta_im,
                            };
                            dev.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.layout,
                                0,
                                &[res.ds_far_f64_z],
                                &[],
                            );
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_far_f64.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&push),
                            );
                            dev.cmd_dispatch(cmd, elem_groups, 1, 1);
                        }
                    }
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 2);
                }

                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_spmv.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_spmv.layout,
                    0,
                    &[res.ds_spmv_z],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_spmv.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&spmv_push),
                );
                dev.cmd_dispatch(cmd, spmv_groups, 1, 1);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 3);
                }
            })?;

            let y_bytes = std::slice::from_raw_parts_mut(
                y.as_mut_ptr() as *mut u8,
                len * size_of::<Complex64>(),
            );
            self.download_bytes(&res.vec_y, y_bytes)?;

            let ts = self.read_timestamps(4);
            let blk_ms = self.ts_ms(ts[0], ts[1]);
            let far_ms = self.ts_ms(ts[1], ts[2]);
            let spmv_ms = self.ts_ms(ts[2], ts[3]);
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
            self.timings.block_jacobi_gpu_ms += blk_ms;
            self.timings.far_matvec_gpu_ms += far_ms;
            self.timings.spmv_gpu_ms += spmv_ms;
            self.timings.matvec_xfer_sync_ms += (wall_ms - blk_ms - far_ms - spmv_ms).max(0.0);
            self.timings.matvec_calls += 1;
        }

        Ok(())
    }

    fn apply_raw_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        self.last_precision = precision;
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let n = res.n;
        let len = n * num_rhs;
        let k = self.k;
        let beta_im = 1.0 / k;

        let t_wall = Instant::now();
        unsafe {
            let x_bytes =
                std::slice::from_raw_parts(x.as_ptr() as *const u8, len * size_of::<Complex64>());
            self.upload_bytes(&res.vec_x, x_bytes)?;

            let elem_groups = (n as u32).div_ceil(64);
            let spmv_groups = (n as u32).div_ceil(8);
            let spmv_push = SpmvPush {
                n: n as u32,
                num_rhs: num_rhs as u32,
            };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

            let qp = self.query_pool;
            self.submit_one_shot(|dev, cmd| {
                if qp != vk::QueryPool::null() {
                    dev.cmd_reset_query_pool(cmd, qp, 0, 3);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }
                if let Some(mlfmm) = &self.mlfmm_res {
                    self.record_mlfmm_far(dev, cmd, res, mlfmm, num_rhs as u32, false);
                } else {
                    match precision {
                        PrecisionMode::Mixed => {
                            self.record_far_f32(dev, cmd, res, num_rhs as u32, false, k, beta_im);
                        }
                        PrecisionMode::Fp64 => {
                            let push = FarF64Push {
                                n: n as u32,
                                num_rhs: num_rhs as u32,
                                block_size: res.block_size as u32,
                                pad: 0,
                                k,
                                beta_im,
                            };
                            dev.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.layout,
                                0,
                                &[res.ds_far_f64_x],
                                &[],
                            );
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_far_f64.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&push),
                            );
                            dev.cmd_dispatch(cmd, elem_groups, 1, 1);
                        }
                    }
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                }

                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_spmv.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_spmv.layout,
                    0,
                    &[res.ds_spmv_x],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_spmv.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&spmv_push),
                );
                dev.cmd_dispatch(cmd, spmv_groups, 1, 1);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2);
                }
            })?;

            let y_bytes = std::slice::from_raw_parts_mut(
                y.as_mut_ptr() as *mut u8,
                len * size_of::<Complex64>(),
            );
            self.download_bytes(&res.vec_y, y_bytes)?;

            let ts = self.read_timestamps(3);
            let far_ms = self.ts_ms(ts[0], ts[1]);
            let spmv_ms = self.ts_ms(ts[1], ts[2]);
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
            self.timings.far_matvec_gpu_ms += far_ms;
            self.timings.spmv_gpu_ms += spmv_ms;
            self.timings.matvec_xfer_sync_ms += (wall_ms - far_ms - spmv_ms).max(0.0);
            self.timings.matvec_calls += 1;
        }

        Ok(())
    }

    fn apply_preconditioner(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        y: &mut [Complex64],
    ) -> Result<(), GpuError> {
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let n = res.n;
        let len = n * num_rhs;

        unsafe {
            let x_bytes =
                std::slice::from_raw_parts(x.as_ptr() as *const u8, len * size_of::<Complex64>());
            self.upload_bytes(&res.vec_x, x_bytes)?;

            self.submit_one_shot(|dev, cmd| {
                self.record_preconditioner(dev, cmd, res, num_rhs as u32, false);
            })?;

            let y_bytes = std::slice::from_raw_parts_mut(
                y.as_mut_ptr() as *mut u8,
                len * size_of::<Complex64>(),
            );
            self.download_bytes(&res.vec_y, y_bytes)?;
        }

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
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let n_eval = res.n_eval;
        if n_eval == 0 {
            return Ok(Vec::new());
        }
        let n_elem = res.n;

        let mut out = vec![Complex64::new(0.0, 0.0); n_eval * num_rhs];
        unsafe {
            let phi_bytes = std::slice::from_raw_parts(
                surf_phi.as_ptr() as *const u8,
                n_elem * num_rhs * size_of::<Complex64>(),
            );
            let vel_bytes = std::slice::from_raw_parts(
                surf_vel.as_ptr() as *const u8,
                n_elem * num_rhs * size_of::<Complex64>(),
            );
            self.upload_bytes(&res.vec_x, phi_bytes)?;
            self.upload_bytes(&res.vec_z, vel_bytes)?;

            let push = EvalPush {
                n_elem: n_elem as u32,
                n_eval: n_eval as u32,
                num_rhs: num_rhs as u32,
                pad: 0,
                k,
                rpfact,
            };

            let use_f32_eval = self.last_precision == PrecisionMode::Mixed;
            let qp = self.query_pool;
            self.submit_one_shot(|dev, cmd| {
                if qp != vk::QueryPool::null() {
                    dev.cmd_reset_query_pool(cmd, qp, 0, 2);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }
                if use_f32_eval {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_eval_f32.pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_eval_f32.layout,
                        0,
                        &[res.ds_eval_f32],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pipe_eval_f32.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    dev.cmd_dispatch(cmd, (n_eval as u32).div_ceil(16), 1, 1);
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_eval.pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_eval.layout,
                        0,
                        &[res.ds_eval],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pipe_eval.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    dev.cmd_dispatch(cmd, n_eval as u32, 1, 1);
                }
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                }
            })?;
            let ts = self.read_timestamps(2);
            self.timings.eval_gpu_ms += self.ts_ms(ts[0], ts[1]);

            let out_bytes = std::slice::from_raw_parts_mut(
                out.as_mut_ptr() as *mut u8,
                out.len() * size_of::<Complex64>(),
            );
            self.download_bytes(&res.eval_out, out_bytes)?;
        }

        Ok(out)
    }

    fn set_precision(&mut self, precision: PrecisionMode) {
        self.near_precision = precision;
        self.last_precision = precision;
    }

    fn set_use_mlfmm(&mut self, use_mlfmm: bool) {
        self.use_mlfmm_next = use_mlfmm;
    }

    fn prefetch_far_plan(&mut self, k: f64) {
        if self.use_mlfmm_next || !self.all_rigid {
            return;
        }
        if let Some((pk, _)) = &self.prefetched_plan {
            if (*pk - k).abs() <= 1e-12 {
                return;
            }
        }
        if let Some((_, old)) = self.prefetched_plan.take() {
            let _ = old.join();
        }
        if let Some(res) = &self.mesh_res {
            let n = res.n;
            let block_size = res.block_size;
            let clusters = std::sync::Arc::clone(&res.clusters_host);
            let handle =
                std::thread::spawn(move || build_far_plan_host(n, block_size, &clusters, k));
            self.prefetched_plan = Some((k, handle));
        }
    }

    fn timings(&self) -> BackendTimings {
        self.timings
    }

    fn reset_timings(&mut self) {
        self.timings = BackendTimings::default();
    }

    fn vram_allocated_bytes(&self) -> u64 {
        self.vram_allocated_bytes.get()
    }

    fn vram_peak_bytes(&self) -> u64 {
        self.vram_peak_bytes.get()
    }

    fn supports_gpu_gmres(&self) -> bool {
        true
    }

    fn gmres_begin_cycle(
        &mut self,
        v0: &[&[Complex64]],
        rhs_ids: &[usize],
        restart: usize,
        max_num_rhs: usize,
    ) -> Result<(), GpuError> {
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let n = res.n;
        let max_rhs = max_num_rhs.clamp(1, 2);

        let need_alloc = match &self.gmres_res {
            Some(g) => g.n != n || g.restart < restart || g.max_num_rhs < max_rhs,
            None => true,
        };

        unsafe {
            if need_alloc {
                if let Some(mut old) = self.gmres_res.take() {
                    self.device.device_wait_idle()?;
                    self.track_free(old.total_bytes());
                    old.destroy(&self.device);
                }
                let res = self.mesh_res.as_ref().unwrap();
                let v_stride_rhs = (restart + 1) * n;
                let h_stride = restart + 4;
                let p_stride_rhs = (restart + 2) * 256;

                let v_basis = self.alloc_storage(max_rhs * v_stride_rhs * 16)?;
                let partials = self.alloc_storage(2 * p_stride_rhs * 16)?;
                let h_tmp = self.alloc_storage(2 * h_stride * 16)?;
                let h_buf = self.alloc_readback(2 * h_stride * 16)?;
                let h_staging = if !h_buf.is_mapped() {
                    Some(GpuBuffer::create_staging(
                        &self.device,
                        &self.mem_props,
                        (2 * h_stride * 16) as vk::DeviceSize,
                        vk::BufferUsageFlags::TRANSFER_DST,
                    )?)
                } else {
                    None
                };

                let pool_sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(24)];
                let pool_info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&pool_sizes);
                let desc_pool = self.device.create_descriptor_pool(&pool_info, None)?;
                let layouts = [
                    self.pipe_gmres_dot.set_layout,
                    self.pipe_gmres_reduce.set_layout,
                    self.pipe_gmres_vec.set_layout,
                ];
                let alloc_ds = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts);
                let sets = self.device.allocate_descriptor_sets(&alloc_ds)?;
                let (ds_dot, ds_reduce, ds_vec) = (sets[0], sets[1], sets[2]);

                self.write_descriptor_set(ds_dot, &[&v_basis, &res.vec_y, &partials, &h_buf]);
                self.write_descriptor_set(ds_reduce, &[&partials, &h_tmp, &h_buf]);
                self.write_descriptor_set(
                    ds_vec,
                    &[&v_basis, &res.vec_x, &res.vec_y, &h_tmp, &h_buf, &partials],
                );

                self.gmres_res = Some(GmresGpuResources {
                    n,
                    restart,
                    max_num_rhs: max_rhs,
                    v_basis,
                    partials,
                    h_tmp,
                    h_buf,
                    h_staging,
                    desc_pool,
                    ds_dot,
                    ds_reduce,
                    ds_vec,
                });
            }

            let g = self.gmres_res.as_ref().unwrap();
            let v_stride_rhs = (g.restart + 1) * n;
            for (slot, &rhs_id) in rhs_ids.iter().enumerate() {
                let bytes = std::slice::from_raw_parts(
                    v0[slot].as_ptr() as *const u8,
                    n * size_of::<Complex64>(),
                );
                let byte_off = rhs_id * v_stride_rhs * size_of::<Complex64>();
                self.upload_bytes_offset(&g.v_basis, byte_off, bytes)?;
            }
        }
        Ok(())
    }

    fn gmres_arnoldi_step(
        &mut self,
        j: usize,
        rhs_ids: &[usize],
        precision: PrecisionMode,
        h_cols_out: &mut [Vec<Complex64>],
    ) -> Result<(), GpuError> {
        self.last_precision = precision;
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let g = self
            .gmres_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("GMRES cycle not initialized".into()))?;

        let n = res.n;
        let num_rhs = rhs_ids.len();
        let rhs_map_0 = rhs_ids[0] as u32;
        let rhs_map_1 = if num_rhs > 1 { rhs_ids[1] as u32 } else { 0 };
        let k = self.k;
        let beta_im = 1.0 / k;
        let basis_len = (j + 1) as u32;
        let v_stride_rhs = ((g.restart + 1) * n) as u32;
        let h_stride = (g.restart + 4) as u32;
        let p_stride_rhs = ((g.restart + 2) * 256) as u32;
        let norm_slot = g.restart as u32;
        let flag_slot = (g.restart + 1) as u32;

        let t_wall = Instant::now();
        unsafe {
            let elem_groups = (n as u32).div_ceil(64);
            let vec_groups = (n as u32).div_ceil(256);
            let spmv_groups = (n as u32).div_ceil(8);
            let spmv_push = SpmvPush {
                n: n as u32,
                num_rhs: num_rhs as u32,
            };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let sync = |dev: &ash::Device, cmd: vk::CommandBuffer| {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            };
            let qp = self.query_pool;

            self.submit_one_shot(|dev, cmd| {
                if qp != vk::QueryPool::null() {
                    dev.cmd_reset_query_pool(cmd, qp, 0, 5);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }

                // 0) Copy V[rhs][j] -> vec_x[slot]
                let copy_push = GmresVecPush {
                    n: n as u32,
                    basis_len: j as u32,
                    v_stride_rhs,
                    h_stride,
                    p_stride_rhs,
                    flag_slot,
                    rhs_map_0,
                    rhs_map_1,
                    mode: 0,
                    is_pass2: 0,
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.layout,
                    0,
                    &[g.ds_vec],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_vec.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&copy_push),
                );
                dev.cmd_dispatch(cmd, vec_groups, num_rhs as u32, 1);
                sync(dev, cmd);

                // 1) Preconditioner: vec_z = M * vec_x
                self.record_preconditioner(dev, cmd, res, num_rhs as u32, true);
                sync(dev, cmd);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                }

                // 2) Far-field: vec_y = F * vec_z
                if let Some(mlfmm) = &self.mlfmm_res {
                    self.record_mlfmm_far(dev, cmd, res, mlfmm, num_rhs as u32, true);
                } else {
                    match precision {
                        PrecisionMode::Mixed => {
                            self.record_far_f32(dev, cmd, res, num_rhs as u32, true, k, beta_im);
                        }
                        PrecisionMode::Fp64 => {
                            let push = FarF64Push {
                                n: n as u32,
                                num_rhs: num_rhs as u32,
                                block_size: res.block_size as u32,
                                pad: 0,
                                k,
                                beta_im,
                            };
                            dev.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.pipe_far_f64.layout,
                                0,
                                &[res.ds_far_f64_z],
                                &[],
                            );
                            dev.cmd_push_constants(
                                cmd,
                                self.pipe_far_f64.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&push),
                            );
                            dev.cmd_dispatch(cmd, elem_groups, 1, 1);
                        }
                    }
                }
                sync(dev, cmd);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 2);
                }

                // 3) Near-field SpMV: vec_y += N * vec_z
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_spmv.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_spmv.layout,
                    0,
                    &[res.ds_spmv_z],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_spmv.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&spmv_push),
                );
                dev.cmd_dispatch(cmd, spmv_groups, 1, 1);
                sync(dev, cmd);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 3);
                }

                // 4) CGS2 Pass 1 on GPU: dot + reduce + axpy_norm + reduce_norm
                let dot1_push = GmresDotPush {
                    n: n as u32,
                    basis_len,
                    v_stride_rhs,
                    h_stride,
                    p_stride_rhs,
                    flag_slot,
                    rhs_map_0,
                    rhs_map_1,
                    is_pass2: 0,
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_dot.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_dot.layout,
                    0,
                    &[g.ds_dot],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_dot.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&dot1_push),
                );
                dev.cmd_dispatch(cmd, 256, basis_len + 1, num_rhs as u32);
                sync(dev, cmd);

                let red0_push = GmresReducePush {
                    basis_len,
                    h_stride,
                    p_stride_rhs,
                    norm_slot,
                    flag_slot,
                    mode: 0,
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.layout,
                    0,
                    &[g.ds_reduce],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_reduce.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&red0_push),
                );
                dev.cmd_dispatch(cmd, basis_len + 1, num_rhs as u32, 1);
                sync(dev, cmd);

                let axpy1_push = GmresVecPush {
                    n: n as u32,
                    basis_len,
                    v_stride_rhs,
                    h_stride,
                    p_stride_rhs,
                    flag_slot,
                    rhs_map_0,
                    rhs_map_1,
                    mode: 1,
                    is_pass2: 0,
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.layout,
                    0,
                    &[g.ds_vec],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_vec.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&axpy1_push),
                );
                dev.cmd_dispatch(cmd, 256, num_rhs as u32, 1);
                sync(dev, cmd);

                let red1_push = GmresReducePush {
                    basis_len,
                    h_stride,
                    p_stride_rhs,
                    norm_slot,
                    flag_slot,
                    mode: 1,
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.layout,
                    0,
                    &[g.ds_reduce],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_reduce.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&red1_push),
                );
                dev.cmd_dispatch(cmd, 1, num_rhs as u32, 1);
                sync(dev, cmd);

                // 5) Conditional CGS2 Pass 2 (early-exits on GPU if reorth_flag == 0)
                let dot2_push = GmresDotPush {
                    is_pass2: 1,
                    ..dot1_push
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_dot.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_dot.layout,
                    0,
                    &[g.ds_dot],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_dot.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&dot2_push),
                );
                dev.cmd_dispatch(cmd, 256, basis_len, num_rhs as u32);
                sync(dev, cmd);

                let red2_push = GmresReducePush {
                    mode: 2,
                    ..red0_push
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.layout,
                    0,
                    &[g.ds_reduce],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_reduce.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&red2_push),
                );
                dev.cmd_dispatch(cmd, basis_len, num_rhs as u32, 1);
                sync(dev, cmd);

                let axpy2_push = GmresVecPush {
                    is_pass2: 1,
                    ..axpy1_push
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.layout,
                    0,
                    &[g.ds_vec],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_vec.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&axpy2_push),
                );
                dev.cmd_dispatch(cmd, 256, num_rhs as u32, 1);
                sync(dev, cmd);

                let red3_push = GmresReducePush {
                    mode: 3,
                    ..red1_push
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_reduce.layout,
                    0,
                    &[g.ds_reduce],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_reduce.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&red3_push),
                );
                dev.cmd_dispatch(cmd, 1, num_rhs as u32, 1);
                sync(dev, cmd);

                // 6) Normalize w / h_next -> V[rhs][j + 1]
                let norm_push = GmresVecPush {
                    basis_len: j as u32,
                    mode: 2,
                    is_pass2: 0,
                    ..axpy1_push
                };
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.layout,
                    0,
                    &[g.ds_vec],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_vec.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&norm_push),
                );
                dev.cmd_dispatch(cmd, vec_groups, num_rhs as u32, 1);
                if qp != vk::QueryPool::null() {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 4);
                }
                if let Some(ref h_stg) = g.h_staging {
                    let xfer_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[xfer_barrier],
                        &[],
                        &[],
                    );
                    let copy_bytes =
                        (num_rhs * (h_stride as usize) * size_of::<Complex64>()) as vk::DeviceSize;
                    let region = vk::BufferCopy::default().size(copy_bytes);
                    dev.cmd_copy_buffer(cmd, g.h_buf.buffer, h_stg.buffer, &[region]);
                }
            })?;

            // Read tiny Hessenberg scalar buffer (~1-2 KB!) directly from mapped memory (0 submits, 0 allocs)
            let total_h_elems = num_rhs * (h_stride as usize);
            let mut h_host = vec![Complex64::new(0.0, 0.0); total_h_elems];
            let h_byte_len = total_h_elems * size_of::<Complex64>();
            if let Some(ref h_stg) = g.h_staging {
                ptr::copy_nonoverlapping(h_stg.mapped, h_host.as_mut_ptr() as *mut u8, h_byte_len);
            } else {
                let h_bytes =
                    std::slice::from_raw_parts_mut(h_host.as_mut_ptr() as *mut u8, h_byte_len);
                self.download_bytes(&g.h_buf, h_bytes)?;
            }

            for (slot, out) in h_cols_out.iter_mut().enumerate().take(num_rhs) {
                let base = slot * (h_stride as usize);
                out.clear();
                out.extend_from_slice(&h_host[base..base + j + 1]);
                let h_next = h_host[base + (flag_slot as usize)].im;
                out.push(Complex64::new(h_next, 0.0));
            }

            let ts = self.read_timestamps(5);
            let blk_ms = self.ts_ms(ts[0], ts[1]);
            let far_ms = self.ts_ms(ts[1], ts[2]);
            let spmv_ms = self.ts_ms(ts[2], ts[3]);
            let gmres_ms = self.ts_ms(ts[3], ts[4]);
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
            self.timings.block_jacobi_gpu_ms += blk_ms;
            self.timings.far_matvec_gpu_ms += far_ms;
            self.timings.spmv_gpu_ms += spmv_ms;
            self.timings.gmres_gpu_ms += gmres_ms;
            self.timings.matvec_xfer_sync_ms +=
                (wall_ms - blk_ms - far_ms - spmv_ms - gmres_ms).max(0.0);
            self.timings.matvec_calls += 1;
        }

        Ok(())
    }

    fn gmres_finish_cycle(
        &mut self,
        y_coeffs: &[&[Complex64]],
        rhs_ids: &[usize],
        dx_out: &mut [Complex64],
    ) -> Result<(), GpuError> {
        let res = self
            .mesh_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("Mesh not prepared".into()))?;
        let g = self
            .gmres_res
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("GMRES cycle not initialized".into()))?;

        let n = res.n;
        let num_rhs = rhs_ids.len();
        let rhs_map_0 = rhs_ids[0] as u32;
        let rhs_map_1 = if num_rhs > 1 { rhs_ids[1] as u32 } else { 0 };
        let h_stride = g.restart + 4;
        let max_k = y_coeffs.iter().map(|y| y.len()).max().unwrap_or(0);

        let mut y_host = vec![Complex64::new(0.0, 0.0); num_rhs * h_stride];
        for (slot, y) in y_coeffs.iter().enumerate() {
            y_host[slot * h_stride..slot * h_stride + y.len()].copy_from_slice(y);
        }

        unsafe {
            let y_bytes = std::slice::from_raw_parts(
                y_host.as_ptr() as *const u8,
                y_host.len() * size_of::<Complex64>(),
            );
            self.upload_bytes(&g.h_tmp, y_bytes)?;

            let vec_groups = (n as u32).div_ceil(256);
            let comb_push = GmresVecPush {
                n: n as u32,
                basis_len: max_k as u32,
                v_stride_rhs: ((g.restart + 1) * n) as u32,
                h_stride: h_stride as u32,
                p_stride_rhs: ((g.restart + 2) * 256) as u32,
                flag_slot: (g.restart + 1) as u32,
                rhs_map_0,
                rhs_map_1,
                mode: 3,
                is_pass2: 0,
            };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

            self.submit_one_shot(|dev, cmd| {
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_gmres_vec.layout,
                    0,
                    &[g.ds_vec],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_gmres_vec.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&comb_push),
                );
                dev.cmd_dispatch(cmd, vec_groups, num_rhs as u32, 1);
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                self.record_preconditioner(dev, cmd, res, num_rhs as u32, false);
            })?;

            let out_bytes = std::slice::from_raw_parts_mut(
                dx_out.as_mut_ptr() as *mut u8,
                num_rhs * n * size_of::<Complex64>(),
            );
            self.download_bytes(&res.vec_y, out_bytes)?;
        }

        Ok(())
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some((_, handle)) = self.prefetched_plan.take() {
                let _ = handle.join();
            }
            if let Some(mut gmres) = self.gmres_res.take() {
                gmres.destroy(&self.device);
            }
            if let Some(mut fmm) = self.mlfmm_res.take() {
                fmm.destroy(&self.device);
            }
            if let Some(mut res) = self.mesh_res.take() {
                res.destroy(&self.device);
            }
            if let Some(mut stg) = self.staging.borrow_mut().take() {
                stg.destroy(&self.device);
            }
            for p in &self.pipe_far_f32 {
                p.destroy(&self.device);
            }
            for p in &self.pipe_far_p2m {
                p.destroy(&self.device);
            }
            for p in &self.pipe_far_m2l {
                p.destroy(&self.device);
            }
            self.pipe_far_f64.destroy(&self.device);
            self.pipe_spmv.destroy(&self.device);
            self.pipe_near.destroy(&self.device);
            self.pipe_near_f32.destroy(&self.device);
            self.pipe_near_special.destroy(&self.device);
            self.pipe_block.destroy(&self.device);
            for p in &self.pipe_block_gs {
                p.destroy(&self.device);
            }
            self.pipe_block_invert.destroy(&self.device);
            self.pipe_near_res.destroy(&self.device);
            self.pipe_eval.destroy(&self.device);
            self.pipe_eval_f32.destroy(&self.device);
            self.pipe_gmres_dot.destroy(&self.device);
            self.pipe_gmres_reduce.destroy(&self.device);
            self.pipe_gmres_vec.destroy(&self.device);
            self.pipe_p2m.destroy(&self.device);
            self.pipe_m2m_phi.destroy(&self.device);
            self.pipe_m2m_theta.destroy(&self.device);
            self.pipe_m2l.destroy(&self.device);
            self.pipe_l2l_theta.destroy(&self.device);
            self.pipe_l2l_phi.destroy(&self.device);
            self.pipe_l2p.destroy(&self.device);
            if self.query_pool != vk::QueryPool::null() {
                self.device.destroy_query_pool(self.query_pool, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pipeline_cache_file_path(props: &vk::PhysicalDeviceProperties) -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    let uuid_hex: String = props
        .pipeline_cache_uuid
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Some(base.join("gpu-hrtf").join(format!(
        "vk_pipe_cache_{:04x}_{:04x}_{}.bin",
        props.vendor_id, props.device_id, uuid_hex
    )))
}

unsafe fn load_disk_pipeline_cache(
    device: &ash::Device,
    props: &vk::PhysicalDeviceProperties,
) -> (vk::PipelineCache, Option<std::path::PathBuf>) {
    let path = pipeline_cache_file_path(props);
    let initial_data = path
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .unwrap_or_default();
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_data);
    match device.create_pipeline_cache(&info, None) {
        Ok(cache) => (cache, path),
        Err(_) => {
            // Corrupt/incompatible cache file on disk: recreate empty cache
            let empty = vk::PipelineCacheCreateInfo::default();
            let cache = device
                .create_pipeline_cache(&empty, None)
                .unwrap_or(vk::PipelineCache::null());
            (cache, path)
        }
    }
}

unsafe fn save_and_destroy_pipeline_cache(
    device: &ash::Device,
    cache: vk::PipelineCache,
    path: Option<&std::path::Path>,
) {
    if cache == vk::PipelineCache::null() {
        return;
    }
    if let Some(p) = path {
        if let Ok(data) = device.get_pipeline_cache_data(cache) {
            if !data.is_empty() {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = p.with_extension(format!("tmp.{}", std::process::id()));
                if std::fs::write(&tmp, &data).is_ok() {
                    let _ = std::fs::rename(&tmp, p);
                }
            }
        }
    }
    device.destroy_pipeline_cache(cache, None);
}

fn find_staging_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let host_vis = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let host_coh = host_vis | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host_cached = host_coh | vk::MemoryPropertyFlags::HOST_CACHED;
    let dev_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;

    // Prefer host-cached system RAM (excluding DEVICE_LOCAL BAR1 on discrete GPUs).
    let tiers = [
        (host_cached, dev_local),
        (host_coh, dev_local),
        (host_cached, vk::MemoryPropertyFlags::empty()),
        (host_coh, vk::MemoryPropertyFlags::empty()),
        (host_vis, vk::MemoryPropertyFlags::empty()),
    ];
    for (req, forbid) in tiers {
        let mut best: Option<(u32, u64)> = None;
        for i in 0..mem_props.memory_type_count {
            if (type_bits & (1 << i)) == 0 {
                continue;
            }
            let mt = mem_props.memory_types[i as usize];
            if mt.property_flags.contains(req) && !mt.property_flags.intersects(forbid) {
                let heap_size = mem_props.memory_heaps[mt.heap_index as usize].size;
                if best.is_none_or(|(_, s)| heap_size > s) {
                    best = Some((i, heap_size));
                }
            }
        }
        if let Some((idx, _)) = best {
            return Some(idx);
        }
    }
    None
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let mut best: Option<(u32, u64)> = None;
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) == 0 {
            continue;
        }
        let mt = mem_props.memory_types[i as usize];
        if mt.property_flags.contains(required) {
            let heap_size = mem_props.memory_heaps[mt.heap_index as usize].size;
            if best.is_none_or(|(_, s)| heap_size > s) {
                best = Some((i, heap_size));
            }
        }
    }
    best.map(|(i, _)| i)
}

unsafe fn select_physical_device(
    instance: &ash::Instance,
    pdevices: &[vk::PhysicalDevice],
) -> Result<usize, GpuError> {
    if let Ok(idx_str) = std::env::var("GPU_HRTF_DEVICE") {
        if let Ok(idx) = idx_str.parse::<usize>() {
            if idx < pdevices.len() {
                return Ok(idx);
            }
        }
    }
    let mut best: Option<(usize, i32)> = None;
    for (i, &pd) in pdevices.iter().enumerate() {
        let props = instance.get_physical_device_properties(pd);
        let feats = instance.get_physical_device_features(pd);
        let qfs = instance.get_physical_device_queue_family_properties(pd);
        let has_compute = qfs
            .iter()
            .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
        if !has_compute || feats.shader_float64 == vk::FALSE {
            continue;
        }
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 300,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 100,
            vk::PhysicalDeviceType::CPU => 10,
            _ => 50,
        };
        if best.is_none_or(|(_, s)| score > s) {
            best = Some((i, score));
        }
    }
    best.map(|(i, _)| i).ok_or(GpuError::NoDevice)
}
