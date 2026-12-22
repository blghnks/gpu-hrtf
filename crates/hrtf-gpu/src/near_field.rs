use hrtf_core::octree::Octree;
use hrtf_core::types::{Mesh, Vec3};
use num_complex::Complex64;
use rayon::prelude::*;
use std::collections::HashMap;

pub const NEAR_FIELD_FACTOR: f64 = 4.0;
pub const BLOCK_SIZE: usize = 32;
pub const NEAR_PREC_SWEEPS: usize = 10;
pub const NEAR_PREC_OMEGA: f64 = 0.80;

#[derive(Debug, Clone)]
pub struct NearFieldPattern {
    pub n: usize,
    pub block_size: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub pair_row: Vec<u32>,
    pub thresh_sq: Vec<f64>,
}

impl NearFieldPattern {
    /// Lightweight near-field pattern with zero matrix pairs, sufficient for
    /// `evaluate_grid` when reusing cached BEM surface solutions.
    pub fn empty_for_eval(mesh: &Mesh, near_factor: f64) -> Self {
        let n = mesh.elements.len();
        let thresh_sq: Vec<f64> = mesh
            .elements
            .iter()
            .map(|e| {
                let t = near_factor * e.area.sqrt();
                t * t
            })
            .collect();
        Self {
            n,
            block_size: 1,
            row_ptr: vec![0u32; n + 1],
            col_idx: Vec::new(),
            pair_row: Vec::new(),
            thresh_sq,
        }
    }

    pub fn build(mesh: &Mesh, near_factor: f64, block_size: usize) -> Self {
        let n = mesh.elements.len();
        let thresh: Vec<f64> = mesh
            .elements
            .iter()
            .map(|e| near_factor * e.area.sqrt())
            .collect();
        let thresh_sq: Vec<f64> = thresh.iter().map(|&t| t * t).collect();

        let max_thresh = thresh.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
        let inv_cell = 1.0 / max_thresh;

        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        for el in &mesh.elements {
            bmin.x = bmin.x.min(el.centroid.x);
            bmin.y = bmin.y.min(el.centroid.y);
            bmin.z = bmin.z.min(el.centroid.z);
        }

        let cell_of = |p: Vec3| -> (i32, i32, i32) {
            (
                ((p.x - bmin.x) * inv_cell).floor() as i32,
                ((p.y - bmin.y) * inv_cell).floor() as i32,
                ((p.z - bmin.z) * inv_cell).floor() as i32,
            )
        };

        let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        for (j, el) in mesh.elements.iter().enumerate() {
            grid.entry(cell_of(el.centroid)).or_default().push(j as u32);
        }

        let rows: Vec<Vec<u32>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let xi = mesh.elements[i].centroid;
                let (cx, cy, cz) = cell_of(xi);
                let mut cols = Vec::with_capacity(128);

                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &j_u32 in bucket {
                                    let j = j_u32 as usize;
                                    let r2 = (mesh.elements[j].centroid - xi).norm_sq();
                                    if r2 < thresh_sq[j] {
                                        cols.push(j_u32);
                                    }
                                }
                            }
                        }
                    }
                }

                let b_start = (i / block_size) * block_size;
                let b_end = (b_start + block_size).min(n);
                for j in b_start..b_end {
                    cols.push(j as u32);
                }

                cols.sort_unstable();
                cols.dedup();
                cols
            })
            .collect();

        let total_nnz: usize = rows.iter().map(|r| r.len()).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut pair_row = Vec::with_capacity(total_nnz);

        let mut offset = 0u32;
        row_ptr.push(0);
        for (i, cols) in rows.into_iter().enumerate() {
            let row_u32 = i as u32;
            offset += cols.len() as u32;
            row_ptr.push(offset);
            for c in cols {
                col_idx.push(c);
                pair_row.push(row_u32);
            }
        }

        Self {
            n,
            block_size,
            row_ptr,
            col_idx,
            pair_row,
            thresh_sq,
        }
    }

    pub fn build_from_octree_level(
        mesh: &Mesh,
        octree: &Octree,
        leaf_level: usize,
        near_factor: f64,
        block_size: usize,
    ) -> Self {
        let n = mesh.elements.len();
        let thresh_sq: Vec<f64> = mesh
            .elements
            .iter()
            .map(|e| {
                let t = near_factor * e.area.sqrt();
                t * t
            })
            .collect();

        let lvl = &octree.levels[leaf_level];
        let mut elem_leaf = vec![0usize; n];
        for (nid, node) in lvl.nodes.iter().enumerate() {
            for idx in elem_leaf
                .iter_mut()
                .take(node.elem_end as usize)
                .skip(node.elem_start as usize)
            {
                *idx = nid;
            }
        }

        let rows: Vec<Vec<u32>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let lid = elem_leaf[i];
                let cs = lvl.colleague_row_ptr[lid] as usize;
                let ce = lvl.colleague_row_ptr[lid + 1] as usize;
                let mut cols = Vec::with_capacity(256);
                for &nb in &lvl.colleague_nodes[cs..ce] {
                    let nb_node = &lvl.nodes[nb as usize];
                    for j in nb_node.elem_start..nb_node.elem_end {
                        cols.push(j);
                    }
                }
                cols.sort_unstable();
                cols.dedup();
                cols
            })
            .collect();

        let total_nnz: usize = rows.iter().map(|r| r.len()).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut pair_row = Vec::with_capacity(total_nnz);

        let mut offset = 0u32;
        row_ptr.push(0);
        for (i, cols) in rows.into_iter().enumerate() {
            let row_u32 = i as u32;
            offset += cols.len() as u32;
            row_ptr.push(offset);
            for c in cols {
                col_idx.push(c);
                pair_row.push(row_u32);
            }
        }

        Self {
            n,
            block_size,
            row_ptr,
            col_idx,
            pair_row,
            thresh_sq,
        }
    }

    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }
}

pub fn invert_block_jacobi(pattern: &NearFieldPattern, near_vals: &[Complex64]) -> Vec<Complex64> {
    let n = pattern.n;
    let bs = pattern.block_size;
    let num_blocks = n.div_ceil(bs);
    let mut inv_blocks = vec![Complex64::new(0.0, 0.0); num_blocks * bs * bs];

    inv_blocks
        .par_chunks_mut(bs * bs)
        .enumerate()
        .for_each(|(bid, out_block)| {
            let base = bid * bs;
            let count = (n - base).min(bs);
            let mut a = vec![Complex64::new(0.0, 0.0); count * count];
            let mut inv = vec![Complex64::new(0.0, 0.0); count * count];
            for i in 0..count {
                inv[i * count + i] = Complex64::new(1.0, 0.0);
                let row = base + i;
                let start = pattern.row_ptr[row] as usize;
                let end = pattern.row_ptr[row + 1] as usize;
                for (&col_u32, &val) in pattern.col_idx[start..end]
                    .iter()
                    .zip(&near_vals[start..end])
                {
                    let col = col_u32 as usize;
                    if col >= base && col < base + count {
                        a[i * count + (col - base)] = val;
                    }
                }
            }

            let mut singular = false;
            for k in 0..count {
                let mut piv = k;
                let mut best = a[k * count + k].norm_sqr();
                for i in (k + 1)..count {
                    let v = a[i * count + k].norm_sqr();
                    if v > best {
                        best = v;
                        piv = i;
                    }
                }
                if best <= 1e-28 {
                    singular = true;
                    break;
                }
                if piv != k {
                    for j in 0..count {
                        a.swap(k * count + j, piv * count + j);
                        inv.swap(k * count + j, piv * count + j);
                    }
                }
                let scale = Complex64::new(1.0, 0.0) / a[k * count + k];
                for j in 0..count {
                    a[k * count + j] *= scale;
                    inv[k * count + j] *= scale;
                }
                for i in 0..count {
                    if i == k {
                        continue;
                    }
                    let factor = a[i * count + k];
                    if factor.norm_sqr() == 0.0 {
                        continue;
                    }
                    for j in 0..count {
                        let akj = a[k * count + j];
                        let ikj = inv[k * count + j];
                        a[i * count + j] -= factor * akj;
                        inv[i * count + j] -= factor * ikj;
                    }
                }
            }

            if singular {
                for i in 0..count {
                    out_block[i * bs + i] = Complex64::new(1.0, 0.0);
                }
            } else {
                for i in 0..count {
                    for j in 0..count {
                        out_block[i * bs + j] = inv[i * count + j];
                    }
                }
            }
        });

    inv_blocks
}
