use crate::types::{Mesh, Vec3};

#[inline]
fn split_by_3(a: u32) -> u64 {
    let mut x = (a as u64) & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

#[inline]
pub fn morton_encode_3d(x: u32, y: u32, z: u32) -> u64 {
    split_by_3(x) | (split_by_3(y) << 1) | (split_by_3(z) << 2)
}

pub fn morton_order_elements(mesh: &Mesh) -> Vec<usize> {
    let n = mesh.elements.len();
    if n == 0 {
        return Vec::new();
    }
    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for el in &mesh.elements {
        bmin.x = bmin.x.min(el.centroid.x);
        bmin.y = bmin.y.min(el.centroid.y);
        bmin.z = bmin.z.min(el.centroid.z);
        bmax.x = bmax.x.max(el.centroid.x);
        bmax.y = bmax.y.max(el.centroid.y);
        bmax.z = bmax.z.max(el.centroid.z);
    }
    let span = (bmax.x - bmin.x)
        .max(bmax.y - bmin.y)
        .max(bmax.z - bmin.z)
        .max(1e-12);
    let scale = ((1u32 << 21) - 1) as f64 / span;

    let mut keyed: Vec<(u64, usize)> = mesh
        .elements
        .iter()
        .enumerate()
        .map(|(i, el)| {
            let ix = ((el.centroid.x - bmin.x) * scale).clamp(0.0, 2_097_151.0) as u32;
            let iy = ((el.centroid.y - bmin.y) * scale).clamp(0.0, 2_097_151.0) as u32;
            let iz = ((el.centroid.z - bmin.z) * scale).clamp(0.0, 2_097_151.0) as u32;
            (morton_encode_3d(ix, iy, iz), i)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, _)| code);
    keyed.into_iter().map(|(_, idx)| idx).collect()
}

/// Spatially compact recursive KD-tree ordering aligned to 32 / 64 / 256-element blocks.
/// Keeps Block-Jacobi diagonal blocks (size 32) and far-field cluster tiles (size 64 and 256)
/// tightly localized without Morton Z-curve octant jumps.
pub fn kdtree_order_elements(mesh: &Mesh) -> Vec<usize> {
    let n = mesh.elements.len();
    if n == 0 {
        return Vec::new();
    }
    let centroids: Vec<[f64; 3]> = mesh
        .elements
        .iter()
        .map(|el| [el.centroid.x, el.centroid.y, el.centroid.z])
        .collect();
    let mut indices: Vec<usize> = (0..n).collect();

    fn recurse(slice: &mut [usize], centroids: &[[f64; 3]]) {
        let m = slice.len();
        if m <= 32 {
            return;
        }
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &idx in slice.iter() {
            let p = centroids[idx];
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
        }
        let ex = bmax[0] - bmin[0];
        let ey = bmax[1] - bmin[1];
        let ez = bmax[2] - bmin[2];
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };

        let step = if m >= 512 {
            256
        } else if m >= 128 {
            64
        } else {
            32
        };
        let mut mid = ((m / 2) / step) * step;
        if mid == 0 {
            mid = step;
        }
        if mid >= m {
            mid = m - step;
        }
        if mid == 0 || mid >= m {
            return;
        }

        slice.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a][axis]
                .total_cmp(&centroids[b][axis])
                .then_with(|| a.cmp(&b))
        });
        let (left, right) = slice.split_at_mut(mid);
        recurse(left, centroids);
        recurse(right, centroids);
    }

    recurse(&mut indices, &centroids);
    indices
}
