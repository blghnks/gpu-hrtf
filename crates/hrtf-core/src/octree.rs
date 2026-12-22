use crate::types::{Mesh, Vec3};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct OctreeNode {
    pub center: Vec3,
    pub half_size: f64,
    pub grid_coord: [i32; 3],
    pub parent: u32,
    pub child_start: u32,
    pub child_count: u32,
    pub elem_start: u32,
    pub elem_end: u32,
}

#[derive(Debug, Clone)]
pub struct OctreeLevel {
    pub level: usize,
    pub box_size: f64,
    pub max_elem_radius: f64,
    pub nodes: Vec<OctreeNode>,
    pub m2l_row_ptr: Vec<u32>,
    pub m2l_src_node: Vec<u32>,
    pub m2l_shift_idx: Vec<u32>,
    pub unique_shifts: Vec<[i32; 3]>,
    pub colleague_row_ptr: Vec<u32>,
    pub colleague_nodes: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Octree {
    pub origin: Vec3,
    pub root_size: f64,
    pub levels: Vec<OctreeLevel>,
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
}

impl Octree {
    pub fn build(mesh: &Mesh, max_depth: usize) -> Self {
        let n = mesh.elements.len();
        assert!(n > 0);
        let depth = max_depth.clamp(2, 6);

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

        let extent = (bmax.x - bmin.x)
            .max(bmax.y - bmin.y)
            .max(bmax.z - bmin.z)
            .max(1e-6);
        let pad = extent * 1e-4;
        let root_size = extent + 2.0 * pad;
        let center_all = (bmin + bmax) * 0.5;
        let origin = Vec3::new(
            center_all.x - 0.5 * root_size,
            center_all.y - 0.5 * root_size,
            center_all.z - 0.5 * root_size,
        );

        let grid_n = 1i32 << depth;
        let inv_leaf = (grid_n as f64) / root_size;

        let mut keyed: Vec<(u64, [i32; 3], usize)> = mesh
            .elements
            .iter()
            .enumerate()
            .map(|(idx, el)| {
                let ix =
                    (((el.centroid.x - origin.x) * inv_leaf).floor() as i32).clamp(0, grid_n - 1);
                let iy =
                    (((el.centroid.y - origin.y) * inv_leaf).floor() as i32).clamp(0, grid_n - 1);
                let iz =
                    (((el.centroid.z - origin.z) * inv_leaf).floor() as i32).clamp(0, grid_n - 1);
                let code = morton3d(ix as u32, iy as u32, iz as u32);
                (code, [ix, iy, iz], idx)
            })
            .collect();

        keyed.sort_unstable_by_key(|&(code, _, idx)| (code, idx));

        let perm: Vec<usize> = keyed.iter().map(|&(_, _, idx)| idx).collect();
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        let mut levels: Vec<OctreeLevel> = Vec::with_capacity(depth + 1);
        for l in 0..=depth {
            let shift = depth - l;
            let box_size = root_size / ((1u32 << l) as f64);
            let half_size = 0.5 * box_size;
            let mut nodes = Vec::new();

            let mut i = 0usize;
            while i < n {
                let c0 = [
                    keyed[i].1[0] >> shift,
                    keyed[i].1[1] >> shift,
                    keyed[i].1[2] >> shift,
                ];
                let start = i;
                i += 1;
                while i < n {
                    let ci = [
                        keyed[i].1[0] >> shift,
                        keyed[i].1[1] >> shift,
                        keyed[i].1[2] >> shift,
                    ];
                    if ci != c0 {
                        break;
                    }
                    i += 1;
                }
                let center = Vec3::new(
                    origin.x + (c0[0] as f64 + 0.5) * box_size,
                    origin.y + (c0[1] as f64 + 0.5) * box_size,
                    origin.z + (c0[2] as f64 + 0.5) * box_size,
                );
                nodes.push(OctreeNode {
                    center,
                    half_size,
                    grid_coord: c0,
                    parent: u32::MAX,
                    child_start: 0,
                    child_count: 0,
                    elem_start: start as u32,
                    elem_end: i as u32,
                });
            }

            let mut max_elem_radius = 0.0_f64;
            for node in &nodes {
                for &old_idx in &perm[(node.elem_start as usize)..(node.elem_end as usize)] {
                    let el = &mesh.elements[old_idx];
                    let [v0, v1, v2] = el.vertices;
                    let qs = [
                        (4.0 * v0 + v1 + v2) * (1.0 / 6.0),
                        (v0 + 4.0 * v1 + v2) * (1.0 / 6.0),
                        (v0 + v1 + 4.0 * v2) * (1.0 / 6.0),
                    ];
                    for q in qs {
                        max_elem_radius = max_elem_radius.max((q - node.center).norm());
                    }
                }
            }

            levels.push(OctreeLevel {
                level: l,
                box_size,
                max_elem_radius,
                nodes,
                m2l_row_ptr: Vec::new(),
                m2l_src_node: Vec::new(),
                m2l_shift_idx: Vec::new(),
                unique_shifts: Vec::new(),
                colleague_row_ptr: Vec::new(),
                colleague_nodes: Vec::new(),
            });
        }

        for l in 0..depth {
            let mut parent_map: HashMap<[i32; 3], u32> =
                HashMap::with_capacity(levels[l].nodes.len() * 2);
            for (p_idx, p_node) in levels[l].nodes.iter().enumerate() {
                parent_map.insert(p_node.grid_coord, p_idx as u32);
            }

            let mut child_idx = 0usize;
            let num_children = levels[l + 1].nodes.len();
            while child_idx < num_children {
                let cc = levels[l + 1].nodes[child_idx].grid_coord;
                let pc = [cc[0] >> 1, cc[1] >> 1, cc[2] >> 1];
                let p_idx = parent_map[&pc];
                let c_start = child_idx;
                while child_idx < num_children {
                    let c2 = levels[l + 1].nodes[child_idx].grid_coord;
                    if [c2[0] >> 1, c2[1] >> 1, c2[2] >> 1] != pc {
                        break;
                    }
                    levels[l + 1].nodes[child_idx].parent = p_idx;
                    child_idx += 1;
                }
                levels[l].nodes[p_idx as usize].child_start = c_start as u32;
                levels[l].nodes[p_idx as usize].child_count = (child_idx - c_start) as u32;
            }
        }

        for l in 0..=depth {
            let mut coord_to_idx: HashMap<[i32; 3], u32> =
                HashMap::with_capacity(levels[l].nodes.len() * 2);
            for (idx, node) in levels[l].nodes.iter().enumerate() {
                coord_to_idx.insert(node.grid_coord, idx as u32);
            }

            let num_nodes = levels[l].nodes.len();
            let mut col_row_ptr = Vec::with_capacity(num_nodes + 1);
            let mut col_nodes = Vec::with_capacity(num_nodes * 16);
            col_row_ptr.push(0);

            for i in 0..num_nodes {
                let c = levels[l].nodes[i].grid_coord;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(&nb) = coord_to_idx.get(&[c[0] + dx, c[1] + dy, c[2] + dz])
                            {
                                col_nodes.push(nb);
                            }
                        }
                    }
                }
                col_row_ptr.push(col_nodes.len() as u32);
            }
            levels[l].colleague_row_ptr = col_row_ptr;
            levels[l].colleague_nodes = col_nodes;

            if l >= 2 {
                let mut shift_map: HashMap<[i32; 3], u32> = HashMap::new();
                let mut unique_shifts = Vec::new();
                let mut m2l_row_ptr = Vec::with_capacity(num_nodes + 1);
                let mut m2l_src_node = Vec::new();
                let mut m2l_shift_idx = Vec::new();
                m2l_row_ptr.push(0);

                for i in 0..num_nodes {
                    let node_i = &levels[l].nodes[i];
                    let ci = node_i.grid_coord;
                    let pi = node_i.parent as usize;
                    let p_start = levels[l - 1].colleague_row_ptr[pi] as usize;
                    let p_end = levels[l - 1].colleague_row_ptr[pi + 1] as usize;

                    for &p_col in &levels[l - 1].colleague_nodes[p_start..p_end] {
                        let p_node = &levels[l - 1].nodes[p_col as usize];
                        let cs = p_node.child_start as usize;
                        let ce = cs + p_node.child_count as usize;
                        for j in cs..ce {
                            let cj = levels[l].nodes[j].grid_coord;
                            let dx = cj[0] - ci[0];
                            let dy = cj[1] - ci[1];
                            let dz = cj[2] - ci[2];
                            if dx.abs().max(dy.abs()).max(dz.abs()) >= 2 {
                                let shift_key = [dx, dy, dz];
                                let s_idx = *shift_map.entry(shift_key).or_insert_with(|| {
                                    let id = unique_shifts.len() as u32;
                                    unique_shifts.push(shift_key);
                                    id
                                });
                                m2l_src_node.push(j as u32);
                                m2l_shift_idx.push(s_idx);
                            }
                        }
                    }
                    m2l_row_ptr.push(m2l_src_node.len() as u32);
                }

                levels[l].m2l_row_ptr = m2l_row_ptr;
                levels[l].m2l_src_node = m2l_src_node;
                levels[l].m2l_shift_idx = m2l_shift_idx;
                levels[l].unique_shifts = unique_shifts;
            }
        }

        Self {
            origin,
            root_size,
            levels,
            perm,
            inv_perm,
        }
    }

    pub fn recommended_depth(num_elements: usize) -> usize {
        if num_elements <= 8_000 {
            3
        } else if num_elements <= 35_000 {
            4
        } else if num_elements <= 160_000 {
            5
        } else {
            6
        }
    }

    pub fn active_leaf_level(&self, k: f64, min_ka: f64) -> Option<usize> {
        let max_l = self.levels.len() - 1;
        for l in (2..=max_l).rev() {
            let lvl = &self.levels[l];
            if k * lvl.box_size >= min_ka && lvl.max_elem_radius <= 0.96 * lvl.box_size {
                return Some(l);
            }
        }
        None
    }

    pub fn reordered_mesh(&self, mesh: &Mesh) -> Mesh {
        let elements = self
            .perm
            .iter()
            .map(|&old| mesh.elements[old].clone())
            .collect();
        Mesh {
            vertices: mesh.vertices.clone(),
            elements,
            material_names: mesh.material_names.clone(),
        }
    }
}

#[inline]
fn morton3d(x: u32, y: u32, z: u32) -> u64 {
    part1by2(x as u64) | (part1by2(y as u64) << 1) | (part1by2(z as u64) << 2)
}

#[inline]
fn part1by2(mut n: u64) -> u64 {
    n &= 0x001f_ffff;
    n = (n | (n << 32)) & 0x001f_0000_0000_ffff;
    n = (n | (n << 16)) & 0x001f_0000_ff00_00ff;
    n = (n | (n << 8)) & 0x100f_00f0_0f00_f00f;
    n = (n | (n << 4)) & 0x10c3_0c30_c30c_30c3;
    n = (n | (n << 2)) & 0x1249_2492_4924_9249;
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_sphere_mesh;

    #[test]
    fn octree_partition_covers_all_pairs_without_overlap() {
        let mesh = generate_sphere_mesh(0.1, 2).unwrap();
        let tree = Octree::build(&mesh, 3);
        let n = mesh.elements.len();
        let leaf_l = 3usize;

        let mut leaf_of = vec![0usize; n];
        for (nid, node) in tree.levels[leaf_l].nodes.iter().enumerate() {
            for e in node.elem_start..node.elem_end {
                leaf_of[e as usize] = nid;
            }
        }

        let mut covered = vec![0u8; n * n];

        for (i_leaf, node_i) in tree.levels[leaf_l].nodes.iter().enumerate() {
            let cs = tree.levels[leaf_l].colleague_row_ptr[i_leaf] as usize;
            let ce = tree.levels[leaf_l].colleague_row_ptr[i_leaf + 1] as usize;
            for &j_leaf in &tree.levels[leaf_l].colleague_nodes[cs..ce] {
                let node_j = &tree.levels[leaf_l].nodes[j_leaf as usize];
                for i in node_i.elem_start..node_i.elem_end {
                    for j in node_j.elem_start..node_j.elem_end {
                        covered[i as usize * n + j as usize] += 1;
                    }
                }
            }
        }

        for l in 2..=leaf_l {
            let lvl = &tree.levels[l];
            for (i_node, node_i) in lvl.nodes.iter().enumerate() {
                let ms = lvl.m2l_row_ptr[i_node] as usize;
                let me = lvl.m2l_row_ptr[i_node + 1] as usize;
                for &j_node in &lvl.m2l_src_node[ms..me] {
                    let node_j = &lvl.nodes[j_node as usize];
                    for i in node_i.elem_start..node_i.elem_end {
                        for j in node_j.elem_start..node_j.elem_end {
                            covered[i as usize * n + j as usize] += 1;
                        }
                    }
                }
            }
        }

        assert!(covered.iter().all(|&c| c == 1));
    }
}
