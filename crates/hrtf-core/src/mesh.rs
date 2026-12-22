use crate::grid::load_mesh2hrtf_eval_grid;
use crate::types::{
    AcousticMedium, CoreError, EvalGrid, MaterialCurve, MaterialKind, Mesh, MeshStats, SourceSpec,
    Triangle, Vec3,
};
use num_complex::Complex64;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

impl Mesh {
    pub fn from_raw(
        vertices: Vec<Vec3>,
        faces: Vec<([usize; 3], usize)>,
        material_names: Vec<String>,
    ) -> Result<Self, CoreError> {
        if vertices.is_empty() || faces.is_empty() {
            return Err(CoreError::InvalidMesh(
                "Mesh has no vertices or faces".into(),
            ));
        }
        let mut elements = Vec::with_capacity(faces.len());
        for (idx, (tri, mat_id)) in faces.into_iter().enumerate() {
            if tri[0] >= vertices.len() || tri[1] >= vertices.len() || tri[2] >= vertices.len() {
                return Err(CoreError::InvalidMesh(format!(
                    "Face {idx} references out-of-range vertex {:?}",
                    tri
                )));
            }
            let v0 = vertices[tri[0]];
            let v1 = vertices[tri[1]];
            let v2 = vertices[tri[2]];
            let cross = (v1 - v0).cross(v2 - v0);
            let jacobian = cross.norm();
            if jacobian <= 1e-24 {
                return Err(CoreError::InvalidMesh(format!("Degenerate face {idx}")));
            }
            let area = 0.5 * jacobian;
            let normal = cross * (1.0 / jacobian);
            let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
            elements.push(Triangle {
                indices: tri,
                vertices: [v0, v1, v2],
                centroid,
                normal,
                area,
                jacobian,
                material_id: mat_id,
            });
        }
        Ok(Self {
            vertices,
            elements,
            material_names,
        })
    }

    pub fn stats(&self, speed_of_sound: f64) -> MeshStats {
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &v in &self.vertices {
            bmin.x = bmin.x.min(v.x);
            bmin.y = bmin.y.min(v.y);
            bmin.z = bmin.z.min(v.z);
            bmax.x = bmax.x.max(v.x);
            bmax.y = bmax.y.max(v.y);
            bmax.z = bmax.z.max(v.z);
        }
        let diameter = (bmax - bmin).norm();

        let mut min_edge = f64::INFINITY;
        let mut max_edge = 0.0_f64;
        let mut sum_edge = 0.0_f64;
        let mut sum_eq_edge = 0.0_f64;
        let mut sum_area = 0.0_f64;
        let mut signed_volume = 0.0_f64;

        for el in &self.elements {
            let [v0, v1, v2] = el.vertices;
            let e0 = (v1 - v0).norm();
            let e1 = (v2 - v1).norm();
            let e2 = (v0 - v2).norm();
            let emax = e0.max(e1).max(e2);
            let emin = e0.min(e1).min(e2);
            min_edge = min_edge.min(emin);
            max_edge = max_edge.max(emax);
            sum_edge += (e0 + e1 + e2) / 3.0;
            sum_eq_edge += el.area.sqrt();
            sum_area += el.area;
            signed_volume += v0.dot(v1.cross(v2)) / 6.0;
        }

        let n = self.elements.len() as f64;
        let avg_edge = sum_edge / n;
        let avg_eq_edge = sum_eq_edge / n;
        let avg_area = sum_area / n;
        let max_recommended_freq = speed_of_sound / (6.0 * avg_eq_edge);

        MeshStats {
            num_vertices: self.vertices.len(),
            num_elements: self.elements.len(),
            bbox_min: bmin,
            bbox_max: bmax,
            diameter,
            min_edge,
            avg_edge,
            max_edge,
            avg_area,
            signed_volume,
            max_recommended_freq,
        }
    }

    pub fn ensure_outward_normals(&mut self) -> bool {
        let vol: f64 = self
            .elements
            .iter()
            .map(|el| el.vertices[0].dot(el.vertices[1].cross(el.vertices[2])) / 6.0)
            .sum();
        if vol < 0.0 {
            self.flip_normals();
            true
        } else {
            false
        }
    }

    pub fn flip_normals(&mut self) {
        for el in &mut self.elements {
            el.indices.swap(1, 2);
            el.vertices.swap(1, 2);
            el.normal = -el.normal;
        }
    }

    pub fn scale(&mut self, factor: f64) {
        if (factor - 1.0).abs() < 1e-15 {
            return;
        }
        for v in &mut self.vertices {
            *v = *v * factor;
        }
        let area_scale = factor * factor;
        for el in &mut self.elements {
            for v in &mut el.vertices {
                *v = *v * factor;
            }
            el.centroid = el.centroid * factor;
            el.area *= area_scale;
            el.jacobian *= area_scale;
        }
    }

    pub fn permute_elements(&mut self, order: &[usize]) {
        assert_eq!(order.len(), self.elements.len());
        let old = std::mem::take(&mut self.elements);
        self.elements = order.iter().map(|&i| old[i].clone()).collect();
    }

    pub fn select_elements_by_material(&self, name: &str) -> Vec<usize> {
        let Some(mat_id) = self
            .material_names
            .iter()
            .position(|m| m.eq_ignore_ascii_case(name))
        else {
            return Vec::new();
        };
        self.elements
            .iter()
            .enumerate()
            .filter_map(|(i, el)| (el.material_id == mat_id).then_some(i))
            .collect()
    }

    pub fn select_elements_near_point(&self, target: Vec3, radius: f64) -> Vec<usize> {
        let r_sq = radius * radius;
        let mut inside: Vec<usize> = self
            .elements
            .iter()
            .enumerate()
            .filter_map(|(i, el)| ((el.centroid - target).norm_sq() <= r_sq).then_some(i))
            .collect();
        if inside.is_empty() {
            if let Some((idx, _)) = self.elements.iter().enumerate().min_by(|(_, a), (_, b)| {
                let da = (a.centroid - target).norm_sq();
                let db = (b.centroid - target).norm_sq();
                da.total_cmp(&db)
            }) {
                inside.push(idx);
            }
        }
        inside
    }

    pub fn source_spec_from_elements(
        &self,
        name: impl Into<String>,
        element_indices: Vec<usize>,
        velocity: Complex64,
    ) -> Result<SourceSpec, CoreError> {
        if element_indices.is_empty() {
            return Err(CoreError::InvalidConfig(
                "Source selection contains no elements".into(),
            ));
        }
        let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut area = 0.0;
        for &idx in &element_indices {
            let el = &self.elements[idx];
            area += el.area;
            for v in el.vertices {
                bmin.x = bmin.x.min(v.x);
                bmin.y = bmin.y.min(v.y);
                bmin.z = bmin.z.min(v.z);
                bmax.x = bmax.x.max(v.x);
                bmax.y = bmax.y.max(v.y);
                bmax.z = bmax.z.max(v.z);
            }
        }
        let center = (bmin + bmax) * 0.5;
        Ok(SourceSpec {
            name: name.into(),
            element_indices,
            center,
            area,
            velocity,
        })
    }
}

pub fn generate_sphere_mesh(radius: f64, subdivisions: u32) -> Result<Mesh, CoreError> {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut verts = vec![
        Vec3::new(-1.0, t, 0.0).normalized(),
        Vec3::new(1.0, t, 0.0).normalized(),
        Vec3::new(-1.0, -t, 0.0).normalized(),
        Vec3::new(1.0, -t, 0.0).normalized(),
        Vec3::new(0.0, -1.0, t).normalized(),
        Vec3::new(0.0, 1.0, t).normalized(),
        Vec3::new(0.0, -1.0, -t).normalized(),
        Vec3::new(0.0, 1.0, -t).normalized(),
        Vec3::new(t, 0.0, -1.0).normalized(),
        Vec3::new(t, 0.0, 1.0).normalized(),
        Vec3::new(-t, 0.0, -1.0).normalized(),
        Vec3::new(-t, 0.0, 1.0).normalized(),
    ];
    let mut faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions {
        let mut midpoints: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next_faces = Vec::with_capacity(faces.len() * 4);
        let mut get_mid = |a: usize, b: usize, vs: &mut Vec<Vec3>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoints.get(&key) {
                return idx;
            }
            let mid = (vs[a] + vs[b]).normalized();
            let idx = vs.len();
            vs.push(mid);
            midpoints.insert(key, idx);
            idx
        };
        for [a, b, c] in faces {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_faces.push([a, ab, ca]);
            next_faces.push([b, bc, ab]);
            next_faces.push([c, ca, bc]);
            next_faces.push([ab, bc, ca]);
        }
        faces = next_faces;
    }

    let scaled: Vec<Vec3> = verts.into_iter().map(|v| v * radius).collect();
    let tagged: Vec<([usize; 3], usize)> = faces.into_iter().map(|f| (f, 0)).collect();
    let mut mesh = Mesh::from_raw(scaled, tagged, vec!["Sphere".into()])?;
    mesh.ensure_outward_normals();
    Ok(mesh)
}

pub fn load_obj_mesh(path: &Path, unit_scale: f64) -> Result<Mesh, CoreError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut material_names: Vec<String> = vec!["Default".into()];
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    mat_map.insert("Default".into(), 0);
    let mut current_mat = 0usize;

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f64 = parts
                    .next()
                    .ok_or_else(|| CoreError::MeshParse("Missing OBJ x".into()))?
                    .parse()
                    .map_err(|_| CoreError::MeshParse("Invalid OBJ x".into()))?;
                let y: f64 = parts
                    .next()
                    .ok_or_else(|| CoreError::MeshParse("Missing OBJ y".into()))?
                    .parse()
                    .map_err(|_| CoreError::MeshParse("Invalid OBJ y".into()))?;
                let z: f64 = parts
                    .next()
                    .ok_or_else(|| CoreError::MeshParse("Missing OBJ z".into()))?
                    .parse()
                    .map_err(|_| CoreError::MeshParse("Invalid OBJ z".into()))?;
                vertices.push(Vec3::new(x * unit_scale, y * unit_scale, z * unit_scale));
            }
            Some("usemtl") => {
                let name = trimmed["usemtl".len()..].trim().to_string();
                if !name.is_empty() {
                    current_mat = match mat_map.get(&name) {
                        Some(&id) => id,
                        None => {
                            let id = material_names.len();
                            material_names.push(name.clone());
                            mat_map.insert(name, id);
                            id
                        }
                    };
                }
            }
            Some("f") => {
                let mut indices = Vec::new();
                for token in parts {
                    let v_str = token.split('/').next().unwrap_or("");
                    let raw: isize = v_str.parse().map_err(|_| {
                        CoreError::MeshParse(format!("Invalid OBJ face index: {token}"))
                    })?;
                    let idx = if raw > 0 {
                        (raw - 1) as usize
                    } else {
                        (vertices.len() as isize + raw) as usize
                    };
                    indices.push(idx);
                }
                if indices.len() < 3 {
                    return Err(CoreError::MeshParse("OBJ face has < 3 vertices".into()));
                }
                for k in 1..(indices.len() - 1) {
                    faces.push(([indices[0], indices[k], indices[k + 1]], current_mat));
                }
            }
            _ => {}
        }
    }

    Mesh::from_raw(vertices, faces, material_names)
}

#[derive(Debug, Clone, Copy)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(s: &str) -> Result<Self, CoreError> {
        match s {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            _ => Err(CoreError::MeshParse(format!("Unsupported PLY type: {s}"))),
        }
    }

    fn read_le_f64<R: Read>(self, r: &mut R) -> Result<f64, CoreError> {
        let mut buf = [0u8; 8];
        Ok(match self {
            Self::I8 => {
                r.read_exact(&mut buf[..1])?;
                (buf[0] as i8) as f64
            }
            Self::U8 => {
                r.read_exact(&mut buf[..1])?;
                buf[0] as f64
            }
            Self::I16 => {
                r.read_exact(&mut buf[..2])?;
                i16::from_le_bytes(buf[..2].try_into().unwrap()) as f64
            }
            Self::U16 => {
                r.read_exact(&mut buf[..2])?;
                u16::from_le_bytes(buf[..2].try_into().unwrap()) as f64
            }
            Self::I32 => {
                r.read_exact(&mut buf[..4])?;
                i32::from_le_bytes(buf[..4].try_into().unwrap()) as f64
            }
            Self::U32 => {
                r.read_exact(&mut buf[..4])?;
                u32::from_le_bytes(buf[..4].try_into().unwrap()) as f64
            }
            Self::F32 => {
                r.read_exact(&mut buf[..4])?;
                f32::from_le_bytes(buf[..4].try_into().unwrap()) as f64
            }
            Self::F64 => {
                r.read_exact(&mut buf[..8])?;
                f64::from_le_bytes(buf)
            }
        })
    }

    fn read_le_usize<R: Read>(self, r: &mut R) -> Result<usize, CoreError> {
        let v = self.read_le_f64(r)?;
        Ok(v as usize)
    }

    fn byte_len(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
enum PlyProp {
    Scalar {
        name: String,
        ty: PlyType,
    },
    List {
        name: String,
        count_ty: PlyType,
        item_ty: PlyType,
    },
}

#[derive(Debug, Clone)]
struct PlyElement {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

pub fn load_ply_mesh(path: &Path, unit_scale: f64) -> Result<Mesh, CoreError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut is_binary_le = false;
    let mut is_ascii = false;
    let mut elements: Vec<PlyElement> = Vec::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(CoreError::MeshParse("Unexpected EOF in PLY header".into()));
        }
        let trimmed = line.trim();
        if trimmed == "end_header" {
            break;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.is_empty() || toks[0] == "comment" || toks[0] == "ply" {
            continue;
        }
        match toks[0] {
            "format" => {
                if toks.len() < 2 {
                    return Err(CoreError::MeshParse("Malformed PLY format".into()));
                }
                match toks[1] {
                    "ascii" => is_ascii = true,
                    "binary_little_endian" => is_binary_le = true,
                    other => {
                        return Err(CoreError::MeshParse(format!(
                            "Unsupported PLY format: {other}"
                        )))
                    }
                }
            }
            "element" => {
                if toks.len() < 3 {
                    return Err(CoreError::MeshParse("Malformed PLY element".into()));
                }
                let count: usize = toks[2]
                    .parse()
                    .map_err(|_| CoreError::MeshParse("Invalid PLY count".into()))?;
                elements.push(PlyElement {
                    name: toks[1].to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            "property" => {
                let elem = elements
                    .last_mut()
                    .ok_or_else(|| CoreError::MeshParse("PLY property outside element".into()))?;
                if toks.len() >= 5 && toks[1] == "list" {
                    elem.props.push(PlyProp::List {
                        count_ty: PlyType::parse(toks[2])?,
                        item_ty: PlyType::parse(toks[3])?,
                        name: toks[4].to_string(),
                    });
                } else if toks.len() >= 3 {
                    elem.props.push(PlyProp::Scalar {
                        ty: PlyType::parse(toks[1])?,
                        name: toks[2].to_string(),
                    });
                }
            }
            _ => {}
        }
    }

    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut max_mat = 0usize;

    if is_ascii {
        for elem in &elements {
            for _ in 0..elem.count {
                line.clear();
                reader.read_line(&mut line)?;
                let toks: Vec<&str> = line.split_whitespace().collect();
                let mut cursor = 0usize;
                if elem.name == "vertex" {
                    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
                    for prop in &elem.props {
                        match prop {
                            PlyProp::Scalar { name, .. } => {
                                let v: f64 = toks[cursor].parse().map_err(|_| {
                                    CoreError::MeshParse("Invalid PLY float".into())
                                })?;
                                cursor += 1;
                                match name.as_str() {
                                    "x" => x = v,
                                    "y" => y = v,
                                    "z" => z = v,
                                    _ => {}
                                }
                            }
                            PlyProp::List { .. } => {
                                let c: usize = toks[cursor].parse().unwrap_or(0);
                                cursor += 1 + c;
                            }
                        }
                    }
                    vertices.push(Vec3::new(x * unit_scale, y * unit_scale, z * unit_scale));
                } else if elem.name == "face" {
                    let mut poly = Vec::new();
                    let mut mat_id = 0usize;
                    for prop in &elem.props {
                        match prop {
                            PlyProp::List { name, .. } => {
                                let c: usize = toks[cursor].parse().map_err(|_| {
                                    CoreError::MeshParse("Invalid PLY list len".into())
                                })?;
                                cursor += 1;
                                if name == "vertex_indices" || name == "vertex_index" {
                                    for _ in 0..c {
                                        let idx: usize = toks[cursor].parse().map_err(|_| {
                                            CoreError::MeshParse("Invalid PLY index".into())
                                        })?;
                                        poly.push(idx);
                                        cursor += 1;
                                    }
                                } else {
                                    cursor += c;
                                }
                            }
                            PlyProp::Scalar { name, .. } => {
                                if name == "material_index" || name == "group" {
                                    mat_id = toks[cursor].parse().unwrap_or(0);
                                }
                                cursor += 1;
                            }
                        }
                    }
                    max_mat = max_mat.max(mat_id);
                    for k in 1..poly.len().saturating_sub(1) {
                        faces.push(([poly[0], poly[k], poly[k + 1]], mat_id));
                    }
                }
            }
        }
    } else if is_binary_le {
        let mut skip_buf = vec![0u8; 64];
        for elem in &elements {
            for _ in 0..elem.count {
                if elem.name == "vertex" {
                    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
                    for prop in &elem.props {
                        match prop {
                            PlyProp::Scalar { name, ty } => {
                                let v = ty.read_le_f64(&mut reader)?;
                                match name.as_str() {
                                    "x" => x = v,
                                    "y" => y = v,
                                    "z" => z = v,
                                    _ => {}
                                }
                            }
                            PlyProp::List {
                                count_ty, item_ty, ..
                            } => {
                                let c = count_ty.read_le_usize(&mut reader)?;
                                let bytes = c * item_ty.byte_len();
                                if skip_buf.len() < bytes {
                                    skip_buf.resize(bytes, 0);
                                }
                                reader.read_exact(&mut skip_buf[..bytes])?;
                            }
                        }
                    }
                    vertices.push(Vec3::new(x * unit_scale, y * unit_scale, z * unit_scale));
                } else if elem.name == "face" {
                    let mut poly = Vec::new();
                    let mut mat_id = 0usize;
                    for prop in &elem.props {
                        match prop {
                            PlyProp::List {
                                name,
                                count_ty,
                                item_ty,
                            } => {
                                let c = count_ty.read_le_usize(&mut reader)?;
                                if name == "vertex_indices" || name == "vertex_index" {
                                    for _ in 0..c {
                                        poly.push(item_ty.read_le_usize(&mut reader)?);
                                    }
                                } else {
                                    let bytes = c * item_ty.byte_len();
                                    if skip_buf.len() < bytes {
                                        skip_buf.resize(bytes, 0);
                                    }
                                    reader.read_exact(&mut skip_buf[..bytes])?;
                                }
                            }
                            PlyProp::Scalar { name, ty } => {
                                let v = ty.read_le_usize(&mut reader)?;
                                if name == "material_index" || name == "group" {
                                    mat_id = v;
                                }
                            }
                        }
                    }
                    max_mat = max_mat.max(mat_id);
                    for k in 1..poly.len().saturating_sub(1) {
                        faces.push(([poly[0], poly[k], poly[k + 1]], mat_id));
                    }
                } else {
                    for prop in &elem.props {
                        match prop {
                            PlyProp::Scalar { ty, .. } => {
                                let b = ty.byte_len();
                                reader.read_exact(&mut skip_buf[..b])?;
                            }
                            PlyProp::List {
                                count_ty, item_ty, ..
                            } => {
                                let c = count_ty.read_le_usize(&mut reader)?;
                                let b = c * item_ty.byte_len();
                                if skip_buf.len() < b {
                                    skip_buf.resize(b, 0);
                                }
                                reader.read_exact(&mut skip_buf[..b])?;
                            }
                        }
                    }
                }
            }
        }
    } else {
        return Err(CoreError::MeshParse("Missing PLY format line".into()));
    }

    let mat_names = (0..=max_mat).map(|i| format!("Material_{i}")).collect();
    Mesh::from_raw(vertices, faces, mat_names)
}

pub fn load_stl_mesh(path: &Path, unit_scale: f64) -> Result<Mesh, CoreError> {
    let bytes = std::fs::read(path)?;
    let mut raw_tris: Vec<[Vec3; 3]> = Vec::new();

    let is_binary = bytes.len() >= 84 && {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        84 + count * 50 == bytes.len()
    };

    if is_binary {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        raw_tris.reserve(count);
        for i in 0..count {
            let base = 84 + i * 50 + 12;
            let read_v = |off: usize| -> Vec3 {
                let x = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as f64;
                let y = f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as f64;
                let z = f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as f64;
                Vec3::new(x * unit_scale, y * unit_scale, z * unit_scale)
            };
            raw_tris.push([read_v(base), read_v(base + 12), read_v(base + 24)]);
        }
    } else {
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| CoreError::MeshParse("Invalid STL encoding".into()))?;
        let mut verts_in_face = Vec::with_capacity(3);
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("vertex") {
                let cols: Vec<&str> = rest.split_whitespace().collect();
                if cols.len() >= 3 {
                    let x: f64 = cols[0]
                        .parse()
                        .map_err(|_| CoreError::MeshParse("Invalid STL vertex x".into()))?;
                    let y: f64 = cols[1]
                        .parse()
                        .map_err(|_| CoreError::MeshParse("Invalid STL vertex y".into()))?;
                    let z: f64 = cols[2]
                        .parse()
                        .map_err(|_| CoreError::MeshParse("Invalid STL vertex z".into()))?;
                    verts_in_face.push(Vec3::new(x * unit_scale, y * unit_scale, z * unit_scale));
                    if verts_in_face.len() == 3 {
                        raw_tris.push([verts_in_face[0], verts_in_face[1], verts_in_face[2]]);
                        verts_in_face.clear();
                    }
                }
            }
        }
    }

    let mut vertices = Vec::with_capacity(raw_tris.len() / 2);
    let mut faces = Vec::with_capacity(raw_tris.len());
    let mut vert_map: HashMap<[u64; 3], usize> = HashMap::with_capacity(raw_tris.len());

    let mut intern = |v: Vec3| -> usize {
        let key = [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        *vert_map.entry(key).or_insert_with(|| {
            let idx = vertices.len();
            vertices.push(v);
            idx
        })
    };

    for [v0, v1, v2] in raw_tris {
        let i0 = intern(v0);
        let i1 = intern(v1);
        let i2 = intern(v2);
        faces.push(([i0, i1, i2], 0usize));
    }

    Mesh::from_raw(vertices, faces, vec!["Reference".into()])
}

pub fn load_mesh2hrtf_surface(nodes_path: &Path, elements_path: &Path) -> Result<Mesh, CoreError> {
    let mut vertices = Vec::new();
    let mut id_map: HashMap<usize, usize> = HashMap::new();
    {
        let file = File::open(nodes_path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();
        let header = lines
            .next()
            .ok_or_else(|| CoreError::MeshParse("Empty Nodes.txt".into()))??;
        let count: usize = header
            .trim()
            .parse()
            .map_err(|_| CoreError::MeshParse(format!("Invalid Nodes.txt header: {header}")))?;
        vertices.reserve(count);
        for line in lines {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < 4 {
                return Err(CoreError::MeshParse(format!(
                    "Invalid node line: {trimmed}"
                )));
            }
            let ext_id: usize = cols[0]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid node id".into()))?;
            let x: f64 = cols[1]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid node x".into()))?;
            let y: f64 = cols[2]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid node y".into()))?;
            let z: f64 = cols[3]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid node z".into()))?;
            let idx = vertices.len();
            id_map.insert(ext_id, idx);
            vertices.push(Vec3::new(x, y, z));
        }
    }

    let mut faces = Vec::new();
    {
        let file = File::open(elements_path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();
        let header = lines
            .next()
            .ok_or_else(|| CoreError::MeshParse("Empty Elements.txt".into()))??;
        let count: usize = header
            .trim()
            .parse()
            .map_err(|_| CoreError::MeshParse(format!("Invalid Elements.txt header: {header}")))?;
        faces.reserve(count);
        for line in lines {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < 4 {
                return Err(CoreError::MeshParse(format!(
                    "Invalid element line: {trimmed}"
                )));
            }
            let n0: usize = cols[1]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid element n0".into()))?;
            let n1: usize = cols[2]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid element n1".into()))?;
            let n2: usize = cols[3]
                .parse()
                .map_err(|_| CoreError::MeshParse("Invalid element n2".into()))?;
            let v0 = *id_map
                .get(&n0)
                .ok_or_else(|| CoreError::MeshParse(format!("Unknown node id {n0}")))?;
            let v1 = *id_map
                .get(&n1)
                .ok_or_else(|| CoreError::MeshParse(format!("Unknown node id {n1}")))?;
            let v2 = *id_map
                .get(&n2)
                .ok_or_else(|| CoreError::MeshParse(format!("Unknown node id {n2}")))?;
            faces.push(([v0, v1, v2], 0));
        }
    }

    Mesh::from_raw(vertices, faces, vec!["Reference".into()])
}

pub fn load_material_csv(path: &Path) -> Result<MaterialCurve, CoreError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut kind = None;
    let mut frequencies = Vec::new();
    let mut values = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if kind.is_none() {
            kind = Some(match trimmed.to_uppercase().as_str() {
                "ADMI" => MaterialKind::Admittance,
                "PRES" => MaterialKind::Pressure,
                "VELO" => MaterialKind::Velocity,
                other => {
                    return Err(CoreError::InvalidConfig(format!(
                        "Unknown material type '{other}' in {}",
                        path.display()
                    )))
                }
            });
            continue;
        }
        let cols: Vec<&str> = trimmed
            .split([',', ';', ' ', '\t'])
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() < 3 {
            continue;
        }
        let f: f64 = cols[0]
            .parse()
            .map_err(|_| CoreError::InvalidConfig(format!("Invalid frequency: {}", cols[0])))?;
        let re: f64 = cols[1]
            .parse()
            .map_err(|_| CoreError::InvalidConfig(format!("Invalid real part: {}", cols[1])))?;
        let im: f64 = cols[2]
            .parse()
            .map_err(|_| CoreError::InvalidConfig(format!("Invalid imag part: {}", cols[2])))?;
        frequencies.push(f);
        values.push(Complex64::new(re, im));
    }

    let kind = kind.ok_or_else(|| {
        CoreError::InvalidConfig(format!(
            "Material file {} missing type keyword",
            path.display()
        ))
    })?;

    Ok(MaterialCurve {
        kind,
        frequencies,
        values,
    })
}

#[derive(Debug, Deserialize)]
struct M2hMaterialEntry {
    is_used: bool,
    index_start: usize,
    index_end: usize,
    path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct M2hParametersJson {
    #[serde(rename = "projectTitle")]
    project_title: Option<String>,
    #[serde(rename = "speedOfSound")]
    speed_of_sound: f64,
    #[serde(rename = "densityOfMedium")]
    density_of_medium: f64,
    #[serde(rename = "evaluationGrids")]
    evaluation_grids: Vec<String>,
    materials: Option<HashMap<String, M2hMaterialEntry>>,
    #[serde(rename = "sourceType")]
    source_type: String,
    #[serde(rename = "sourceCenter")]
    source_center: Option<Vec<[f64; 3]>>,
    #[serde(rename = "sourceArea")]
    source_area: Option<Vec<f64>>,
    reference: Option<bool>,
    #[serde(rename = "computeHRIRs")]
    compute_hrirs: Option<bool>,
    frequencies: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Mesh2HrtfProject {
    pub title: String,
    pub mesh: Mesh,
    pub eval_grids: Vec<EvalGrid>,
    pub medium: AcousticMedium,
    pub frequencies: Vec<f64>,
    pub source_type: String,
    pub sources: Vec<SourceSpec>,
    pub material_curves: Vec<(usize, usize, MaterialCurve)>,
    pub reference: bool,
    pub compute_hrirs: bool,
}

pub fn load_mesh2hrtf_project(project_dir: &Path) -> Result<Mesh2HrtfProject, CoreError> {
    let params_path = project_dir.join("parameters.json");
    let params_str = std::fs::read_to_string(&params_path)?;
    let params: M2hParametersJson = serde_json::from_str(&params_str)?;

    let obj_dir = project_dir.join("ObjectMeshes").join("Reference");
    let mut mesh =
        load_mesh2hrtf_surface(&obj_dir.join("Nodes.txt"), &obj_dir.join("Elements.txt"))?;

    let mut eval_grids = Vec::with_capacity(params.evaluation_grids.len());
    for gname in &params.evaluation_grids {
        let gpath = project_dir.join("EvaluationGrids").join(gname);
        eval_grids.push(load_mesh2hrtf_eval_grid(&gpath, Some(gname.clone()))?);
    }

    let mut sources = Vec::new();
    let mut material_curves = Vec::new();
    let mut mat_names = Vec::new();

    if let Some(ref mats) = params.materials {
        let mut sorted: Vec<(&String, &M2hMaterialEntry)> = mats.iter().collect();
        sorted.sort_by_key(|(_, entry)| entry.index_start);
        for (name, entry) in sorted {
            if !entry.is_used {
                continue;
            }
            let mat_id = mat_names.len();
            mat_names.push(name.clone());
            for idx in entry.index_start..=entry.index_end.min(mesh.elements.len() - 1) {
                mesh.elements[idx].material_id = mat_id;
            }
            if let Some(ref p) = entry.path {
                let path_obj = Path::new(p);
                if path_obj.is_file() {
                    let curve = load_material_csv(path_obj)?;
                    material_curves.push((entry.index_start, entry.index_end, curve));
                }
            }
        }
        if !mat_names.is_empty() {
            mesh.material_names = mat_names;
        }

        let ear_names: Vec<&str> = match params.source_type.as_str() {
            "Both ears" => vec!["Left ear", "Right ear"],
            "Left ear" => vec!["Left ear"],
            "Right ear" => vec!["Right ear"],
            _ => Vec::new(),
        };
        for (slot, ear_name) in ear_names.iter().enumerate() {
            if let Some(entry) = mats.get(*ear_name) {
                let elem_ids: Vec<usize> = (entry.index_start..=entry.index_end).collect();
                let mut spec =
                    mesh.source_spec_from_elements(*ear_name, elem_ids, Complex64::new(0.1, 0.0))?;
                if let Some(ref centers) = params.source_center {
                    if let Some(&c) = centers.get(slot) {
                        spec.center = Vec3::new(c[0], c[1], c[2]);
                    }
                }
                if let Some(ref areas) = params.source_area {
                    if let Some(&a) = areas.get(slot) {
                        spec.area = a;
                    }
                }
                sources.push(spec);
            }
        }
    }

    Ok(Mesh2HrtfProject {
        title: params.project_title.unwrap_or_else(|| "HRTF".into()),
        mesh,
        eval_grids,
        medium: AcousticMedium {
            speed_of_sound: params.speed_of_sound,
            density: params.density_of_medium,
        },
        frequencies: params.frequencies,
        source_type: params.source_type,
        sources,
        material_curves,
        reference: params.reference.unwrap_or(true),
        compute_hrirs: params.compute_hrirs.unwrap_or(false),
    })
}

pub fn load_numcalc_pevalgrid(path: &Path) -> Result<Vec<Complex64>, CoreError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut values = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 3 || cols[0].starts_with("Mesh") {
            continue;
        }
        if let (Ok(_idx), Ok(re), Ok(im)) = (
            cols[0].parse::<usize>(),
            cols[1].parse::<f64>(),
            cols[2].parse::<f64>(),
        ) {
            values.push(Complex64::new(re, im));
        }
    }
    Ok(values)
}
