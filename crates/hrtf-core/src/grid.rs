use crate::types::{CoreError, EvalGrid, Vec3, PI};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn cartesian_to_sofa_spherical(p: Vec3) -> [f64; 3] {
    let r = p.norm();
    let elev = if r > 0.0 {
        90.0 - (p.z / r).clamp(-1.0, 1.0).acos().to_degrees()
    } else {
        0.0
    };
    let azim = p.y.atan2(p.x).rem_euclid(2.0 * PI).to_degrees();
    [azim, elev, r]
}

pub fn sofa_spherical_to_cartesian(azim_deg: f64, elev_deg: f64, radius: f64) -> Vec3 {
    let az = azim_deg.to_radians();
    let el = elev_deg.to_radians();
    let cos_el = el.cos();
    Vec3::new(
        radius * cos_el * az.cos(),
        radius * cos_el * az.sin(),
        radius * el.sin(),
    )
}

pub fn generate_fibonacci_sphere(num_points: usize, radius: f64) -> EvalGrid {
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / (num_points as f64);
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let phi = 2.0 * PI * (i as f64) / golden;
        points.push(Vec3::new(
            radius * r_xy * phi.cos(),
            radius * r_xy * phi.sin(),
            radius * z,
        ));
    }
    EvalGrid {
        name: format!("Fibonacci_{num_points}_r{radius}"),
        points,
    }
}

pub fn generate_icosphere(subdivisions: u32, radius: f64) -> EvalGrid {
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

    let points = verts.into_iter().map(|v| v * radius).collect();
    EvalGrid {
        name: format!("SphereICO_s{subdivisions}_r{radius}"),
        points,
    }
}

pub fn generate_horizontal_plane(num_points: usize, radius: f64) -> EvalGrid {
    let mut points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let az = 2.0 * PI * (i as f64) / (num_points as f64);
        points.push(Vec3::new(radius * az.cos(), radius * az.sin(), 0.0));
    }
    EvalGrid {
        name: format!("HorizontalPlane_{num_points}_r{radius}"),
        points,
    }
}

pub fn generate_median_plane(num_points: usize, radius: f64) -> EvalGrid {
    let mut points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let el = 2.0 * PI * (i as f64) / (num_points as f64);
        points.push(Vec3::new(radius * el.cos(), 0.0, radius * el.sin()));
    }
    EvalGrid {
        name: format!("MedianPlane_{num_points}_r{radius}"),
        points,
    }
}

pub fn generate_frontal_plane(num_points: usize, radius: f64) -> EvalGrid {
    let mut points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let ang = 2.0 * PI * (i as f64) / (num_points as f64);
        points.push(Vec3::new(0.0, radius * ang.cos(), radius * ang.sin()));
    }
    EvalGrid {
        name: format!("FrontalPlane_{num_points}_r{radius}"),
        points,
    }
}

pub fn load_mesh2hrtf_eval_grid(path: &Path, name: Option<String>) -> Result<EvalGrid, CoreError> {
    let nodes_path = if path.is_dir() {
        path.join("Nodes.txt")
    } else {
        path.to_path_buf()
    };
    let grid_name = name.unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("EvalGrid")
            .to_string()
    });

    let file = File::open(&nodes_path)?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or_else(|| CoreError::MeshParse("Empty Nodes.txt".into()))??;
    let count: usize = header
        .trim()
        .parse()
        .map_err(|_| CoreError::MeshParse(format!("Invalid node count: {header}")))?;

    let mut points = Vec::with_capacity(count);
    for line in lines {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 4 {
            return Err(CoreError::MeshParse(format!(
                "Malformed evaluation node line: {trimmed}"
            )));
        }
        let x: f64 = cols[1]
            .parse()
            .map_err(|_| CoreError::MeshParse(format!("Invalid x coord: {}", cols[1])))?;
        let y: f64 = cols[2]
            .parse()
            .map_err(|_| CoreError::MeshParse(format!("Invalid y coord: {}", cols[2])))?;
        let z: f64 = cols[3]
            .parse()
            .map_err(|_| CoreError::MeshParse(format!("Invalid z coord: {}", cols[3])))?;
        points.push(Vec3::new(x, y, z));
    }

    Ok(EvalGrid {
        name: grid_name,
        points,
    })
}

pub fn load_csv_eval_grid(path: &Path, spherical: bool) -> Result<EvalGrid, CoreError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut points = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed
            .split([',', ';', ' ', '\t'])
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(a) = parts[0].parse::<f64>() else {
            continue;
        };
        let Ok(b) = parts[1].parse::<f64>() else {
            continue;
        };
        let Ok(c) = parts[2].parse::<f64>() else {
            continue;
        };
        let pt = if spherical {
            sofa_spherical_to_cartesian(a, b, c)
        } else {
            Vec3::new(a, b, c)
        };
        points.push(pt);
    }
    if points.is_empty() {
        return Err(CoreError::InvalidConfig(format!(
            "No valid points found in {}",
            path.display()
        )));
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("CustomGrid")
        .to_string();
    Ok(EvalGrid { name, points })
}
