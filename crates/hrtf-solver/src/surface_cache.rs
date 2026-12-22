use crate::solver::{SimulationProblem, SolverError};
use hrtf_core::types::{MaterialKind, Mesh};
use hrtf_gpu::PrecisionMode;
use num_complex::Complex64;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"GHRTSURF";
const FORMAT_VERSION: u32 = 1;
const DTYPE_F32: u32 = 0;
const DTYPE_F64: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceDtype {
    F32,
    F64,
}

impl SurfaceDtype {
    pub fn from_precision(precision: PrecisionMode) -> Self {
        match precision {
            PrecisionMode::Mixed => Self::F32,
            PrecisionMode::Fp64 => Self::F64,
        }
    }
}

/// Cached BEM surface solution vectors in original (un-permuted) mesh element order.
///
/// Layout of `solutions`: row-major `[f_idx][r_idx][elem_idx]` of length
/// `frequencies.len() * num_rhs * n_elem`.
#[derive(Debug, Clone)]
pub struct SurfaceCache {
    pub dtype: SurfaceDtype,
    pub n_elem: usize,
    pub num_rhs: usize,
    pub frequencies: Vec<f64>,
    pub speed_of_sound: f64,
    pub density: f64,
    pub mesh_hash: u64,
    pub problem_hash: u64,
    pub solutions: Vec<Complex64>,
}

struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        // Normalize -0.0 to +0.0 so hashing is deterministic.
        let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
        self.write_u64(bits);
    }

    #[inline]
    fn finish(self) -> u64 {
        self.0
    }
}

pub fn hash_mesh(mesh: &Mesh) -> u64 {
    let mut h = Fnv1a::new();
    h.write_u64(mesh.elements.len() as u64);
    for el in &mesh.elements {
        for v in el.vertices {
            h.write_f64(v.x);
            h.write_f64(v.y);
            h.write_f64(v.z);
        }
    }
    h.finish()
}

pub fn hash_problem_bcs(problem: &SimulationProblem) -> u64 {
    let mut h = Fnv1a::new();
    h.write_u64(problem.sources.len() as u64);
    for src in &problem.sources {
        h.write_u64(src.element_indices.len() as u64);
        for &idx in &src.element_indices {
            h.write_u64(idx as u64);
        }
        h.write_f64(src.velocity.re);
        h.write_f64(src.velocity.im);
    }
    h.write_u64(problem.material_curves.len() as u64);
    for (start, end, curve) in &problem.material_curves {
        h.write_u64(*start as u64);
        h.write_u64(*end as u64);
        let kind_tag = match curve.kind {
            MaterialKind::Admittance => 0u64,
            MaterialKind::Pressure => 1u64,
            MaterialKind::Velocity => 2u64,
        };
        h.write_u64(kind_tag);
        h.write_u64(curve.frequencies.len() as u64);
        for &f in &curve.frequencies {
            h.write_f64(f);
        }
        h.write_u64(curve.values.len() as u64);
        for &v in &curve.values {
            h.write_f64(v.re);
            h.write_f64(v.im);
        }
    }
    h.write_u64(problem.incident.plane_waves.len() as u64);
    for pw in &problem.incident.plane_waves {
        h.write_f64(pw.direction.x);
        h.write_f64(pw.direction.y);
        h.write_f64(pw.direction.z);
        h.write_f64(pw.amplitude.re);
        h.write_f64(pw.amplitude.im);
    }
    h.write_u64(problem.incident.point_sources.len() as u64);
    for ps in &problem.incident.point_sources {
        h.write_f64(ps.position.x);
        h.write_f64(ps.position.y);
        h.write_f64(ps.position.z);
        h.write_f64(ps.amplitude.re);
        h.write_f64(ps.amplitude.im);
    }
    h.finish()
}

impl SurfaceCache {
    pub fn new_empty(problem: &SimulationProblem, dtype: SurfaceDtype) -> Self {
        let n_elem = problem.mesh.elements.len();
        let num_rhs = problem.sources.len().max(1);
        let n_freq = problem.frequencies.len();
        Self {
            dtype,
            n_elem,
            num_rhs,
            frequencies: problem.frequencies.clone(),
            speed_of_sound: problem.medium.speed_of_sound,
            density: problem.medium.density,
            mesh_hash: hash_mesh(&problem.mesh),
            problem_hash: hash_problem_bcs(problem),
            solutions: vec![Complex64::new(0.0, 0.0); n_freq * num_rhs * n_elem],
        }
    }

    #[inline]
    pub fn solution_slice(&self, f_idx: usize, r_idx: usize) -> &[Complex64] {
        let base = (f_idx * self.num_rhs + r_idx) * self.n_elem;
        &self.solutions[base..base + self.n_elem]
    }

    #[inline]
    pub fn solution_slice_mut(&mut self, f_idx: usize, r_idx: usize) -> &mut [Complex64] {
        let base = (f_idx * self.num_rhs + r_idx) * self.n_elem;
        &mut self.solutions[base..base + self.n_elem]
    }

    /// Validate that this cache matches `problem` (mesh, BCs, medium) and return
    /// the cached frequency index corresponding to each frequency in `problem.frequencies`.
    pub fn match_problem(&self, problem: &SimulationProblem) -> Result<Vec<usize>, String> {
        let n_elem = problem.mesh.elements.len();
        if self.n_elem != n_elem {
            return Err(format!(
                "element count mismatch: cache has {}, mesh has {}",
                self.n_elem, n_elem
            ));
        }
        let num_rhs = problem.sources.len().max(1);
        if self.num_rhs != num_rhs {
            return Err(format!(
                "source count mismatch: cache has {}, problem has {}",
                self.num_rhs, num_rhs
            ));
        }
        let mhash = hash_mesh(&problem.mesh);
        if self.mesh_hash != mhash {
            return Err(format!(
                "mesh geometry hash mismatch (cache={:#018x}, current={:#018x})",
                self.mesh_hash, mhash
            ));
        }
        let phash = hash_problem_bcs(problem);
        if self.problem_hash != phash {
            return Err(format!(
                "source/boundary-condition hash mismatch (cache={:#018x}, current={:#018x})",
                self.problem_hash, phash
            ));
        }
        if (self.speed_of_sound - problem.medium.speed_of_sound).abs() > 1e-6 {
            return Err(format!(
                "speed_of_sound mismatch: cache has {}, problem has {}",
                self.speed_of_sound, problem.medium.speed_of_sound
            ));
        }
        if (self.density - problem.medium.density).abs() > 1e-6 {
            return Err(format!(
                "density mismatch: cache has {}, problem has {}",
                self.density, problem.medium.density
            ));
        }

        let mut freq_map = Vec::with_capacity(problem.frequencies.len());
        for &f in &problem.frequencies {
            let found = self
                .frequencies
                .iter()
                .position(|&cf| (cf - f).abs() <= 1e-3);
            match found {
                Some(idx) => freq_map.push(idx),
                None => {
                    return Err(format!(
                        "requested frequency {f:.3} Hz not present in cache ({} cached freqs)",
                        self.frequencies.len()
                    ));
                }
            }
        }
        Ok(freq_map)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<u64, SolverError> {
        let expected = self.frequencies.len() * self.num_rhs * self.n_elem;
        if self.solutions.len() != expected {
            return Err(SolverError::InvalidInput(format!(
                "SurfaceCache length {} != expected {}",
                self.solutions.len(),
                expected
            )));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    SolverError::Io(format!("Failed to create {}: {e}", parent.display()))
                })?;
            }
        }

        let tmp_path = path.with_extension(format!("ghs.tmp.{}", std::process::id()));
        let write_res = (|| -> std::io::Result<u64> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(1 << 20, file);

            w.write_all(MAGIC)?;
            w.write_all(&FORMAT_VERSION.to_le_bytes())?;
            let dtype_code = match self.dtype {
                SurfaceDtype::F32 => DTYPE_F32,
                SurfaceDtype::F64 => DTYPE_F64,
            };
            w.write_all(&dtype_code.to_le_bytes())?;
            w.write_all(&(self.n_elem as u64).to_le_bytes())?;
            w.write_all(&(self.num_rhs as u64).to_le_bytes())?;
            w.write_all(&(self.frequencies.len() as u64).to_le_bytes())?;
            w.write_all(&self.mesh_hash.to_le_bytes())?;
            w.write_all(&self.problem_hash.to_le_bytes())?;
            w.write_all(&self.speed_of_sound.to_le_bytes())?;
            w.write_all(&self.density.to_le_bytes())?;

            for &f in &self.frequencies {
                w.write_all(&f.to_le_bytes())?;
            }

            match self.dtype {
                SurfaceDtype::F32 => {
                    let mut chunk = Vec::<u8>::with_capacity(65536 * 8);
                    for slice in self.solutions.chunks(65536) {
                        chunk.clear();
                        for c in slice {
                            chunk.extend_from_slice(&(c.re as f32).to_le_bytes());
                            chunk.extend_from_slice(&(c.im as f32).to_le_bytes());
                        }
                        w.write_all(&chunk)?;
                    }
                }
                SurfaceDtype::F64 => {
                    let mut chunk = Vec::<u8>::with_capacity(32768 * 16);
                    for slice in self.solutions.chunks(32768) {
                        chunk.clear();
                        for c in slice {
                            chunk.extend_from_slice(&c.re.to_le_bytes());
                            chunk.extend_from_slice(&c.im.to_le_bytes());
                        }
                        w.write_all(&chunk)?;
                    }
                }
            }
            w.flush()?;
            let bytes = w.get_ref().metadata()?.len();
            Ok(bytes)
        })();

        match write_res {
            Ok(bytes) => {
                fs::rename(&tmp_path, path).map_err(|e| {
                    let _ = fs::remove_file(&tmp_path);
                    SolverError::Io(format!("Failed to finalize {}: {e}", path.display()))
                })?;
                Ok(bytes)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(SolverError::Io(format!(
                    "Failed to write surface cache {}: {e}",
                    path.display()
                )))
            }
        }
    }

    pub fn load_from_path(path: &Path) -> Result<Self, SolverError> {
        let file = File::open(path)
            .map_err(|e| SolverError::Io(format!("Failed to open {}: {e}", path.display())))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let read_exact_err = |e: std::io::Error| {
            SolverError::Io(format!("Failed reading surface cache {}: {e}", path.display()))
        };

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(read_exact_err)?;
        if &magic != MAGIC {
            return Err(SolverError::InvalidInput(format!(
                "{} is not a valid gpu-hrtf surface cache (bad magic)",
                path.display()
            )));
        }

        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];

        r.read_exact(&mut b4).map_err(read_exact_err)?;
        let version = u32::from_le_bytes(b4);
        if version != FORMAT_VERSION {
            return Err(SolverError::InvalidInput(format!(
                "Unsupported surface cache version {version} in {}",
                path.display()
            )));
        }

        r.read_exact(&mut b4).map_err(read_exact_err)?;
        let dtype = match u32::from_le_bytes(b4) {
            DTYPE_F32 => SurfaceDtype::F32,
            DTYPE_F64 => SurfaceDtype::F64,
            other => {
                return Err(SolverError::InvalidInput(format!(
                    "Unknown surface cache dtype {other} in {}",
                    path.display()
                )));
            }
        };

        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let n_elem = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let num_rhs = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let n_freq = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let mesh_hash = u64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let problem_hash = u64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let speed_of_sound = f64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(read_exact_err)?;
        let density = f64::from_le_bytes(b8);

        let mut frequencies = Vec::with_capacity(n_freq);
        for _ in 0..n_freq {
            r.read_exact(&mut b8).map_err(read_exact_err)?;
            frequencies.push(f64::from_le_bytes(b8));
        }

        let total = n_freq
            .checked_mul(num_rhs)
            .and_then(|v| v.checked_mul(n_elem))
            .ok_or_else(|| SolverError::InvalidInput("Surface cache dimensions overflow".into()))?;
        let mut solutions = Vec::with_capacity(total);

        match dtype {
            SurfaceDtype::F32 => {
                let mut raw = vec![0u8; total * 8];
                r.read_exact(&mut raw).map_err(read_exact_err)?;
                for pair in raw.chunks_exact(8) {
                    let re = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]) as f64;
                    let im = f32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]) as f64;
                    solutions.push(Complex64::new(re, im));
                }
            }
            SurfaceDtype::F64 => {
                let mut raw = vec![0u8; total * 16];
                r.read_exact(&mut raw).map_err(read_exact_err)?;
                for pair in raw.chunks_exact(16) {
                    let re = f64::from_le_bytes(pair[0..8].try_into().unwrap());
                    let im = f64::from_le_bytes(pair[8..16].try_into().unwrap());
                    solutions.push(Complex64::new(re, im));
                }
            }
        }

        Ok(Self {
            dtype,
            n_elem,
            num_rhs,
            frequencies,
            speed_of_sound,
            density,
            mesh_hash,
            problem_hash,
            solutions,
        })
    }
}
