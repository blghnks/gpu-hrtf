use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Mul, Neg, Sub};
use thiserror::Error;

pub const PI: f64 = std::f64::consts::PI;
pub const FOUR_PI: f64 = 4.0 * PI;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Mesh parse error: {0}")]
    MeshParse(String),
    #[error("Invalid mesh: {0}")]
    InvalidMesh(String),
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let len = self.norm();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn as_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs * self
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AcousticMedium {
    pub speed_of_sound: f64,
    pub density: f64,
}

impl Default for AcousticMedium {
    fn default() -> Self {
        Self {
            speed_of_sound: 343.18,
            density: 1.1839,
        }
    }
}

impl AcousticMedium {
    #[inline]
    pub fn omega(&self, frequency: f64) -> f64 {
        2.0 * PI * frequency
    }

    #[inline]
    pub fn wavenumber(&self, frequency: f64) -> f64 {
        self.omega(frequency) / self.speed_of_sound
    }

    #[inline]
    pub fn pressure_factor(&self, frequency: f64) -> f64 {
        self.density * self.omega(frequency)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BoundaryCondition {
    Velocity(Complex64),
    Pressure(Complex64),
    Admittance {
        velocity: Complex64,
        normalized_admittance: Complex64,
    },
}

impl BoundaryCondition {
    pub const RIGID: Self = Self::Velocity(Complex64::new(0.0, 0.0));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialKind {
    Admittance,
    Pressure,
    Velocity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialCurve {
    pub kind: MaterialKind,
    pub frequencies: Vec<f64>,
    pub values: Vec<Complex64>,
}

impl MaterialCurve {
    pub fn evaluate(&self, frequency: f64) -> Complex64 {
        if self.frequencies.is_empty() {
            return Complex64::new(0.0, 0.0);
        }
        if frequency <= self.frequencies[0] {
            return self.values[0];
        }
        let last = self.frequencies.len() - 1;
        if frequency >= self.frequencies[last] {
            return self.values[last];
        }
        let idx = self.frequencies.partition_point(|&f| f <= frequency);
        let i0 = idx - 1;
        let i1 = idx;
        let f0 = self.frequencies[i0];
        let f1 = self.frequencies[i1];
        let t = (frequency - f0) / (f1 - f0);
        self.values[i0] + (self.values[i1] - self.values[i0]) * t
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PlaneWave {
    pub direction: Vec3,
    pub amplitude: Complex64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PointSource {
    pub position: Vec3,
    pub amplitude: Complex64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IncidentField {
    pub plane_waves: Vec<PlaneWave>,
    pub point_sources: Vec<PointSource>,
}

impl IncidentField {
    pub fn is_empty(&self) -> bool {
        self.plane_waves.is_empty() && self.point_sources.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct Triangle {
    pub indices: [usize; 3],
    pub vertices: [Vec3; 3],
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f64,
    pub jacobian: f64,
    pub material_id: usize,
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub elements: Vec<Triangle>,
    pub material_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct MeshStats {
    pub num_vertices: usize,
    pub num_elements: usize,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    pub diameter: f64,
    pub min_edge: f64,
    pub avg_edge: f64,
    pub max_edge: f64,
    pub avg_area: f64,
    pub signed_volume: f64,
    pub max_recommended_freq: f64,
}

#[derive(Debug, Clone)]
pub struct EvalGrid {
    pub name: String,
    pub points: Vec<Vec3>,
}

#[derive(Debug, Clone)]
pub struct SurfaceSolution {
    pub frequency: f64,
    pub potential: Vec<Complex64>,
    pub velocity: Vec<Complex64>,
}

#[derive(Debug, Clone)]
pub struct SourceSpec {
    pub name: String,
    pub element_indices: Vec<usize>,
    pub center: Vec3,
    pub area: f64,
    pub velocity: Complex64,
}
