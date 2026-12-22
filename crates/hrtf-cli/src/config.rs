use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ManifestConfig {
    pub title: Option<String>,
    pub mesh: Option<PathBuf>,
    pub left_mesh: Option<PathBuf>,
    pub right_mesh: Option<PathBuf>,
    pub m2h_project: Option<PathBuf>,
    pub units: Option<String>,
    pub out_dir: Option<PathBuf>,

    pub left_ear: Option<EarConfig>,
    pub right_ear: Option<EarConfig>,

    pub f_min: Option<f64>,
    pub f_max: Option<f64>,
    pub f_step: Option<f64>,
    pub sample_rate: Option<f64>,
    pub fft_size: Option<usize>,

    pub grid: Option<String>,
    pub radius: Option<f64>,

    pub speed_of_sound: Option<f64>,
    pub density: Option<f64>,
    pub reference: Option<String>,
    pub compute_hrir: Option<bool>,
    pub causal_shift: Option<usize>,
    pub dtf: Option<String>,

    pub backend: Option<String>,
    pub precision: Option<String>,
    pub method: Option<String>,
    pub tolerance: Option<f64>,
    pub max_iters: Option<usize>,
    pub warm_start: Option<bool>,
    pub materials: Option<Vec<MaterialAssignment>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct EarConfig {
    pub material: Option<String>,
    pub pos: Option<[f64; 3]>,
    pub radius: Option<f64>,
    pub faces: Option<Vec<usize>>,
    pub velocity: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MaterialAssignment {
    pub material: String,
    pub curve_csv: PathBuf,
}

pub fn load_manifest(path: &Path) -> Result<ManifestConfig> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "toml" => toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML config {}", path.display())),
        "json" => serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse JSON config {}", path.display())),
        _ => bail!(
            "Unsupported config extension for {} (expected .toml or .json)",
            path.display()
        ),
    }
}

pub fn parse_vec3(s: &str) -> Result<[f64; 3]> {
    let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
    if parts.len() != 3 {
        bail!("Expected x,y,z coordinates, got '{s}'");
    }
    Ok([
        parts[0]
            .parse::<f64>()
            .with_context(|| format!("Invalid X in '{s}'"))?,
        parts[1]
            .parse::<f64>()
            .with_context(|| format!("Invalid Y in '{s}'"))?,
        parts[2]
            .parse::<f64>()
            .with_context(|| format!("Invalid Z in '{s}'"))?,
    ])
}

pub fn parse_usize_list(s: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for tok in s.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()) {
        if let Some((a, b)) = tok.split_once('-') {
            let start: usize = a.parse().with_context(|| format!("Invalid index '{a}'"))?;
            let end: usize = b.parse().with_context(|| format!("Invalid index '{b}'"))?;
            if end < start {
                bail!("Invalid face range '{tok}'");
            }
            out.extend(start..=end);
        } else {
            out.push(
                tok.parse()
                    .with_context(|| format!("Invalid face index '{tok}'"))?,
            );
        }
    }
    if out.is_empty() {
        bail!("Face index list is empty");
    }
    Ok(out)
}
