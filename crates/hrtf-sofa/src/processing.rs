use hrtf_core::types::{AcousticMedium, Vec3, FOUR_PI, PI};
use num_complex::Complex64;
use rustfft::FftPlanner;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SofaError {
    #[error("NetCDF error: {0}")]
    NetCdf(#[from] netcdf::Error),
    #[error("Invalid SOFA data: {0}")]
    InvalidData(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceMode {
    Min,
    Mean,
    Max,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReferenceSource {
    VibratingEar { velocity: f64 },
    PointSource { amplitude: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtfPhase {
    Minimum,
    Linear,
    Zero,
}

#[derive(Debug, Clone)]
pub struct HrtfData {
    pub title: String,
    pub frequencies: Vec<f64>,
    pub source_positions_xyz: Vec<Vec3>,
    pub receiver_positions_xyz: Vec<Vec3>,
    /// Row-major layout [M][R][N] where M = eval positions, R = receivers/ears, N = frequencies.
    pub data: Vec<Complex64>,
}

impl HrtfData {
    pub fn num_measurements(&self) -> usize {
        self.source_positions_xyz.len()
    }

    pub fn num_receivers(&self) -> usize {
        self.receiver_positions_xyz.len()
    }

    pub fn num_frequencies(&self) -> usize {
        self.frequencies.len()
    }

    #[inline]
    pub fn idx(&self, m: usize, r: usize, n: usize) -> usize {
        (m * self.num_receivers() + r) * self.num_frequencies() + n
    }

    pub fn validate(&self) -> Result<(), SofaError> {
        let expected = self.num_measurements() * self.num_receivers() * self.num_frequencies();
        if self.data.len() != expected {
            return Err(SofaError::InvalidData(format!(
                "Expected {} complex samples (M={} R={} N={}), got {}",
                expected,
                self.num_measurements(),
                self.num_receivers(),
                self.num_frequencies(),
                self.data.len()
            )));
        }
        if expected == 0 {
            return Err(SofaError::InvalidData("Empty HRTF dataset".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct HrirData {
    pub title: String,
    pub sampling_rate: f64,
    pub source_positions_xyz: Vec<Vec3>,
    pub receiver_positions_xyz: Vec<Vec3>,
    pub num_samples: usize,
    /// Row-major layout [M][R][N].
    pub ir: Vec<f64>,
}

impl HrirData {
    pub fn num_measurements(&self) -> usize {
        self.source_positions_xyz.len()
    }

    pub fn num_receivers(&self) -> usize {
        self.receiver_positions_xyz.len()
    }

    #[inline]
    pub fn idx(&self, m: usize, r: usize, n: usize) -> usize {
        (m * self.num_receivers() + r) * self.num_samples + n
    }
}

pub fn reference_hrtfs(
    hrtf: &HrtfData,
    source_areas: &[f64],
    medium: AcousticMedium,
    source_kind: ReferenceSource,
    mode: ReferenceMode,
) -> Result<HrtfData, SofaError> {
    hrtf.validate()?;
    let m_len = hrtf.num_measurements();
    let r_len = hrtf.num_receivers();

    if matches!(source_kind, ReferenceSource::VibratingEar { .. }) && source_areas.len() != r_len {
        return Err(SofaError::InvalidData(format!(
            "source_areas len {} != receivers {}",
            source_areas.len(),
            r_len
        )));
    }

    let radii: Vec<f64> = hrtf.source_positions_xyz.iter().map(|p| p.norm()).collect();
    let scalar_r = match mode {
        ReferenceMode::Min => radii.iter().copied().fold(f64::INFINITY, f64::min),
        ReferenceMode::Max => radii.iter().copied().fold(0.0_f64, f64::max),
        ReferenceMode::Mean => radii.iter().sum::<f64>() / (m_len as f64),
        ReferenceMode::All => 0.0,
    };

    let mut out = hrtf.clone();
    for (m, &radius) in radii.iter().enumerate() {
        let r_dist = if mode == ReferenceMode::All {
            radius
        } else {
            scalar_r
        };
        if r_dist <= 0.0 {
            return Err(SofaError::InvalidData(
                "Zero source radius cannot be referenced".into(),
            ));
        }

        for r in 0..r_len {
            let area = source_areas.get(r).copied().unwrap_or(0.0);
            for (n, &freq) in hrtf.frequencies.iter().enumerate() {
                let omega = 2.0 * PI * freq;
                let k = omega / medium.speed_of_sound;
                let exp_ikr = Complex64::from_polar(1.0, k * r_dist);
                let ps = match source_kind {
                    ReferenceSource::VibratingEar { velocity } => {
                        let volume_flow = velocity * area;
                        Complex64::new(0.0, -medium.density * omega * volume_flow / FOUR_PI)
                            * exp_ikr
                            / r_dist
                    }
                    ReferenceSource::PointSource { amplitude } => {
                        exp_ikr * (amplitude / (FOUR_PI * r_dist))
                    }
                };
                let idx = hrtf.idx(m, r, n);
                out.data[idx] /= ps;
            }
        }
    }

    Ok(out)
}

pub fn default_causal_shift(sampling_rate: f64, speed_of_sound: f64) -> usize {
    (0.30 * sampling_rate / speed_of_sound).round().max(0.0) as usize
}

pub fn compute_hrirs(
    hrtf: &HrtfData,
    n_shift: usize,
    sampling_rate_override: Option<f64>,
) -> Result<HrirData, SofaError> {
    hrtf.validate()?;
    let freqs = &hrtf.frequencies;
    if freqs.is_empty() || freqs[0] < 0.1 {
        return Err(SofaError::InvalidData(
            "Frequencies must start at f_1 > 0 Hz".into(),
        ));
    }
    if freqs.len() >= 3 {
        let step0 = freqs[1] - freqs[0];
        for w in freqs.windows(2) {
            if ((w[1] - w[0]) - step0).abs() > 0.1 {
                return Err(SofaError::InvalidData(
                    "Frequencies must be equidistant for HRIR IFFT".into(),
                ));
            }
        }
    }

    let (sampling_rate, usable_bins) = match sampling_rate_override {
        None => ((2.0 * freqs[freqs.len() - 1]).round(), freqs.len()),
        Some(fs) => {
            let mut best_idx = 0usize;
            let mut best_err = f64::INFINITY;
            for (i, &f) in freqs.iter().enumerate() {
                let err = (2.0 * f - fs).abs();
                if err < best_err {
                    best_err = err;
                    best_idx = i;
                }
            }
            if best_err > 1e-6 {
                return Err(SofaError::InvalidData(format!(
                    "Sampling rate {fs} Hz is not 2x any simulated frequency"
                )));
            }
            (fs, best_idx + 1)
        }
    };

    let m_len = hrtf.num_measurements();
    let r_len = hrtf.num_receivers();
    let n_fft = 2 * usable_bins;
    let inv_n = 1.0 / (n_fft as f64);

    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(n_fft);

    let mut ir = vec![0.0_f64; m_len * r_len * n_fft];
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];

    for m in 0..m_len {
        for r in 0..r_len {
            // Conjugate spectrum matches Mesh2HRTF's e^{-iwt} to numpy irfft(conj(H)) convention
            buf[0] = Complex64::new(1.0, 0.0);
            for k in 1..usable_bins {
                let val = hrtf.data[hrtf.idx(m, r, k - 1)].conj();
                buf[k] = val;
                buf[n_fft - k] = val.conj();
            }
            let nyq = hrtf.data[hrtf.idx(m, r, usable_bins - 1)].norm();
            buf[usable_bins] = Complex64::new(nyq, 0.0);

            ifft.process(&mut buf);

            let dst_base = (m * r_len + r) * n_fft;
            let shift = n_shift % n_fft;
            for (n, val) in buf.iter().enumerate() {
                let dst = (n + shift) % n_fft;
                ir[dst_base + dst] = val.re * inv_n;
            }
        }
    }

    Ok(HrirData {
        title: hrtf.title.clone(),
        sampling_rate,
        source_positions_xyz: hrtf.source_positions_xyz.clone(),
        receiver_positions_xyz: hrtf.receiver_positions_xyz.clone(),
        num_samples: n_fft,
        ir,
    })
}

pub fn compute_dtfs(hrir: &HrirData, phase: DtfPhase) -> Result<HrirData, SofaError> {
    let m_len = hrir.num_measurements();
    let r_len = hrir.num_receivers();
    let n = hrir.num_samples;
    if m_len == 0 || r_len == 0 || n == 0 {
        return Err(SofaError::InvalidData("Empty HRIR dataset".into()));
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);
    let inv_n = 1.0 / (n as f64);

    let mut spectra = vec![Complex64::new(0.0, 0.0); m_len * r_len * n];
    let mut power_sum = vec![0.0_f64; n];
    let mut buf = vec![Complex64::new(0.0, 0.0); n];

    for m in 0..m_len {
        for r in 0..r_len {
            let base = (m * r_len + r) * n;
            for (dst, &sample) in buf.iter_mut().zip(&hrir.ir[base..base + n]) {
                *dst = Complex64::new(sample, 0.0);
            }
            fft.process(&mut buf);
            for ((dst, psum), &val) in spectra[base..base + n]
                .iter_mut()
                .zip(power_sum.iter_mut())
                .zip(buf.iter())
            {
                *dst = val;
                *psum += val.norm_sqr();
            }
        }
    }

    let count = (m_len * r_len) as f64;
    let dftf_mag: Vec<f64> = power_sum
        .iter()
        .map(|&p| (p / count).sqrt().max(1e-12))
        .collect();

    let inv_dftf: Vec<Complex64> = match phase {
        DtfPhase::Zero => dftf_mag
            .iter()
            .map(|&mag| Complex64::new(1.0 / mag, 0.0))
            .collect(),
        DtfPhase::Linear => {
            let half = (n / 2) as f64;
            dftf_mag
                .iter()
                .enumerate()
                .map(|(k, &mag)| {
                    let ang = -2.0 * PI * (k as f64) * half / (n as f64);
                    Complex64::from_polar(1.0 / mag, ang)
                })
                .collect()
        }
        DtfPhase::Minimum => {
            let mut cep = dftf_mag
                .iter()
                .map(|&mag| Complex64::new((1.0 / mag).ln(), 0.0))
                .collect::<Vec<_>>();
            ifft.process(&mut cep);
            for c in &mut cep {
                *c *= inv_n;
            }
            let half = n / 2;
            for c in &mut cep[1..half] {
                *c *= 2.0;
            }
            for c in &mut cep[(half + 1)..n] {
                *c = Complex64::new(0.0, 0.0);
            }
            fft.process(&mut cep);
            cep.into_iter().map(|c| c.exp()).collect()
        }
    };

    let mut out_ir = vec![0.0_f64; m_len * r_len * n];
    for m in 0..m_len {
        for r in 0..r_len {
            let base = (m * r_len + r) * n;
            for ((dst, &spec), &inv) in buf
                .iter_mut()
                .zip(&spectra[base..base + n])
                .zip(inv_dftf.iter())
            {
                *dst = spec * inv;
            }
            ifft.process(&mut buf);
            for (dst, &val) in out_ir[base..base + n].iter_mut().zip(buf.iter()) {
                *dst = val.re * inv_n;
            }
        }
    }

    Ok(HrirData {
        title: format!("{} (DTF)", hrir.title),
        sampling_rate: hrir.sampling_rate,
        source_positions_xyz: hrir.source_positions_xyz.clone(),
        receiver_positions_xyz: hrir.receiver_positions_xyz.clone(),
        num_samples: n,
        ir: out_ir,
    })
}
