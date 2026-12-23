use crate::error::GpuError;
use crate::near_field::NearFieldPattern;
use hrtf_core::fmm::MlfmmPlan;
use hrtf_core::octree::Octree;
use hrtf_core::types::{BoundaryCondition, Mesh, Vec3};
use num_complex::Complex64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    Mixed,
    Fp64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BackendTimings {
    pub near_assemble_gpu_ms: f64,
    pub near_download_ms: f64,
    pub block_invert_cpu_ms: f64,
    pub block_jacobi_gpu_ms: f64,
    pub far_matvec_gpu_ms: f64,
    pub spmv_gpu_ms: f64,
    pub gmres_gpu_ms: f64,
    pub matvec_xfer_sync_ms: f64,
    pub matvec_calls: usize,
    pub eval_gpu_ms: f64,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub is_gpu: bool,
    pub unified_memory: bool,
    pub device_local_bytes: u64,
    pub fp64_supported: bool,
    pub subgroup_size: u32,
}

pub trait ComputeBackend {
    fn info(&self) -> &DeviceInfo;

    fn prepare_mesh(
        &mut self,
        mesh: &Mesh,
        near: &NearFieldPattern,
        eval_points: &[Vec3],
    ) -> Result<(), GpuError>;

    fn assemble_frequency(&mut self, bcs: &[BoundaryCondition], k: f64) -> Result<(), GpuError>;

    fn prepare_mlfmm_frequency(
        &mut self,
        octree: &Octree,
        plan: &MlfmmPlan,
    ) -> Result<(), GpuError>;

    fn clear_mlfmm_frequency(&mut self);

    fn apply_preconditioned_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError>;

    fn apply_raw_matvec(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        precision: PrecisionMode,
        y: &mut [Complex64],
    ) -> Result<(), GpuError>;

    fn apply_preconditioner(
        &mut self,
        x: &[Complex64],
        num_rhs: usize,
        y: &mut [Complex64],
    ) -> Result<(), GpuError>;

    fn evaluate_grid(
        &mut self,
        surf_phi: &[Complex64],
        surf_vel: &[Complex64],
        num_rhs: usize,
        k: f64,
        rpfact: f64,
    ) -> Result<Vec<Complex64>, GpuError>;

    fn set_precision(&mut self, _precision: PrecisionMode) {}

    fn set_use_mlfmm(&mut self, _use_mlfmm: bool) {}

    fn prefetch_far_plan(&mut self, _k: f64) {}

    fn timings(&self) -> BackendTimings {
        BackendTimings::default()
    }

    fn reset_timings(&mut self) {}

    fn vram_allocated_bytes(&self) -> u64 {
        0
    }

    fn vram_peak_bytes(&self) -> u64 {
        0
    }

    fn supports_gpu_gmres(&self) -> bool {
        false
    }

    fn gmres_begin_cycle(
        &mut self,
        v0: &[&[Complex64]],
        rhs_ids: &[usize],
        restart: usize,
        max_num_rhs: usize,
    ) -> Result<(), GpuError> {
        let _ = (v0, rhs_ids, restart, max_num_rhs);
        Err(GpuError::UnsupportedFeature(
            "GPU GMRES not supported".into(),
        ))
    }

    fn gmres_arnoldi_step(
        &mut self,
        j: usize,
        rhs_ids: &[usize],
        precision: PrecisionMode,
        h_cols_out: &mut [Vec<Complex64>],
    ) -> Result<(), GpuError> {
        let _ = (j, rhs_ids, precision, h_cols_out);
        Err(GpuError::UnsupportedFeature(
            "GPU GMRES not supported".into(),
        ))
    }

    fn gmres_finish_cycle(
        &mut self,
        y_coeffs: &[&[Complex64]],
        rhs_ids: &[usize],
        dx_out: &mut [Complex64],
    ) -> Result<(), GpuError> {
        let _ = (y_coeffs, rhs_ids, dx_out);
        Err(GpuError::UnsupportedFeature(
            "GPU GMRES not supported".into(),
        ))
    }
}
