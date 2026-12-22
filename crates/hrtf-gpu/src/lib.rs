pub mod backend;
pub mod cpu;
pub mod error;
pub mod near_field;
pub mod vulkan;

pub use backend::{BackendTimings, ComputeBackend, DeviceInfo, PrecisionMode};
pub use cpu::CpuBackend;
pub use error::GpuError;
pub use near_field::{invert_block_jacobi, NearFieldPattern, BLOCK_SIZE, NEAR_FIELD_FACTOR};
pub use vulkan::VulkanBackend;

pub fn create_best_backend() -> Box<dyn ComputeBackend> {
    match VulkanBackend::new() {
        Ok(vk) if vk.info().is_gpu => Box::new(vk),
        _ => Box::new(CpuBackend::new()),
    }
}
