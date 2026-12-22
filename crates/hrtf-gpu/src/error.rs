use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("Vulkan loader error: {0}")]
    VulkanLoad(String),
    #[error("Vulkan error: {0}")]
    Vulkan(#[from] ash::vk::Result),
    #[error("No suitable Vulkan compute device found")]
    NoDevice,
    #[error("GPU feature unavailable: {0}")]
    UnsupportedFeature(String),
    #[error("Buffer size or state error: {0}")]
    InvalidState(String),
}
