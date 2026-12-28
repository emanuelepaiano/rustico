//! Vulkan backend of rustico (M12): device, memory, compute pipelines and the shaders of
//! `shaders/*.comp`. No `ash` type appears in the public API (AGENTS.md rule 5, extended).

mod backend;
mod device;
mod memory;
pub mod nemochonk;
mod pipeline;
pub mod tables;

pub use backend::{VkBackendError, VulkanBackend};
pub use device::{CoopMatrixShape, DeviceInfo, VkDevice, enumerate};
pub use memory::Buffer;
pub use pipeline::Pipeline;

#[doc(hidden)]
pub mod testutil;

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

/// The SPIR-V of a shader of `shaders/` by file stem.
pub fn spirv(name: &str) -> Option<&'static [u8]> {
    SHADERS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}

#[derive(Debug, thiserror::Error)]
pub enum VkError {
    #[error("Vulkan: {0}")]
    Vk(String),
    #[error("no Vulkan device {0}")]
    NoDevice(usize),
    #[error("no memory type for {0}")]
    NoMemory(&'static str),
    #[error("shader {0} not found")]
    NoShader(String),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, VkError>;

fn vk<T>(r: std::result::Result<T, ash::vk::Result>) -> Result<T> {
    r.map_err(|e| VkError::Vk(format!("{e:?}")))
}
