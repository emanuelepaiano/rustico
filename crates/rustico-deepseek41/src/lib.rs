//! DeepSeek-V4.1 (`general.architecture = "deepseek41"`) configuration, Engram (`--ple`) lookup,
//! CPU reference engine, and Backend-accelerated (`CUDA`/`SYCL`/`Vulkan`/`CPU`) GPU engine.

pub mod config;
pub mod cpu;
pub mod engram;
pub mod gpu;

pub use config::{ConfigError, DeepSeek41Config, PleConfig};
pub use cpu::{DeepSeek41Cpu, DeepSeek41Error, DeepSeek41State};
pub use engram::{EngramError, NgramHashState, PleTable};
pub use gpu::DeepSeek41Gpu;
