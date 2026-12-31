//! DeepSeek-V4.1 (`general.architecture = "deepseek41"`) configuration, Engram (`--ple`) lookup,
//! and CPU reference engine.

pub mod config;
pub mod cpu;
pub mod engram;

pub use config::{ConfigError, DeepSeek41Config, PleConfig};
pub use cpu::{DeepSeek41Cpu, DeepSeek41Error, DeepSeek41State};
pub use engram::{EngramError, NgramHashState, PleTable};
