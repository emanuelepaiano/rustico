//! Model graphs (qwen4exp, ...) built from composable blocks.

pub mod arch;
pub mod config;
pub mod control_vector;
pub mod dflash;
pub mod inkling2;
pub mod lfm2;
pub mod minicpm;
pub mod moe_arch;
pub mod nemochonk;
pub mod qwen35moe;
pub mod qwen4exp;
pub mod universal;

pub use arch::Arch;
pub use config::{ConfigError, LayerKind, ModelConfig};
pub use control_vector::{ControlVector, ControlVectorError, SteeringMode};

#[cfg(test)]
mod tests;
