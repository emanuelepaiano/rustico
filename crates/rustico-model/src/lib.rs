//! Model graphs (qwen4exp, ...) built from composable blocks.

pub mod config;
pub mod dflash;
pub mod minicpm;
pub mod nemochonk;
pub mod qwen4exp;

pub use config::{ConfigError, LayerKind, ModelConfig};

#[cfg(test)]
mod tests;
